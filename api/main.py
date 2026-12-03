"""API REST del proyecto de análisis de sentimientos.

Desde la raíz del repositorio:
    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

La API carga el pipeline completo una sola vez al iniciar el servidor.
NO implementa ni entrena un segundo preprocesador.
"""

from __future__ import annotations

import csv
import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from api.agent_routes import crear_router_agente

from api.schemas import (
    EstadoServicio,
    PasosPreprocesamiento,
    PrediccionSalida,
    TextoEntrada,
)
from src.nlp.preprocessing import ver_pasos

RAIZ = Path(__file__).resolve().parents[1]
MODELO_PREDETERMINADO = RAIZ / "artifacts" / "modelo_sentimientos.joblib"
METRICAS_PREDETERMINADAS = RAIZ / "docs" / "model_metrics.json"
COMPARACION_PREDETERMINADA = RAIZ / "docs" / "model_comparison.csv"


def leer_comparaciones(ruta: Path) -> list[dict]:
    """Devuelve la tabla de la Etapa 4, con métricas numéricas en JSON."""
    with ruta.open("r", encoding="utf-8-sig", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    for fila in filas:
        for clave in ("accuracy_validacion", "f1_macro_validacion"):
            if fila.get(clave):
                fila[clave] = float(fila[clave])
        if fila.get("caracteristicas_tfidf"):
            fila["caracteristicas_tfidf"] = int(fila["caracteristicas_tfidf"])
    return filas


def crear_app(
    modelo_path: Path | None = None,
    metricas_path: Path | None = None,
    comparacion_path: Path | None = None,
) -> FastAPI:
    """Crea la aplicación; permite probarla con artefactos temporales."""
    modelo_path = Path(modelo_path) if modelo_path is not None else MODELO_PREDETERMINADO
    metricas_path = Path(metricas_path) if metricas_path is not None else METRICAS_PREDETERMINADAS
    comparacion_path = Path(comparacion_path) if comparacion_path is not None else COMPARACION_PREDETERMINADA

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for ruta, instruccion in (
            (modelo_path, "python -m src.models.train"),
            (metricas_path, "python -m src.models.train"),
            (comparacion_path, "python -m src.models.train"),
        ):
            if not ruta.is_file():
                raise FileNotFoundError(
                    f"Falta {ruta}. Ejecuta '{instruccion}' desde la raíz del proyecto."
                )

        # Importante: joblib.load puede ejecutar código. Cargar SOLAMENTE los
        # artefactos generados localmente por nuestro propio script de entrenamiento.
        app.state.modelo = joblib.load(modelo_path)
        pasos = app.state.modelo.named_steps
        if not {"nlp", "tfidf", "modelo"}.issubset(pasos):
            raise RuntimeError("El archivo no contiene el pipeline NLP + TF-IDF + modelo.")
        if not hasattr(app.state.modelo, "predict_proba"):
            raise RuntimeError("El modelo entrenado no admite probabilidades de clase.")
        app.state.metodo_nlp = pasos["nlp"].metodo
        app.state.clases = [str(x) for x in pasos["modelo"].classes_]
        with metricas_path.open("r", encoding="utf-8") as archivo:
            app.state.metricas = json.load(archivo)
        app.state.comparacion = leer_comparaciones(comparacion_path)
        yield
        app.state.modelo = None

    app = FastAPI(
        title="API de Análisis de Sentimientos",
        description=(
            "Clasificación de reseñas mediante NLP, "
            "TF-IDF y Machine Learning. "
            "Incluye un agente inteligente basado "
            "en Tool Use y Router y especialistas."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    # Únicamente orígenes locales para un posible frontend ejecutado en el navegador.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/", tags=["Sistema"])
    def inicio() -> dict[str, str]:
        return {"mensaje": "API de análisis de sentimientos", "documentacion": "/docs"}

    @app.get("/health", response_model=EstadoServicio, tags=["Sistema"])
    def health(request: Request):
        pipeline = request.app.state.modelo
        return {
            "estado": "ok",
            "modelo_cargado": pipeline is not None,
            "modelo": type(pipeline.named_steps["modelo"]).__name__,
            "metodo_nlp": request.app.state.metodo_nlp,
            "clases": request.app.state.clases,
        }

    @app.post("/predict", response_model=PrediccionSalida, tags=["Predicción"])
    def predict(entrada: TextoEntrada, request: Request):
        pipeline = request.app.state.modelo
        # Se llama al MISMO pipeline serializado de la Etapa 4.
        sentimiento = str(pipeline.predict([entrada.texto])[0])
        probs = pipeline.predict_proba([entrada.texto])[0]
        probabilidades = {
            clase: round(float(p), 5)
            for clase, p in zip(request.app.state.clases, probs)
        }
        # Vista explicativa: reutiliza el mismo módulo NLP de la Etapa 3.
        pasos = ver_pasos(entrada.texto, request.app.state.metodo_nlp)
        return {
            "texto": entrada.texto,
            "sentimiento": sentimiento,
            "probabilidades": probabilidades,
            "preprocesamiento": pasos,
        }

    @app.post("/preprocess", response_model=PasosPreprocesamiento, tags=["NLP"])
    def preprocess(entrada: TextoEntrada, request: Request):
        return ver_pasos(entrada.texto, request.app.state.metodo_nlp)

    @app.get("/metrics", tags=["Métricas"])
    def metrics(request: Request) -> dict:
        datos = request.app.state.metricas
        return {
            "modelo_produccion": datos["seleccion"]["modelo"],
            "fecha_entrenamiento_utc": datos.get("fecha_utc"),
            "semilla": datos.get("semilla"),
            "linea_base_f1_macro_validacion": datos["baseline_f1_macro_validacion"],
            "seleccion": datos["seleccion"],
            "prueba": datos["prueba"],
            "comparacion": request.app.state.comparacion,
        }

    # Rutas del agente inteligente.
    app.include_router(crear_router_agente())

    return app


app = crear_app()
