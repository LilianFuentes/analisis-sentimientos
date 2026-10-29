"""Verifica los cinco componentes y la consistencia de los artefactos.

Ejecutar desde la raíz: python -m scripts.verify_project
Requiere los CSV y el modelo oficial YA generados en esta computadora.
No descarga datos, no entrena y no modifica archivos.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import sklearn

RAIZ = Path(__file__).resolve().parents[1]
CLASES = {"negativo", "neutral", "positivo"}
TAMANOS = {"train": 10000, "validation": 1500, "test": 1500}
PROPORCIONES = {"negativo": 0.4, "neutral": 0.2, "positivo": 0.4}


def confirmar(condicion: bool, descripcion: str) -> None:
    if not condicion:
        raise AssertionError(descripcion)
    print(f"[OK] {descripcion}")


def verificar_archivos() -> None:
    archivos = [
        "requirements.txt", "src/nlp/preprocessing.py", "src/models/prepare_data.py",
        "src/models/train.py", "api/main.py", "frontend/app.py",
        "docs/dataset_metadata.json", "docs/model_metrics.json",
        "docs/model_comparison.csv", "artifacts/modelo_sentimientos.joblib",
        "data/train.csv", "data/validation.csv", "data/test.csv",
    ]
    faltan = [nombre for nombre in archivos if not (RAIZ / nombre).is_file()]
    confirmar(not faltan, "Archivos necesarios disponibles" + (f" (faltan: {faltan})" if faltan else ""))

    from spacy.util import is_package
    confirmar(is_package("es_core_news_sm"), "Modelo de spaCy español instalado")


def verificar_datos() -> None:
    todas = set()
    for nombre, cantidad in TAMANOS.items():
        ruta = RAIZ / "data" / f"{nombre}.csv"
        contador = Counter()
        encontrados = set()
        with ruta.open(encoding="utf-8-sig", newline="") as archivo:
            lector = csv.DictReader(archivo)
            confirmar({"texto", "sentimiento"}.issubset(lector.fieldnames or []), f"Columnas de {nombre}.csv correctas")
            for fila in lector:
                texto = fila["texto"].strip()
                clase = fila["sentimiento"].strip()
                confirmar_valor = bool(texto) and clase in CLASES
                if not confirmar_valor:
                    raise AssertionError(f"Texto o etiqueta inválidos en {nombre}.csv")
                if texto in encontrados:
                    raise AssertionError(f"Texto duplicado dentro de {nombre}.csv")
                encontrados.add(texto)
                contador[clase] += 1
        confirmar(sum(contador.values()) == cantidad, f"Tamaño de {nombre}: {sum(contador.values())} registros")
        confirmar(not (encontrados & todas), f"Sin textos repetidos entre {nombre} y particiones anteriores")
        todas.update(encontrados)
        esperado = {clase: int(cantidad * proporcion) for clase, proporcion in PROPORCIONES.items()}
        confirmar(dict(contador) == esperado, f"Distribución de clases en {nombre}: {dict(contador)}")
    confirmar(len(todas) == 13000, "Total 13.000 textos distintos en las tres particiones")


def verificar_modelo() -> None:
    # Solo usar archivos .joblib generados localmente por src.models.train.
    modelo = joblib.load(RAIZ / "artifacts" / "modelo_sentimientos.joblib")
    pasos = modelo.named_steps
    confirmar({"nlp", "tfidf", "modelo"}.issubset(pasos), "Pipeline integrado: NLP + TF-IDF + clasificador")
    confirmar(hasattr(modelo, "predict_proba"), "Pipeline capaz de producir probabilidades")
    confirmar(set(map(str, pasos["modelo"].classes_)) == CLASES, "Clases del clasificador correctas")

    with (RAIZ / "docs" / "model_metrics.json").open(encoding="utf-8") as f:
        metricas = json.load(f)
    with (RAIZ / "docs" / "model_comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        comparaciones = list(csv.DictReader(f))

    confirmar(metricas.get("modo_rapido") is False, "Métricas corresponden al entrenamiento oficial")
    confirmar(metricas.get("tamano") == TAMANOS, "Métricas y tamaños de datos coinciden")
    confirmar(len(comparaciones) == 8, "Existen ocho configuraciones comparadas")
    prueba = metricas["prueba"]
    matriz = prueba["confusion_matrix"]
    confirmar(len(matriz) == 3 and all(len(fila) == 3 for fila in matriz), "Matriz de confusión 3x3")
    confirmar(sum(map(sum, matriz)) == TAMANOS["test"], "Matriz corresponde a 1.500 reseñas de prueba")
    confirmar(0 <= prueba["f1_macro"] <= 1, "F1 macro del modelo dentro de rango válido")
    esperado_nombre = {
        "regresion_logistica": "LogisticRegression", "naive_bayes": "MultinomialNB"
    }
    seleccion = metricas["seleccion"]
    confirmar(type(pasos["modelo"]).__name__ == esperado_nombre.get(seleccion["modelo"]),
             "El modelo guardado coincide con la selección documentada")
    confirmar(pasos["nlp"].metodo == seleccion["metodo_nlp"],
             "La técnica de NLP guardada coincide con la documentación")
    confirmar(list(pasos["tfidf"].ngram_range) == seleccion["ngramas"],
             "Los n-gramas guardados coinciden con la documentación")
    version = metricas.get("version_sklearn")
    if version and version != sklearn.__version__:
        print(f"[ADVERTENCIA] scikit-learn al entrenar: {version}, instalado: {sklearn.__version__}. "
              "Conviene restaurar las versiones originales antes de cargar modelos serializados.")
    print(f"[DATO] F1 macro de prueba registrado: {prueba['f1_macro']:.5f}")


def main() -> int:
    try:
        verificar_archivos()
        verificar_datos()
        verificar_modelo()
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        print("\nRevisa docs/INTEGRACION.md. Si faltan datos o modelo, ejecuta "
              "'python -m src.models.train --from-raw'.", file=sys.stderr)
        return 1
    print("\nVERIFICACIÓN COMPLETA: datos, NLP, modelo y archivos para API/frontend OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
