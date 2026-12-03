"""Frontend Streamlit. Ejecutar desde la raíz del proyecto:

    python -m streamlit run frontend/app.py

Requiere FastAPI levantada por separado en http://127.0.0.1:8000.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from frontend.agent_view import mostrar_agente

from frontend.api_client import ErrorAPI, estado, metricas, predecir, preprocesar, url_predeterminada
from frontend.formatters import (
    CLASES, NOMBRES, comparaciones, matriz_confusion, mostrar_sentimiento,
    puntajes, recall_neutral,
)

st.set_page_config(
    page_title="Analizador de sentimientos | NLP",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=45, show_spinner=False)
def metricas_cacheadas(url: str) -> dict:
    """Caché breve; el modelo y las métricas cambian poco durante una sesión."""
    return metricas(url)


def mostrar_pasos(pasos: dict) -> None:
    st.subheader("Procesamiento NLP paso a paso")
    st.caption("Esta información proviene del backend y utiliza el mismo módulo NLP del entrenamiento.")
    st.markdown("**1 · Texto original**")
    st.code(str(pasos.get("texto_original", "")), language=None, wrap_lines=True)
    st.markdown("**2 · Normalización**")
    st.code(str(pasos.get("texto_normalizado", "")), language=None, wrap_lines=True)
    st.markdown("**3 · Tokenización**")
    st.write(pasos.get("tokens", []))
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**4 · Stop words eliminadas**")
        st.write(pasos.get("stop_words_eliminadas", []))
    with col2:
        st.markdown("**5 · Palabras conservadas**")
        st.write(pasos.get("tokens_sin_stop_words", []))
    metodo = pasos.get("metodo", "")
    st.markdown(f"**6 · {'Lematización' if metodo == 'lemma' else 'Stemming'}**")
    st.write(pasos.get("tokens_finales", []))
    st.markdown("**7 · Texto final que recibe TF-IDF**")
    st.code(str(pasos.get("texto_procesado", "")), language=None, wrap_lines=True)
    st.info("TF-IDF convierte este texto en números usando el vocabulario aprendido durante el entrenamiento. No se vuelve a entrenar al predecir.")


def mostrar_prediccion(datos: dict) -> None:
    clase = str(datos.get("sentimiento", ""))
    probabilidades = datos.get("probabilidades", {})
    if clase not in CLASES or not isinstance(probabilidades, dict):
        st.error("La respuesta del modelo no tiene el formato esperado.")
        return
    confianza = float(probabilidades.get(clase, 0))
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("### Resultado de la clasificación")
        if clase == "positivo":
            st.success(f"**Sentimiento: {mostrar_sentimiento(clase)}**")
        elif clase == "negativo":
            st.error(f"**Sentimiento: {mostrar_sentimiento(clase)}**")
        else:
            st.warning(f"**Sentimiento: {mostrar_sentimiento(clase)}**")
        st.caption("Las probabilidades son estimaciones del clasificador; no equivalen a una garantía de acierto.")
    with col2:
        st.metric("Probabilidad asignada", f"{confianza:.1%}")
    st.markdown("#### Probabilidades de cada clase")
    df = pd.DataFrame(puntajes(probabilidades))
    st.bar_chart(df.set_index("Sentimiento"), y="Probabilidad", horizontal=True)
    st.dataframe(df, hide_index=True, use_container_width=True)
    with st.expander("Ver el NLP de esta misma predicción", expanded=False):
        if isinstance(datos.get("preprocesamiento"), dict):
            mostrar_pasos(datos["preprocesamiento"])


def mostrar_metricas(datos: dict) -> None:
    prueba = datos.get("prueba", {})
    seleccion = datos.get("seleccion", {})
    cols = st.columns(3)
    cols[0].metric("F1 macro · prueba", f"{float(prueba.get('f1_macro', 0)):.4f}")
    cols[1].metric("Accuracy · prueba", f"{float(prueba.get('accuracy', 0)):.2%}")
    cols[2].metric("F1 línea base · validación", f"{float(datos.get('linea_base_f1_macro_validacion', 0)):.4f}")
    st.caption("La línea base se obtuvo sobre validación; el F1 y accuracy del modelo final, sobre prueba. No son medidas del mismo conjunto.")
    st.markdown("#### Configuración seleccionada")
    st.write({
        "Modelo": datos.get("modelo_produccion", "No disponible"),
        "Método NLP": seleccion.get("metodo_nlp", "No disponible"),
        "N-gramas": seleccion.get("ngramas", "No disponible"),
        "Parámetros ajustados": seleccion.get("hiperparametros_cv", {}),
    })

    st.markdown("#### Comparación de las ocho configuraciones")
    filas = comparaciones(datos.get("comparacion", []))
    if filas:
        df = pd.DataFrame(filas)
        st.bar_chart(df.set_index("Configuración"), y="F1 macro", horizontal=True)
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.info("No se recibieron resultados comparativos del backend.")

    st.markdown("#### Matriz de confusión · conjunto de prueba")
    try:
        matriz = matriz_confusion(datos)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        df = pd.DataFrame(
            matriz,
            index=[f"Real: {NOMBRES[c]}" for c in CLASES],
            columns=[f"Predicho: {NOMBRES[c]}" for c in CLASES],
        )
        st.dataframe(df, use_container_width=True)
        porcentaje = recall_neutral(matriz)
        st.caption("Cada fila corresponde a la clase real; cada columna, a la predicción del modelo.")
        if porcentaje < 0.5:
            st.warning(f"Limitación observada: el modelo identifica correctamente {porcentaje:.1%} de las reseñas neutrales en el conjunto de prueba.")
        else:
            st.info(f"Recall de la clase neutral en prueba: {porcentaje:.1%}.")

    reporte = prueba.get("classification_report", {})
    if isinstance(reporte, dict):
        filas_reporte = []
        for clase in CLASES:
            r = reporte.get(clase, {})
            if isinstance(r, dict):
                filas_reporte.append({
                    "Clase": NOMBRES[clase],
                    "Precision": float(r.get("precision", 0)),
                    "Recall": float(r.get("recall", 0)),
                    "F1": float(r.get("f1-score", 0)),
                    "Muestras": int(r.get("support", 0)),
                })
        if filas_reporte:
            st.markdown("#### Métricas por clase")
            st.dataframe(pd.DataFrame(filas_reporte), hide_index=True, use_container_width=True)


# Encabezado
st.title(
    "🧠 Analizador inteligente de sentimientos"
)

st.caption(
    "Proyecto Integrador · "
    "Tópicos y Programación Avanzada · "
    "NLP + Machine Learning + Agentes IA"
)

st.write(
    "Analiza reseñas de productos en español, "
    "comprende los resultados del modelo y utiliza "
    "un agente inteligente para obtener "
    "interpretaciones y recomendaciones."
)

with st.sidebar:
    st.header("🔌 Conexión con la API")
    # api_url = st.text_input("URL del backend", value=url_predeterminada(), help="Puerto 8000 de FastAPI")
    api_url = url_predeterminada().strip().rstrip("/")
    st.text_input(
        "URL del backend",
        value=api_url,
        disabled=True,
        help=(
            "La dirección del backend se configura "
            "mediante SENTIMENT_API_URL."
        ),
    )
    if st.session_state.get("api_anterior") != api_url:
        st.session_state["api_anterior"] = api_url
        st.session_state.pop("ultima_prediccion", None)
        st.session_state.pop("ultimo_nlp", None)
        metricas_cacheadas.clear()
    try:
        salud = estado(api_url)
        if salud.get("modelo_cargado"):
            st.success("API conectada · Modelo cargado")
            st.caption(f"Modelo: {salud.get('modelo', '—')} | NLP: {salud.get('metodo_nlp', '—')}")
        else:
            st.warning("API accesible, pero no hay modelo cargado")
    except ErrorAPI as exc:
        st.error(str(exc))
        st.code("python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload", language="powershell")
    st.divider()
    st.caption("Máximo 5000 caracteres · Proyecto académico. Las predicciones pueden fallar, especialmente con reseñas neutrales.")

(
    pestana_pred,
    pestana_nlp,
    pestana_metricas,
    pestana_agente,
) = st.tabs([
    "💬 Clasificar reseña",
    "🔎 Procesamiento NLP",
    "📊 Métricas del modelo",
    "🤖 Agente IA",
])

with pestana_pred:
    st.subheader("Escribe una reseña")
    with st.form("form_prediccion", clear_on_submit=False):
        texto = st.text_area(
            "Reseña del producto",
            placeholder="Ejemplo: La batería dura muy poco y el producto llegó defectuoso.",
            height=140,
            max_chars=5000,
        )
        enviado = st.form_submit_button("Analizar sentimiento", type="primary", use_container_width=True)
    if enviado:
        try:
            with st.spinner("Consultando el modelo entrenado..."):
                st.session_state["ultima_prediccion"] = predecir(texto, api_url)
        except ErrorAPI as exc:
            st.session_state.pop("ultima_prediccion", None)
            st.error(str(exc))
    if "ultima_prediccion" in st.session_state:
        mostrar_prediccion(st.session_state["ultima_prediccion"])

with pestana_nlp:
    st.subheader("Entiende cómo se transforma el texto")
    st.write("Puedes utilizar una reseña nueva o consultar el procesamiento de la última predicción.")
    with st.form("form_preprocesamiento"):
        texto_nlp = st.text_area("Texto para explorar", max_chars=5000, height=100, key="entrada_nlp")
        procesar = st.form_submit_button("Mostrar etapas de NLP", use_container_width=True)
    if procesar:
        try:
            with st.spinner("Procesando el texto..."):
                st.session_state["ultimo_nlp"] = preprocesar(texto_nlp, api_url)
        except ErrorAPI as exc:
            st.session_state.pop("ultimo_nlp", None)
            st.error(str(exc))
    if "ultimo_nlp" in st.session_state:
        mostrar_pasos(st.session_state["ultimo_nlp"])
    elif "ultima_prediccion" in st.session_state:
        st.info("Mostrando los pasos de la última reseña clasificada.")
        pasos_anteriores = st.session_state["ultima_prediccion"].get("preprocesamiento")
        if isinstance(pasos_anteriores, dict):
            mostrar_pasos(pasos_anteriores)
    else:
        st.caption("Escribe una reseña y pulsa 'Mostrar etapas de NLP' para ver el resultado.")

with pestana_metricas:
    st.subheader("Evaluación del modelo entrenado")
    try:
        datos_metricas = metricas_cacheadas(api_url)
    except ErrorAPI as exc:
        st.error(str(exc))
    else:
        mostrar_metricas(datos_metricas)

with pestana_agente:

    mostrar_agente()
