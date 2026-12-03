
"""Interfaz Streamlit del agente inteligente de sentimientos."""

from __future__ import annotations

import os
import secrets
import math

import streamlit as st

from frontend.api_client import (
    ErrorAPI,
    ejecutar_agente,
)


CLASES = (
    "negativo",
    "neutral",
    "positivo",
)


NOMBRES = {
    "negativo": "Negativo",
    "neutral": "Neutral",
    "positivo": "Positivo",
}


ICONOS = {
    "negativo": "🔴",
    "neutral": "🟡",
    "positivo": "🟢",
}


MAX_HISTORIAL = 10


EJEMPLOS = {
    "Analizar una reseña": (
        "Analiza esta reseña: "
        "El producto llegó defectuoso y no funciona."
    ),

    "Generar recomendaciones": (
        "Analiza esta reseña y dime qué debería "
        "mejorar mi empresa: La batería dura muy "
        "poco y el producto llegó roto."
    ),

    "Responder a un cliente": (
        "Analiza esta reseña y redacta una respuesta "
        "para el cliente: Excelente producto, muy "
        "buena calidad y entrega rápida."
    ),

    "Explicar procesamiento NLP": (
        "Explícame cómo se procesa esta reseña: "
        "No me gustó el producto."
    ),

    "Consultar métricas": (
        "¿Cuál es el F1 macro y el accuracy "
        "del modelo?"
    ),
}


def autorizar_acceso() -> bool:
    """Controla el acceso a la interfaz del agente."""

    password_configurado = os.getenv(
        "AGENT_UI_PASSWORD", ""
    )

    if not password_configurado:

        st.warning(
            "El acceso al agente todavía no "
            "está configurado."
        )

        return False

    if st.session_state.get(
        "agente_autorizado", False
    ):

        return True

    st.info(
        "El agente utiliza un modelo de lenguaje "
        "externo. Introduce la contraseña de "
        "acceso para continuar."
    )

    with st.form(
        "form_acceso_agente",
        clear_on_submit=True,
    ):

        password = st.text_input(
            "Contraseña de acceso",
            type="password",
        )

        ingresar = st.form_submit_button(
            "Ingresar al agente",
            type="primary",
        )

    if ingresar:

        if secrets.compare_digest(
            password.encode("utf-8"),
            password_configurado.encode("utf-8"),
        ):

            st.session_state[
                "agente_autorizado"
            ] = True

            st.rerun()

        else:

            st.error(
                "La contraseña es incorrecta."
            )

    return False


def mostrar_clasificacion(
    datos: dict,
) -> None:
    """Presenta la predicción real del modelo."""

    sentimiento = datos.get(
        "sentimiento"
    )

    probabilidades = datos.get(
        "probabilidades", {}
    )

    if (
        sentimiento not in CLASES
        or not isinstance(probabilidades, dict)
    ):

        st.warning(
            "La predicción no tiene "
            "el formato esperado."
        )

        return

    valores = {}

    for clase in CLASES:

        valor = probabilidades.get(clase)

        if (
            not isinstance(valor, (int, float))
            or isinstance(valor, bool)
            or not math.isfinite(valor)
            or not 0 <= valor <= 1
        ):

            st.warning(
                "Se recibieron probabilidades inválidas."
            )

            return

        valores[clase] = float(valor)

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Sentimiento predicho",
            (
                f"{ICONOS[sentimiento]} "
                f"{NOMBRES[sentimiento]}"
            ),
        )

    with col2:

        st.metric(
            "Probabilidad asignada",
            f"{valores[sentimiento]:.3%}",
        )

    st.markdown(
        "**Probabilidades del modelo**"
    )

    for clase in CLASES:

        valor = valores[clase]

        st.progress(
            valor,
            text=(
                f"{NOMBRES[clase]}: "
                f"{valor:.3%}"
            ),
        )

    st.caption(
        "Predicción obtenida mediante "
        "Regresión Logística. Las probabilidades "
        "no garantizan que la clasificación "
        "sea correcta."
    )


def mostrar_metricas(
    datos: dict,
) -> None:
    """Presenta las métricas reales de prueba."""

    prueba = datos.get(
        "prueba", {}
    )

    if not isinstance(prueba, dict):

        st.warning(
            "No se recibieron métricas válidas."
        )

        return

    f1 = prueba.get("f1_macro")
    accuracy = prueba.get("accuracy")

    if (
        not isinstance(f1, (int, float))
        or not isinstance(accuracy, (int, float))
    ):

        st.warning(
            "Las métricas están incompletas."
        )

        return

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "F1 Macro · Prueba",
            f"{f1:.5f}",
        )

    with col2:

        st.metric(
            "Accuracy · Prueba",
            f"{accuracy:.2%}",
        )

    reporte = prueba.get(
        "classification_report", {}
    )

    neutral = reporte.get(
        "neutral", {}
    )

    recall = neutral.get(
        "recall"
    )

    if isinstance(recall, (int, float)):

        st.caption(
            "Recall de la clase neutral: "
            f"{recall:.2%}."
        )


def mostrar_detalles(
    resultado: dict,
) -> None:
    """Muestra la trazabilidad de la ejecución."""

    with st.expander(
        "🔧 Detalles de ejecución",
        expanded=False,
    ):

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Llamadas al LLM",
                resultado.get(
                    "llamadas_llm", 0
                ),
            )

        with col2:

            st.metric(
                "Herramientas",
                resultado.get(
                    "llamadas_herramientas", 0
                ),
            )

        with col3:

            duracion = resultado.get(
                "duracion_ms", 0
            )

            st.metric(
                "Duración",
                f"{duracion / 1000:.2f} s",
            )

        detalles = {
            "Estado": resultado.get(
                "estado"
            ),

            "Ruta": resultado.get(
                "ruta"
            ),

            "Especialista": resultado.get(
                "especialista"
            ),

            "Herramienta": resultado.get(
                "herramienta"
            ),

            "Identificador": resultado.get(
                "execution_id"
            ),

            "Fecha UTC": resultado.get(
                "fecha_inicio_utc"
            ),

            "Tipo de error": resultado.get(
                "tipo_error"
            ),
        }

        for nombre, valor in detalles.items():

            st.text(
                f"{nombre}: {valor or '—'}"
            )

        if resultado.get(
            "registro_guardado", False
        ):

            st.success(
                "Registro de ejecución guardado."
            )

        else:

            st.warning(
                "No se confirmó el almacenamiento "
                "del registro."
            )

    datos = resultado.get("datos")

    if isinstance(datos, dict):

        with st.expander(
            "📋 Datos originales de la herramienta",
            expanded=False,
        ):

            st.json(datos)


def mostrar_respuesta(
    resultado: dict,
) -> None:
    """Presenta la respuesta devuelta por FastAPI."""

    estado = resultado.get(
        "estado"
    )

    ruta = resultado.get(
        "ruta"
    )

    datos = resultado.get(
        "datos"
    )

    respuesta = resultado.get(
        "respuesta", ""
    )

    if estado == "ok":

        if (
            ruta == "analisis"
            and isinstance(datos, dict)
        ):

            mostrar_clasificacion(datos)

        elif (
            ruta == "metricas"
            and isinstance(datos, dict)
        ):

            mostrar_metricas(datos)

        else:

            st.text(respuesta)

        explicacion = resultado.get(
            "explicacion"
        )

        if explicacion:

            st.divider()

            st.markdown(
                "**Interpretación del agente IA**"
            )

            # Mostrar como texto plano.
            # No ejecutar HTML ni Markdown generado
            # por el modelo de lenguaje.
            st.text(explicacion)

    elif estado == "requiere_informacion":

        st.info(
            "Se necesita información adicional."
        )

        st.text(respuesta)

    elif estado == "fuera_de_alcance":

        st.warning(
            "Solicitud fuera del alcance."
        )

        st.text(respuesta)

    elif estado == "error":

        st.error(
            "No se pudo completar la solicitud."
        )

        st.text(respuesta)

    else:

        st.warning(
            "Estado de ejecución desconocido."
        )

    advertencia = resultado.get(
        "advertencia"
    )

    if advertencia:

        st.warning(
            "La ejecución presenta una advertencia."
        )

        st.text(advertencia)

    mostrar_detalles(resultado)


def mostrar_agente() -> None:
    """Construye la pestaña del agente inteligente."""

    st.subheader(
        "🤖 Agente inteligente de reseñas"
    )

    st.caption(
        "GPT-4.1 mini + Regresión Logística "
        "+ patrones de diseño agéntico"
    )

    if not autorizar_acceso():

        return

    if "agente_historial" not in st.session_state:

        st.session_state[
            "agente_historial"
        ] = []

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "🗑️ Limpiar conversación",
            key="agente_limpiar",
        ):

            st.session_state[
                "agente_historial"
            ] = []

            st.session_state.pop(
                "agente_solicitud", None
            )

    with col2:

        if st.button(
            "🔒 Cerrar sesión del agente",
            key="agente_salir",
        ):

            st.session_state.pop(
                "agente_autorizado", None
            )

            st.session_state.pop(
                "agente_historial", None
            )

            st.session_state.pop(
                "agente_solicitud", None
            )

            st.rerun()

    st.write(
        "Puedes analizar reseñas, solicitar "
        "recomendaciones, conocer el procesamiento "
        "NLP o consultar las métricas del modelo."
    )

    with st.expander(
        "💡 Ejemplos de solicitudes",
        expanded=False,
    ):

        for indice, (titulo, ejemplo) in enumerate(
            EJEMPLOS.items()
        ):

            st.markdown(
                f"**{titulo}**"
            )

            st.code(
                ejemplo,
                language=None,
                wrap_lines=True,
            )

            if st.button(
                "Utilizar ejemplo",
                key=f"agente_ejemplo_{indice}",
            ):

                st.session_state[
                    "agente_solicitud"
                ] = ejemplo

    st.divider()

    # Reservamos el espacio del historial antes
    # de crear el formulario de nuevas solicitudes.

    conversacion = st.container()

    with st.form(
        "form_solicitud_agente",
        clear_on_submit=True,
    ):

        solicitud = st.text_area(
            "Escribe tu solicitud",
            key="agente_solicitud",
            placeholder=(
                "Ejemplo: Analiza esta reseña "
                "y dime qué debería mejorar..."
            ),
            height=120,
            max_chars=5000,
        )

        enviado = st.form_submit_button(
            "Enviar solicitud",
            type="primary",
            use_container_width=True,
        )

    if enviado:

        solicitud = solicitud.strip()

        if not solicitud:

            st.warning(
                "Escribe una solicitud "
                "antes de continuar."
            )

        else:

            try:

                with st.spinner(
                    "El agente está analizando "
                    "tu solicitud..."
                ):

                    resultado = ejecutar_agente(
                        solicitud
                    )

            except ErrorAPI as exc:

                elemento = {
                    "solicitud": solicitud,
                    "resultado": None,
                    "error": str(exc),
                }

            else:

                elemento = {
                    "solicitud": solicitud,
                    "resultado": resultado,
                    "error": None,
                }

            historial = st.session_state[
                "agente_historial"
            ]

            historial.append(elemento)

            # Conservamos como máximo las últimas
            # 10 solicitudes de esta sesión.

            st.session_state[
                "agente_historial"
            ] = historial[-MAX_HISTORIAL:]

    # Mostrar las solicitudes y respuestas.

    with conversacion:

        historial = st.session_state[
            "agente_historial"
        ]

        if not historial:

            with st.chat_message("assistant"):

                st.write(
                    "Hola. Soy el agente inteligente "
                    "de análisis de sentimientos. "
                    "¿En qué puedo ayudarte?"
                )

        for elemento in historial:

            with st.chat_message("user"):

                st.text(
                    elemento["solicitud"]
                )

            with st.chat_message("assistant"):

                if elemento["error"]:

                    st.error(
                        "Error de comunicación "
                        "con el servicio."
                    )

                    st.text(
                        elemento["error"]
                    )

                elif elemento["resultado"]:

                    mostrar_respuesta(
                        elemento["resultado"]
                    )

    st.caption(
        "Cada solicitud se procesa de manera "
        "independiente. El historial es visual "
        "y no se envía como contexto al LLM."
    )
