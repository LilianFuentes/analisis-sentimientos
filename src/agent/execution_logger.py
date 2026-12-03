
"""Registro persistente de ejecuciones del agente."""

from __future__ import annotations

import json
import math
from pathlib import Path
from threading import Lock
from typing import Any

from src.agent.config import (
    RAIZ,
    ConfigAgente,
    obtener_config,
)

from src.agent.schemas import RespuestaAgente


# Ubicación predeterminada del registro.
ARCHIVO_LOG = (
    RAIZ / "logs" / "agent_executions.jsonl"
)


# Evita escrituras simultáneas desde distintos hilos
# del mismo proceso.
BLOQUEO_ESCRITURA = Lock()


class ErrorRegistro(Exception):
    """Error controlado del sistema de registros."""


class RegistroEjecuciones:
    """Almacena información técnica de cada ejecución."""

    def __init__(
        self,
        config: ConfigAgente | None = None,
        archivo: Path | None = None,
    ) -> None:

        self.config = config or obtener_config()

        self.archivo = (
            Path(archivo)
            if archivo is not None
            else ARCHIVO_LOG
        )

    @staticmethod
    def _numero_seguro(
        valor: Any,
    ) -> int | float | None:

        if (
            isinstance(valor, (int, float))
            and not isinstance(valor, bool)
            and math.isfinite(valor)
        ):
            return valor

        return None

    @staticmethod
    def _cantidad_elementos(
        valor: Any,
    ) -> int | None:

        if isinstance(valor, list):
            return len(valor)

        return None

    def _resumen_nlp(
        self,
        datos: dict,
    ) -> dict[str, Any]:
        """Registra estadísticas NLP sin guardar la reseña."""

        metodo = datos.get("metodo")

        return {
            "metodo": (
                metodo
                if metodo in ("stem", "lemma")
                else None
            ),
            "cantidad_tokens": (
                self._cantidad_elementos(
                    datos.get("tokens")
                )
            ),
            "cantidad_stop_words_eliminadas": (
                self._cantidad_elementos(
                    datos.get("stop_words_eliminadas")
                )
            ),
            "cantidad_tokens_finales": (
                self._cantidad_elementos(
                    datos.get("tokens_finales")
                )
            ),
        }

    def _resumir_resultado(
        self,
        respuesta: RespuestaAgente,
    ) -> dict[str, Any] | None:
        """Extrae únicamente resultados técnicos permitidos."""

        if respuesta.datos is None:
            return None

        datos = respuesta.datos

        if respuesta.ruta == "analisis":

            probabilidades = datos.get(
                "probabilidades", {}
            )

            sentimiento = datos.get("sentimiento")

            return {
                "sentimiento": (
                    sentimiento
                    if sentimiento in (
                        "negativo",
                        "neutral",
                        "positivo",
                    )
                    else None
                ),
                "probabilidades": {
                    clase: self._numero_seguro(
                        probabilidades.get(clase)
                    )
                    for clase in (
                        "negativo",
                        "neutral",
                        "positivo",
                    )
                },
                "preprocesamiento": self._resumen_nlp(
                    datos.get("preprocesamiento", {})
                ),
            }

        if respuesta.ruta == "nlp":

            return self._resumen_nlp(datos)

        if respuesta.ruta == "metricas":

            prueba = datos.get("prueba", {})
            seleccion = datos.get("seleccion", {})

            reporte = prueba.get(
                "classification_report", {}
            )

            neutral = reporte.get("neutral", {})

            return {
                "accuracy": self._numero_seguro(
                    prueba.get("accuracy")
                ),
                "f1_macro": self._numero_seguro(
                    prueba.get("f1_macro")
                ),
                "recall_neutral": self._numero_seguro(
                    neutral.get("recall")
                ),
                "total_errores": self._numero_seguro(
                    prueba.get("total_errores")
                ),
                "modelo": (
                    datos.get("modelo_produccion")
                    if datos.get("modelo_produccion") in (
                        "regresion_logistica",
                        "naive_bayes",
                    )
                    else None
                ),
                "metodo_nlp": (
                    seleccion.get("metodo_nlp")
                    if seleccion.get("metodo_nlp") in (
                        "stem",
                        "lemma",
                    )
                    else None
                ),
            }

        return None

    def construir_registro(
        self,
        solicitud: str,
        respuesta: RespuestaAgente,
    ) -> dict[str, Any]:
        """Construye el objeto que será almacenado."""

        longitud = (
            len(solicitud)
            if isinstance(solicitud, str)
            else None
        )

        error = None

        if respuesta.estado == "error":

            error = {
                "tipo": (
                    respuesta.tipo_error
                    or "ErrorControlado"
                ),
                "mensaje": respuesta.respuesta,
            }

        return {
            "execution_id": respuesta.execution_id,
            "fecha_inicio_utc": (
                respuesta.fecha_inicio_utc
            ),
            "modelo_llm": self.config.modelo_llm,
            "longitud_solicitud": longitud,

            "ruta": respuesta.ruta,
            "especialista": respuesta.especialista,
            "herramienta": respuesta.herramienta,
            "id_llamada_router": (
                respuesta.id_llamada_router
            ),

            "estado": respuesta.estado,

            "llamadas_llm": respuesta.llamadas_llm,
            "llamadas_herramientas": (
                respuesta.llamadas_herramientas
            ),

            "limites": {
                "max_llm_calls": (
                    self.config.max_llm_calls
                ),
                "max_tool_calls": (
                    self.config.max_tool_calls
                ),
                "max_input_chars": (
                    self.config.max_input_chars
                ),
                "max_output_tokens": (
                    self.config.max_output_tokens
                ),
                "timeout_seconds": (
                    self.config.timeout_seconds
                ),
            },

            "duracion_ms": respuesta.duracion_ms,

            "explicacion_generada": (
                respuesta.explicacion is not None
            ),

            "resultado": self._resumir_resultado(
                respuesta
            ),

            "error": error,

            "advertencia": respuesta.advertencia,
        }

    def guardar(
        self,
        solicitud: str,
        respuesta: RespuestaAgente,
    ) -> None:
        """Agrega una ejecución al archivo JSONL."""

        try:

            registro = self.construir_registro(
                solicitud=solicitud,
                respuesta=respuesta,
            )

            contenido = json.dumps(
                registro,
                ensure_ascii=False,
                allow_nan=False,
            )

            with BLOQUEO_ESCRITURA:

                self.archivo.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                with self.archivo.open(
                    "a",
                    encoding="utf-8",
                ) as archivo:

                    archivo.write(contenido + "\n")

        except (
            OSError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:

            raise ErrorRegistro(
                "No fue posible guardar el registro "
                "de ejecución del agente."
            ) from exc
