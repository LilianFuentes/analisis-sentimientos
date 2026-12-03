
"""Herramientas del agente de análisis de sentimientos."""

from __future__ import annotations

import json
from typing import Any

import requests
from pydantic import ValidationError

from api.schemas import (
    TextoEntrada,
    PrediccionSalida,
    PasosPreprocesamiento,
)

from src.agent.config import ConfigAgente, obtener_config


class ErrorHerramienta(Exception):
    """Error controlado durante la ejecución de una herramienta."""


# Esquema de argumentos para herramientas que reciben texto.
PARAMETROS_TEXTO = {
    "type": "object",
    "properties": {
        "texto": {
            "type": "string",
            "description": (
                "Reseña original del producto en español. "
                "Debe conservarse sin modificar su significado."
            ),
        }
    },
    "required": ["texto"],
    "additionalProperties": False,
}


# Herramientas que serán presentadas al modelo de lenguaje.
HERRAMIENTAS = [
    {
        "type": "function",
        "name": "clasificar_sentimiento",
        "description": (
            "Clasifica una reseña de productos utilizando "
            "el modelo de Regresión Logística del primer parcial. "
            "Devuelve el sentimiento, probabilidades y "
            "procesamiento NLP real."
        ),
        "parameters": PARAMETROS_TEXTO,
        "strict": True,
    },
    {
        "type": "function",
        "name": "procesar_texto",
        "description": (
            "Obtiene las etapas reales del procesamiento "
            "NLP de una reseña: normalización, tokenización, "
            "stop words y lematización."
        ),
        "parameters": PARAMETROS_TEXTO,
        "strict": True,
    },
    {
        "type": "function",
        "name": "consultar_metricas",
        "description": (
            "Consulta las métricas reales del modelo, "
            "incluyendo F1 macro, accuracy, configuración "
            "seleccionada y comparación de experimentos."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class HerramientasAgente:
    """Conecta el agente con los servicios existentes."""

    def __init__(
        self,
        config: ConfigAgente | None = None
    ) -> None:

        self.config = config or obtener_config()
        self.base_url = self.config.sentiment_api_url

    def _validar_texto(self, texto: str) -> str:
        """Reutiliza la validación de la API original."""

        try:
            entrada = TextoEntrada(texto=texto)
        except ValidationError as exc:
            raise ErrorHerramienta(
                "La reseña debe contener entre 1 y "
                "5000 caracteres y no puede estar vacía."
            ) from exc

        if len(entrada.texto) > self.config.max_input_chars:
            raise ErrorHerramienta(
                "La reseña supera el límite del agente."
            )

        return entrada.texto

    def _solicitar(
        self,
        metodo: str,
        ruta: str,
        datos: dict | None = None,
    ) -> dict[str, Any]:
        """Realiza una solicitud HTTP a FastAPI."""

        url = f"{self.base_url}{ruta}"

        try:
            respuesta = requests.request(
                method=metodo,
                url=url,
                json=datos,
                timeout=self.config.timeout_seconds,
                allow_redirects=False,
            )

        except requests.exceptions.Timeout as exc:
            raise ErrorHerramienta(
                "El servicio de sentimientos tardó "
                "demasiado en responder."
            ) from exc

        except requests.exceptions.ConnectionError as exc:
            raise ErrorHerramienta(
                "No se pudo conectar con el servicio "
                "de análisis de sentimientos."
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise ErrorHerramienta(
                "Error de comunicación con FastAPI."
            ) from exc

        if not 200 <= respuesta.status_code < 300:
            raise ErrorHerramienta(
                f"FastAPI devolvió HTTP "
                f"{respuesta.status_code}."
            )

        try:
            resultado = respuesta.json()

        except ValueError as exc:
            raise ErrorHerramienta(
                "FastAPI no devolvió un JSON válido."
            ) from exc

        if not isinstance(resultado, dict):
            raise ErrorHerramienta(
                "Formato inesperado en la respuesta."
            )

        return resultado

    def clasificar_sentimiento(
        self,
        texto: str
    ) -> dict[str, Any]:
        """Ejecuta el modelo original del primer parcial."""

        texto = self._validar_texto(texto)

        resultado = self._solicitar(
            metodo="POST",
            ruta="/predict",
            datos={"texto": texto},
        )

        try:
            prediccion = PrediccionSalida.model_validate(
                resultado
            )
        except ValidationError as exc:
            raise ErrorHerramienta(
                "La predicción no tiene el formato esperado."
            ) from exc

        return prediccion.model_dump()

    def procesar_texto(
        self,
        texto: str
    ) -> dict[str, Any]:
        """Consulta el procesamiento NLP original."""

        texto = self._validar_texto(texto)

        resultado = self._solicitar(
            metodo="POST",
            ruta="/preprocess",
            datos={"texto": texto},
        )

        try:
            pasos = PasosPreprocesamiento.model_validate(
                resultado
            )
        except ValidationError as exc:
            raise ErrorHerramienta(
                "El procesamiento NLP tiene un formato inválido."
            ) from exc

        return pasos.model_dump()

    def consultar_metricas(self) -> dict[str, Any]:
        """Obtiene las métricas del modelo entrenado."""

        resultado = self._solicitar(
            metodo="GET",
            ruta="/metrics",
        )

        if not {"seleccion", "prueba", "comparacion"}.issubset(
            resultado
        ):
            raise ErrorHerramienta(
                "La respuesta de métricas está incompleta."
            )

        return resultado

    def ejecutar(
        self,
        nombre: str,
        argumentos: dict | str,
    ) -> dict[str, Any]:
        """Ejecuta únicamente herramientas autorizadas."""

        permitidas = {
            "clasificar_sentimiento": self.clasificar_sentimiento,
            "procesar_texto": self.procesar_texto,
            "consultar_metricas": self.consultar_metricas,
        }

        if nombre not in permitidas:
            raise ErrorHerramienta(
                "La herramienta solicitada no está permitida."
            )

        if isinstance(argumentos, str):
            try:
                argumentos = json.loads(argumentos)
            except json.JSONDecodeError as exc:
                raise ErrorHerramienta(
                    "Los argumentos no son un JSON válido."
                ) from exc

        if not isinstance(argumentos, dict):
            raise ErrorHerramienta(
                "Los argumentos deben ser un objeto JSON."
            )

        esperados = (
            set()
            if nombre == "consultar_metricas"
            else {"texto"}
        )

        if set(argumentos) != esperados:
            raise ErrorHerramienta(
                "Los argumentos de la herramienta son inválidos."
            )

        return permitidas[nombre](**argumentos)
