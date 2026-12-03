
"""Router inteligente basado en un modelo de lenguaje."""

from __future__ import annotations

import json

from openai import OpenAIError
from pydantic import ValidationError

from src.agent.config import obtener_config
from src.agent.llm_client import ClienteLLM, ErrorLLM
from src.agent.prompts import PROMPT_ROUTER
from src.agent.schemas import DecisionRuta
from src.agent.tools import HERRAMIENTAS


class ErrorRouter(Exception):
    """Error controlado durante el enrutamiento."""


# Funciones de control.
# No ejecutan solicitudes HTTP a FastAPI.

FUNCIONES_CONTROL = [
    {
        "type": "function",
        "name": "solicitar_informacion",
        "description": (
            "Selecciona esta función cuando el usuario "
            "no proporciona la reseña necesaria."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "fuera_de_alcance",
        "description": (
            "Selecciona esta función cuando la solicitud "
            "no pertenece a las funcionalidades del agente."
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


# Reutilizamos las herramientas de la etapa 3.

FUNCIONES_ROUTER = [
    *HERRAMIENTAS,
    *FUNCIONES_CONTROL,
]


RUTAS_POR_FUNCION = {
    "clasificar_sentimiento": "analisis",
    "procesar_texto": "nlp",
    "consultar_metricas": "metricas",
    "solicitar_informacion": "informacion_incompleta",
    "fuera_de_alcance": "fuera_de_alcance",
}


class RouterAgente:
    """Selecciona una ruta utilizando el LLM."""

    def __init__(
        self,
        cliente: ClienteLLM
    ) -> None:

        self.cliente = cliente
        self.config = cliente.config

    def _validar_solicitud(
        self,
        solicitud: str
    ) -> str:

        if not isinstance(solicitud, str):
            raise ErrorRouter(
                "La solicitud debe ser un texto."
            )

        solicitud = solicitud.strip()

        if not solicitud:
            raise ErrorRouter(
                "La solicitud no puede estar vacía."
            )

        if len(solicitud) > self.config.max_input_chars:
            raise ErrorRouter(
                "La solicitud supera la longitud permitida."
            )

        return solicitud

    def _interpretar_decision(
        self,
        nombre: str,
        argumentos_json: str,
        call_id: str,
        solicitud: str,
    ) -> DecisionRuta:

        if nombre not in RUTAS_POR_FUNCION:
            raise ErrorRouter(
                "El modelo seleccionó una función no permitida."
            )

        try:
            argumentos = json.loads(argumentos_json)

        except json.JSONDecodeError as exc:

            raise ErrorRouter(
                "El router devolvió argumentos JSON inválidos."
            ) from exc

        if not isinstance(argumentos, dict):
            raise ErrorRouter(
                "Los argumentos deben ser un objeto JSON."
            )

        ruta = RUTAS_POR_FUNCION[nombre]

        requiere_texto = ruta in {
            "analisis",
            "nlp",
        }

        esperados = (
            {"texto"} if requiere_texto else set()
        )

        if set(argumentos) != esperados:
            raise ErrorRouter(
                "Los argumentos no corresponden "
                "a la ruta seleccionada."
            )

        texto = argumentos.get("texto")

        try:
            decision = DecisionRuta(
                ruta=ruta,
                texto=texto,
                call_id=call_id,
            )

        except ValidationError as exc:

            raise ErrorRouter(
                "La decisión del router no es válida."
            ) from exc

        # Verificamos que GPT no haya inventado,
        # traducido o modificado el texto de la reseña.

        if decision.texto is not None:

            if len(decision.texto) > self.config.max_input_chars:
                raise ErrorRouter(
                    "El texto extraído supera el límite permitido."
                )

            if decision.texto not in solicitud:
                raise ErrorRouter(
                    "El texto extraído no coincide "
                    "con la solicitud original."
                )

        return decision

    def decidir(
        self,
        solicitud: str
    ) -> DecisionRuta:

        solicitud = self._validar_solicitud(
            solicitud
        )

        try:

            respuesta = self.cliente.client.responses.create(
                model=self.config.modelo_llm,
                instructions=PROMPT_ROUTER,
                input=solicitud,
                tools=FUNCIONES_ROUTER,
                tool_choice="required",
                parallel_tool_calls=False,
                max_output_tokens=(
                    self.config.max_output_tokens
                ),
                store=False,
            )

        except OpenAIError as exc:

            raise ErrorLLM(
                "No se pudo obtener una decisión del router: "
                f"{type(exc).__name__}"
            ) from exc

        if respuesta.status != "completed":
            raise ErrorRouter(
                "El modelo no completó la decisión."
            )

        llamadas = [
            item
            for item in respuesta.output
            if item.type == "function_call"
        ]

        if len(llamadas) != 1:
            raise ErrorRouter(
                "El router debe seleccionar "
                "exactamente una función."
            )

        llamada = llamadas[0]

        return self._interpretar_decision(
            nombre=llamada.name,
            argumentos_json=llamada.arguments,
            call_id=llamada.call_id,
            solicitud=solicitud,
        )
