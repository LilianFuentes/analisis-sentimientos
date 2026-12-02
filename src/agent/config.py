
"""Configuración del agente de inteligencia artificial."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


RAIZ = Path(__file__).resolve().parents[2]

# Cargar las variables desde la raíz del proyecto.
load_dotenv(RAIZ / ".env", override=False)


def entero_positivo(nombre: str, defecto: int) -> int:
    """Obtiene y valida un entero positivo de configuración."""

    valor = int(os.getenv(nombre, str(defecto)))

    if valor <= 0:
        raise ValueError(
            f"La variable {nombre} debe ser mayor que cero."
        )

    return valor


@dataclass(frozen=True)
class ConfigAgente:
    """Configuración centralizada del agente."""

    modelo_llm: str
    sentiment_api_url: str

    max_tool_calls: int
    max_llm_calls: int
    max_input_chars: int
    max_output_tokens: int
    timeout_seconds: int

    @property
    def api_key(self) -> str:
        """Obtiene la credencial sin incluirla en el repr."""

        return os.getenv("OPENAI_API_KEY", "").strip()

    def validar(self) -> None:
        """Verifica la configuración requerida."""

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY no está configurada "
                "en el archivo .env"
            )

        if not self.modelo_llm:
            raise ValueError(
                "OPENAI_MODEL no puede estar vacío."
            )

        if not self.sentiment_api_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError(
                "SENTIMENT_API_URL no es una URL válida."
            )


def obtener_config() -> ConfigAgente:
    """Construye la configuración del agente."""

    return ConfigAgente(
        modelo_llm=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ).strip(),

        sentiment_api_url=os.getenv(
            "SENTIMENT_API_URL",
            "http://127.0.0.1:8000"
        ).strip().rstrip("/"),

        max_tool_calls=entero_positivo(
            "AGENT_MAX_TOOL_CALLS", 3
        ),

        max_llm_calls=entero_positivo(
            "AGENT_MAX_LLM_CALLS", 4
        ),

        max_input_chars=entero_positivo(
            "AGENT_MAX_INPUT_CHARS", 5000
        ),

        max_output_tokens=entero_positivo(
            "AGENT_MAX_OUTPUT_TOKENS", 800
        ),

        timeout_seconds=entero_positivo(
            "AGENT_TIMEOUT_SECONDS", 30
        ),
    )
