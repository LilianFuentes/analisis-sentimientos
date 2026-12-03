
"""Cliente para la comunicación con el modelo de lenguaje."""

from __future__ import annotations

from openai import (
    OpenAI,
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
)

from src.agent.config import (
    ConfigAgente,
    obtener_config,
)


class ErrorLLM(Exception):
    """Error controlado del servicio de lenguaje."""


class ClienteLLM:
    """Encapsula la comunicación con OpenAI."""

    def __init__(
        self,
        config: ConfigAgente | None = None
    ) -> None:

        self.config = config or obtener_config()
        self.config.validar()

        self.client = OpenAI(
            api_key=self.config.api_key,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )

    def generar(
        self,
        instrucciones: str,
        mensaje: str
    ) -> str:
        """Genera una respuesta utilizando el LLM."""

        mensaje = mensaje.strip()

        if not mensaje:
            raise ErrorLLM(
                "El mensaje no puede estar vacío."
            )

        if len(mensaje) > self.config.max_input_chars:
            raise ErrorLLM(
                "El mensaje supera la longitud permitida."
            )

        try:
            respuesta = self.client.responses.create(
                model=self.config.modelo_llm,
                instructions=instrucciones,
                input=mensaje,
                max_output_tokens=(
                    self.config.max_output_tokens
                ),
                store=False,
            )

        except AuthenticationError as exc:
            raise ErrorLLM(
                "La API Key de OpenAI no es válida."
            ) from exc

        except RateLimitError as exc:
            raise ErrorLLM(
                "Se alcanzó un límite de uso o "
                "la cuota disponible de OpenAI."
            ) from exc

        except APITimeoutError as exc:
            raise ErrorLLM(
                "El modelo de lenguaje tardó "
                "demasiado en responder."
            ) from exc

        except APIConnectionError as exc:
            raise ErrorLLM(
                "No se pudo conectar con OpenAI."
            ) from exc

        except APIStatusError as exc:
            raise ErrorLLM(
                f"El servicio LLM devolvió "
                f"un error HTTP {exc.status_code}."
            ) from exc

        if respuesta.status != "completed":
            raise ErrorLLM(
                "El modelo no completó la respuesta."
            )

        resultado = respuesta.output_text.strip()

        if not resultado:
            raise ErrorLLM(
                "El modelo de lenguaje devolvió "
                "una respuesta vacía."
            )

        return resultado

    def cerrar(self) -> None:
        """Libera los recursos del cliente HTTP."""

        self.client.close()
