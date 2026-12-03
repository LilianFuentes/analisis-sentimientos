
"""Esquemas de datos del agente inteligente."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


RutaAgente = Literal[
    "analisis",
    "nlp",
    "metricas",
    "informacion_incompleta",
    "fuera_de_alcance",
]


EstadoEspecialista = Literal[
    "ok",
    "requiere_informacion",
    "fuera_de_alcance",
    "error",
]


class DecisionRuta(BaseModel):
    """Decisión tomada por el router inteligente."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    ruta: RutaAgente

    texto: str | None = Field(
        default=None,
        max_length=5000,
    )

    call_id: str

    @model_validator(mode="after")
    def validar_decision(self):

        rutas_con_texto = {
            "analisis",
            "nlp",
        }

        if self.ruta in rutas_con_texto:

            if not self.texto or not self.texto.strip():
                raise ValueError(
                    "La ruta seleccionada requiere una reseña."
                )

            self.texto = self.texto.strip()

        elif self.texto is not None:

            raise ValueError(
                "La ruta seleccionada no debe recibir texto."
            )

        return self


class ResultadoEspecialista(BaseModel):
    """Resultado de la ejecución de un especialista."""

    ruta: RutaAgente

    estado: EstadoEspecialista

    especialista: str

    herramienta: str | None = None

    datos: dict[str, Any] | None = None

    mensaje: str | None = None

    llamadas_herramientas: int = Field(
        default=0,
        ge=0,
        le=1,
    )



class RespuestaAgente(BaseModel):
    """Respuesta final estructurada del agente."""

    estado: EstadoEspecialista

    ruta: RutaAgente | None = None

    especialista: str | None = None

    herramienta: str | None = None

    id_llamada_router: str | None = None

    respuesta: str

    explicacion: str | None = None

    datos: dict[str, Any] | None = None

    advertencia: str | None = None

    llamadas_llm: int = Field(
        default=0,
        ge=0,
    )

    llamadas_herramientas: int = Field(
        default=0,
        ge=0,
    )

    # Nuevos atributos de la etapa 6.

    execution_id: str | None = None

    fecha_inicio_utc: str | None = None

    duracion_ms: float = Field(
        default=0,
        ge=0,
    )

    registro_guardado: bool = False

    tipo_error: str | None = None


