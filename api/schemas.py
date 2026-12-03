"""Esquemas de entrada/salida para la API de análisis de sentimientos."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TextoEntrada(BaseModel):
    texto: str = Field(
        ...,
        strict=True,
        min_length=1,
        max_length=5000,
        description="Reseña en español (1 a 5000 caracteres, sin contar espacios externos).",
        examples=["No me gustó el producto, llegó defectuoso."],
    )

    @field_validator("texto")
    @classmethod
    def validar_contenido(cls, value: str) -> str:
        limpio = value.strip()
        if not limpio:
            raise ValueError("El texto no puede estar vacío ni contener solo espacios.")
        return limpio


class PasosPreprocesamiento(BaseModel):
    texto_original: str
    texto_normalizado: str
    metodo: Literal["stem", "lemma"]
    tokens: list[str]
    stop_words_eliminadas: list[str]
    tokens_sin_stop_words: list[str]
    tokens_finales: list[str]
    texto_procesado: str


class PrediccionSalida(BaseModel):
    texto: str
    sentimiento: Literal["negativo", "neutral", "positivo"]
    probabilidades: dict[str, float]
    preprocesamiento: PasosPreprocesamiento


class EstadoServicio(BaseModel):
    estado: Literal["ok"]
    modelo_cargado: bool
    modelo: str
    metodo_nlp: Literal["stem", "lemma"]
    clases: list[str]


class SolicitudAgente(BaseModel):
    """Solicitud enviada al agente inteligente."""

    solicitud: str = Field(
        ...,
        strict=True,
        max_length=5000,
        description=(
            "Solicitud en español para el agente "
            "de análisis de sentimientos."
        ),
        examples=[
            (
                "Analiza esta reseña: "
                "El producto llegó defectuoso."
            ),
            (
                "¿Cuál es el F1 macro "
                "del modelo entrenado?"
            ),
        ],
    )

