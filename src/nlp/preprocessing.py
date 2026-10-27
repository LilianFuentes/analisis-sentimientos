"""Procesamiento NLP del proyecto de análisis de sentimientos.

El transformador se guarda junto al vectorizador y al clasificador en un
sklearn.pipeline.Pipeline. Así, en producción se aplica la MISMA limpieza.
"""

from functools import lru_cache
import re
import unicodedata

import spacy
from nltk.stem.snowball import SnowballStemmer
from sklearn.base import BaseEstimator, TransformerMixin
from spacy.lang.es.stop_words import STOP_WORDS

# La negación es esencial para el sentimiento: "es bueno" != "no es bueno".
NEGACIONES = frozenset({"no", "nunca", "ni", "sin", "jamás", "tampoco"})
STOP_WORDS_ES = frozenset(STOP_WORDS) - NEGACIONES

URL_PATTERN = re.compile(r"\b(?:https?://|www\.)\S+", flags=re.IGNORECASE)
ESPACIOS_PATTERN = re.compile(r"\s+")
STEMMER = SnowballStemmer("spanish")


def normalizar_texto(texto: str) -> str:
    """Minúsculas, Unicode NFKC, elimina URLs/números/puntuación/emojis.

    Se mantienen las letras con tildes y la ñ; se preservan negaciones.
    Los signos y símbolos se reemplazan con espacio para evitar unir palabras.
    """
    if not isinstance(texto, str):
        raise TypeError("El texto debe ser una cadena de caracteres")
    texto = unicodedata.normalize("NFKC", texto).lower().strip()
    texto = URL_PATTERN.sub(" ", texto)
    texto = "".join(
        " " if unicodedata.category(caracter)[0] in ("P", "S", "N", "C")
        else caracter
        for caracter in texto
    )
    return ESPACIOS_PATTERN.sub(" ", texto).strip()


@lru_cache(maxsize=2)
def obtener_nlp(metodo: str):
    """Carga spaCy una sola vez por proceso, sin guardarlo en el pickle."""
    if metodo == "lemma":
        try:
            return spacy.load("es_core_news_sm", disable=["parser", "ner"])
        except OSError as exc:
            raise RuntimeError(
                "Falta el modelo de spaCy. Ejecuta: "
                "python -m spacy download es_core_news_sm"
            ) from exc
    if metodo == "stem":
        return spacy.blank("es")  # Solo necesitamos tokenizar
    raise ValueError("metodo debe ser 'stem' o 'lemma'")


def _analizar_doc(doc, metodo: str) -> dict:
    tokens = [token.text for token in doc if not token.is_space]
    conservados = []
    eliminadas = []
    procesados = []

    for token in doc:
        if token.is_space:
            continue
        palabra = token.text.lower()
        if palabra in STOP_WORDS_ES:
            eliminadas.append(palabra)
            continue
        conservados.append(palabra)
        if metodo == "stem":
            forma = STEMMER.stem(palabra)
        else:
            forma = (token.lemma_ or palabra).lower().strip()
        if forma:
            procesados.append(forma)

    return {
        "tokens": tokens,
        "stop_words_eliminadas": eliminadas,
        "tokens_sin_stop_words": conservados,
        "tokens_finales": procesados,
        "texto_procesado": " ".join(procesados),
    }


def ver_pasos(texto: str, metodo: str = "lemma") -> dict:
    """Vista explicativa del MISMO procesador usado al entrenar y predecir."""
    limpio = normalizar_texto(texto)
    nlp = obtener_nlp(metodo)
    datos = _analizar_doc(nlp(limpio), metodo)
    return {"texto_original": texto, "texto_normalizado": limpio, "metodo": metodo, **datos}


class SpanishTextPreprocessor(BaseEstimator, TransformerMixin):
    """Transformador compatible con sklearn (train -> API sin duplicar código)."""

    def __init__(self, metodo: str = "lemma"):
        self.metodo = metodo

    def fit(self, X, y=None):
        if self.metodo not in ("stem", "lemma"):
            raise ValueError("metodo debe ser 'stem' o 'lemma'")
        return self

    def transform(self, X):
        nlp = obtener_nlp(self.metodo)
        limpios = [normalizar_texto(texto) for texto in X]
        return [
            _analizar_doc(doc, self.metodo)["texto_procesado"]
            for doc in nlp.pipe(limpios, batch_size=128)
        ]
