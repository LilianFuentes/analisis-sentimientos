"""Cliente HTTP para el backend FastAPI de la Etapa 5.

La interfaz NO carga el modelo .joblib ni replica el NLP: consulta la API.
"""

from __future__ import annotations

import os
from typing import Any

import requests


DEFAULT_API_URL = "http://127.0.0.1:8000"


class ErrorAPI(Exception):
    """Error de conexión, validación o respuesta de FastAPI."""


def url_predeterminada() -> str:
    return os.environ.get("SENTIMENT_API_URL", DEFAULT_API_URL)


def _base_url(url: str | None) -> str:
    resultado = (url if url is not None else url_predeterminada()).strip().rstrip("/")
    if not resultado.startswith(("http://", "https://")):
        raise ErrorAPI("La URL de FastAPI debe empezar con http:// o https://")
    return resultado


def _detalle_error(respuesta: requests.Response) -> str:
    try:
        contenido = respuesta.json()
    except ValueError:
        return respuesta.text.strip()[:250] or "Error sin detalle"
    detalle = contenido.get("detail") if isinstance(contenido, dict) else None
    if isinstance(detalle, list):
        mensajes = [str(e.get("msg", e)) if isinstance(e, dict) else str(e) for e in detalle]
        return "; ".join(mensajes)
    return str(detalle) if detalle is not None else f"HTTP {respuesta.status_code}"


def _solicitar(
    metodo: str,
    ruta: str,
    *,
    url: str | None = None,
    texto: str | None = None,
    timeout: float = 15,
) -> dict[str, Any]:
    destino = f"{_base_url(url)}{ruta}"
    try:
        if metodo == "GET":
            respuesta = requests.get(destino, timeout=timeout)
        elif metodo == "POST":
            respuesta = requests.post(destino, json={"texto": texto}, timeout=timeout)
        else:
            raise ValueError("Método HTTP no admitido")
    except requests.exceptions.Timeout as exc:
        raise ErrorAPI("La API tardó demasiado en responder. Comprueba que el servidor siga activo.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise ErrorAPI("No se pudo conectar con FastAPI. Inicia Uvicorn en otra terminal, puerto 8000.") from exc
    except requests.exceptions.RequestException as exc:
        raise ErrorAPI(f"Fallo en la comunicación con FastAPI: {exc}") from exc

    if not respuesta.ok:
        raise ErrorAPI(f"FastAPI devolvió HTTP {respuesta.status_code}: {_detalle_error(respuesta)}")
    try:
        datos = respuesta.json()
    except ValueError as exc:
        raise ErrorAPI("La API no devolvió un JSON válido.") from exc
    if not isinstance(datos, dict):
        raise ErrorAPI("La API devolvió una respuesta JSON inesperada.")
    return datos


def _validar_texto(texto: str) -> str:
    if not isinstance(texto, str) or not texto.strip():
        raise ErrorAPI("Escribe una reseña antes de continuar.")
    texto = texto.strip()
    if len(texto) > 5000:
        raise ErrorAPI("El texto no puede superar los 5000 caracteres.")
    return texto


def estado(url: str | None = None) -> dict[str, Any]:
    return _solicitar("GET", "/health", url=url, timeout=3)


def predecir(texto: str, url: str | None = None) -> dict[str, Any]:
    return _solicitar("POST", "/predict", texto=_validar_texto(texto), url=url)


def preprocesar(texto: str, url: str | None = None) -> dict[str, Any]:
    return _solicitar("POST", "/preprocess", texto=_validar_texto(texto), url=url)


def metricas(url: str | None = None) -> dict[str, Any]:
    return _solicitar("GET", "/metrics", url=url)
