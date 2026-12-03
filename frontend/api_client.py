"""Cliente HTTP para el backend FastAPI de la Etapa 5.

La interfaz NO carga el modelo .joblib ni replica el NLP: consulta la API.
"""

from __future__ import annotations

import os
from typing import Any
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
import requests


DEFAULT_API_URL = "http://127.0.0.1:8000"
# Cargar la configuración desde la raíz del proyecto.
RAIZ = Path(__file__).resolve().parents[1]

load_dotenv(RAIZ / ".env", override=False)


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


def ejecutar_agente(
    solicitud: str,
    timeout: float = 120,
) -> dict[str, Any]:
    """Envía una solicitud al agente mediante FastAPI."""

    if not isinstance(solicitud, str):

        raise ErrorAPI(
            "La solicitud debe ser un texto."
        )

    solicitud = solicitud.strip()

    if not solicitud:

        raise ErrorAPI(
            "Escribe una solicitud antes de continuar."
        )

    if len(solicitud) > 5000:

        raise ErrorAPI(
            "La solicitud no puede superar "
            "los 5000 caracteres."
        )

    # Credencial privada utilizada entre servidores.
    token = os.getenv(
        "AGENT_API_TOKEN", ""
    ).strip()

    if not token:

        raise ErrorAPI(
            "El servicio del agente no está configurado."
        )

    # La URL procede exclusivamente de la configuración.
    base_url = url_predeterminada().strip().rstrip("/")

    # Solo permitimos el backend local de nuestro proyecto.
    try:

        destino = urlsplit(base_url)

        destino_valido = (
            destino.scheme == "http"
            and destino.hostname == "127.0.0.1"
            and destino.port is not None
            and destino.username is None
            and destino.password is None
            and not destino.path
            and not destino.query
            and not destino.fragment
        )

    except ValueError:

        destino_valido = False

    if not destino_valido:

        raise ErrorAPI(
            "La dirección del agente no está autorizada."
        )

    url = f"{base_url}/agent"

    cabeceras = {
        "X-Agent-Token": token,
        "Accept": "application/json",
    }

    try:

        # Evitamos proxies y redirecciones para esta
        # comunicación interna entre servidores.

        with requests.Session() as sesion:

            sesion.trust_env = False

            respuesta = sesion.post(
                url,
                json={
                    "solicitud": solicitud,
                },
                headers=cabeceras,
                timeout=(5, timeout),
                allow_redirects=False,
            )

    except requests.exceptions.Timeout as exc:

        raise ErrorAPI(
            "El agente tardó demasiado en responder. "
            "La ejecución podría continuar en el servidor."
        ) from exc

    except requests.exceptions.ConnectionError as exc:

        raise ErrorAPI(
            "No se pudo conectar con FastAPI. "
            "Comprueba que el backend esté ejecutándose."
        ) from exc

    except requests.exceptions.RequestException as exc:

        raise ErrorAPI(
            "Ocurrió un error de comunicación "
            "con el agente."
        ) from exc

    # Control de respuestas HTTP.

    if respuesta.status_code == 401:

        raise ErrorAPI(
            "El cliente no está autorizado "
            "para utilizar el agente."
        )

    if respuesta.status_code == 422:

        raise ErrorAPI(
            "La solicitud no tiene el formato esperado."
        )

    if respuesta.status_code == 503:

        raise ErrorAPI(
            "El agente está ocupado o no se "
            "encuentra disponible."
        )

    if respuesta.status_code != 200:

        raise ErrorAPI(
            f"El servicio devolvió HTTP "
            f"{respuesta.status_code}."
        )

    try:

        datos = respuesta.json()

    except ValueError as exc:

        raise ErrorAPI(
            "El agente no devolvió un JSON válido."
        ) from exc

    if not isinstance(datos, dict):

        raise ErrorAPI(
            "La respuesta del agente tiene "
            "un formato inesperado."
        )

    estados_permitidos = {
        "ok",
        "error",
        "requiere_informacion",
        "fuera_de_alcance",
    }

    if (
        datos.get("estado") not in estados_permitidos
        or not isinstance(datos.get("respuesta"), str)
    ):

        raise ErrorAPI(
            "La respuesta del agente está incompleta."
        )

    return datos

