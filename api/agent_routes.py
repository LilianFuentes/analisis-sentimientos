
"""Endpoints REST del agente inteligente de sentimientos."""

from __future__ import annotations

import asyncio
import os
import secrets

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool

from api.schemas import SolicitudAgente

from src.agent.config import obtener_config
from src.agent.orchestrator import OrquestadorAgente
from src.agent.schemas import RespuestaAgente


# Cabecera utilizada para autenticar las solicitudes.
cabecera_token = APIKeyHeader(
    name="X-Agent-Token",
    scheme_name="AgentToken",
    auto_error=False,
)


# Limite de ejecuciones simultaneas por proceso.
MAX_EJECUCIONES_SIMULTANEAS = 2


async def verificar_token(
    token: str | None = Depends(cabecera_token),
) -> None:
    """Comprueba que el cliente este autorizado."""

    token_configurado = os.getenv(
        "AGENT_API_TOKEN", ""
    ).strip()

    if not token_configurado:

        raise HTTPException(
            status_code=503,
            detail=(
                "El servicio del agente "
                "no está configurado."
            ),
        )

    if not token or not secrets.compare_digest(
        token.encode("utf-8"),
        token_configurado.encode("utf-8"),
    ):

        raise HTTPException(
            status_code=401,
            detail=(
                "No está autorizado para "
                "utilizar el agente."
            ),
            headers={
                "WWW-Authenticate": "APIKey"
            },
        )


def ejecutar_agente(
    solicitud: str,
) -> RespuestaAgente:
    """Ejecuta el orquestador existente."""

    config = obtener_config()

    agente = OrquestadorAgente(config)

    return agente.ejecutar(solicitud)


def crear_router_agente() -> APIRouter:
    """Construye las rutas HTTP del agente."""

    router = APIRouter(
        tags=["Agente IA"],
    )

    semaforo = asyncio.Semaphore(
        MAX_EJECUCIONES_SIMULTANEAS
    )

    @router.post(
        "/agent",
        response_model=RespuestaAgente,
        summary="Ejecutar el agente inteligente",
        description=(
            "Interpreta una solicitud mediante un LLM, "
            "selecciona un especialista y utiliza "
            "los servicios reales del primer parcial."
        ),
        dependencies=[
            Depends(verificar_token)
        ],
        responses={
            401: {
                "description": (
                    "Cliente no autorizado."
                )
            },
            503: {
                "description": (
                    "Agente ocupado o no configurado."
                )
            },
        },
    )
    async def ejecutar(
        entrada: SolicitudAgente,
    ) -> RespuestaAgente:

        # Evitar ejecuciones simultaneas excesivas.
        if semaforo.locked():

            raise HTTPException(
                status_code=503,
                detail=(
                    "El agente está ocupado. "
                    "Intenta nuevamente."
                ),
                headers={
                    "Retry-After": "5"
                },
            )

        async with semaforo:

            try:

                resultado = await run_in_threadpool(
                    ejecutar_agente,
                    entrada.solicitud,
                )

            except ValueError as exc:

                raise HTTPException(
                    status_code=503,
                    detail=(
                        "La configuración del "
                        "agente no es válida."
                    ),
                ) from exc

        return resultado

    return router
