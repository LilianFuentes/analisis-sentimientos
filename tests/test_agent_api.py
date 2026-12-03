
"""Pruebas del endpoint del agente y cliente HTTP."""

from __future__ import annotations

import os
import unittest

from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.agent_routes import crear_router_agente
from src.agent.schemas import RespuestaAgente

from frontend.api_client import (
    ejecutar_agente,
    ErrorAPI,
)


TOKEN_PRUEBA = "token-ficticio-pruebas"


class TestAPIAgente(unittest.TestCase):

    def setUp(self):

        variables = patch.dict(
            os.environ,
            {
                "AGENT_API_TOKEN": TOKEN_PRUEBA
            },
        )

        variables.start()

        self.addCleanup(
            variables.stop
        )

        simulacion = patch(
            "api.agent_routes.ejecutar_agente"
        )

        self.agente = simulacion.start()

        self.addCleanup(
            simulacion.stop
        )

        self.agente.return_value = (
            RespuestaAgente(
                estado="ok",
                ruta="analisis",
                especialista=(
                    "analisis_sentimientos"
                ),
                herramienta=(
                    "clasificar_sentimiento"
                ),
                respuesta="Sentimiento: NEGATIVO",
                llamadas_llm=2,
                llamadas_herramientas=1,
            )
        )

        app = FastAPI()

        app.include_router(
            crear_router_agente()
        )

        self.cliente = TestClient(app)

        self.addCleanup(
            self.cliente.close
        )

        self.cabeceras = {
            "X-Agent-Token": TOKEN_PRUEBA
        }

    def test_solicitud_autorizada(self):

        respuesta = self.cliente.post(
            "/agent",
            headers=self.cabeceras,
            json={
                "solicitud": (
                    "El producto llegó defectuoso."
                )
            },
        )

        self.assertEqual(
            respuesta.status_code,
            200,
        )

        self.assertEqual(
            respuesta.json()["estado"],
            "ok",
        )

        self.agente.assert_called_once_with(
            "El producto llegó defectuoso."
        )

    def test_solicitud_sin_token(self):

        respuesta = self.cliente.post(
            "/agent",
            json={
                "solicitud": "Producto excelente."
            },
        )

        self.assertEqual(
            respuesta.status_code,
            401,
        )

        self.agente.assert_not_called()

    def test_token_incorrecto(self):

        respuesta = self.cliente.post(
            "/agent",
            headers={
                "X-Agent-Token": "incorrecto"
            },
            json={
                "solicitud": "Producto excelente."
            },
        )

        self.assertEqual(
            respuesta.status_code,
            401,
        )

        self.agente.assert_not_called()

    def test_tipo_incorrecto(self):

        respuesta = self.cliente.post(
            "/agent",
            headers=self.cabeceras,
            json={"solicitud": 12345},
        )

        self.assertEqual(
            respuesta.status_code,
            422,
        )

        self.agente.assert_not_called()

    def test_campo_faltante(self):

        respuesta = self.cliente.post(
            "/agent",
            headers=self.cabeceras,
            json={},
        )

        self.assertEqual(
            respuesta.status_code,
            422,
        )

        self.agente.assert_not_called()

    def test_longitud_excesiva(self):

        respuesta = self.cliente.post(
            "/agent",
            headers=self.cabeceras,
            json={
                "solicitud": "a" * 5001
            },
        )

        self.assertEqual(
            respuesta.status_code,
            422,
        )

        self.agente.assert_not_called()

    def test_servicio_no_configurado(self):

        with patch.dict(
            os.environ,
            {"AGENT_API_TOKEN": ""},
        ):

            respuesta = self.cliente.post(
                "/agent",
                headers=self.cabeceras,
                json={
                    "solicitud": "Producto excelente."
                },
            )

        self.assertEqual(
            respuesta.status_code,
            503,
        )

        self.agente.assert_not_called()

    def test_error_controlado(self):

        self.agente.return_value = (
            RespuestaAgente(
                estado="error",
                respuesta=(
                    "Servicio de predicción "
                    "no disponible."
                ),
                tipo_error="ErrorHerramienta",
            )
        )

        respuesta = self.cliente.post(
            "/agent",
            headers=self.cabeceras,
            json={
                "solicitud": "Producto excelente."
            },
        )

        self.assertEqual(
            respuesta.status_code,
            200,
        )

        self.assertEqual(
            respuesta.json()["estado"],
            "error",
        )


class TestClienteFrontend(unittest.TestCase):

    def setUp(self):

        variables = patch.dict(
            os.environ,
            {
                "AGENT_API_TOKEN": TOKEN_PRUEBA,
                "SENTIMENT_API_URL": (
                    "http://127.0.0.1:8000"
                ),
            },
        )

        variables.start()

        self.addCleanup(
            variables.stop
        )

    @patch("frontend.api_client.requests.Session")
    def test_envio_autorizado(
        self,
        sesion,
    ):

        cliente = (
            sesion.return_value.__enter__.return_value
        )

        respuesta = Mock()

        respuesta.status_code = 200

        respuesta.json.return_value = {
            "estado": "ok",
            "respuesta": "Sentimiento: POSITIVO",
        }

        cliente.post.return_value = respuesta

        resultado = ejecutar_agente(
            "Producto excelente."
        )

        self.assertEqual(
            resultado["estado"],
            "ok",
        )

        argumentos = (
            cliente.post.call_args.kwargs
        )

        self.assertEqual(
            argumentos["headers"]["X-Agent-Token"],
            TOKEN_PRUEBA,
        )

        self.assertFalse(
            argumentos["allow_redirects"]
        )

        self.assertFalse(
            cliente.trust_env
        )

        self.assertEqual(
            cliente.post.call_args.args[0],
            "http://127.0.0.1:8000/agent",
        )

    @patch("frontend.api_client.requests.Session")
    def test_bloquear_destino_externo(
        self,
        sesion,
    ):

        with patch.dict(
            os.environ,
            {
                "SENTIMENT_API_URL": (
                    "https://example.com"
                )
            },
        ):

            with self.assertRaises(ErrorAPI):

                ejecutar_agente(
                    "Producto excelente."
                )

        sesion.assert_not_called()

    @patch("frontend.api_client.requests.Session")
    def test_solicitud_vacia(
        self,
        sesion,
    ):

        with self.assertRaises(ErrorAPI):

            ejecutar_agente("   ")

        sesion.assert_not_called()

    @patch("frontend.api_client.requests.Session")
    def test_rechazar_redireccion(
        self,
        sesion,
    ):

        cliente = (
            sesion.return_value.__enter__.return_value
        )

        respuesta = Mock()

        respuesta.status_code = 302

        cliente.post.return_value = respuesta

        with self.assertRaises(ErrorAPI):

            ejecutar_agente(
                "Producto excelente."
            )

        cliente.post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
