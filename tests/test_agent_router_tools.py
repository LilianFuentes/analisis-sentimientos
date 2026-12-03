
"""Pruebas del Router y las herramientas del agente."""

from __future__ import annotations

import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from src.agent.config import ConfigAgente
from src.agent.router import RouterAgente, ErrorRouter
from src.agent.tools import (
    HerramientasAgente,
    ErrorHerramienta,
)


def crear_config() -> ConfigAgente:

    return ConfigAgente(
        modelo_llm="gpt-4.1-mini",
        sentiment_api_url="http://127.0.0.1:8000",
        max_tool_calls=3,
        max_llm_calls=4,
        max_input_chars=5000,
        max_output_tokens=800,
        timeout_seconds=30,
    )


class TestRouterAgente(unittest.TestCase):

    def setUp(self):

        self.cliente = Mock()
        self.cliente.config = crear_config()

        self.router = RouterAgente(
            self.cliente
        )

    def simular_decision(
        self,
        nombre,
        argumentos,
    ):

        llamada = SimpleNamespace(
            type="function_call",
            name=nombre,
            arguments=json.dumps(
                argumentos,
                ensure_ascii=False,
            ),
            call_id="call_prueba",
        )

        self.cliente.client.responses.create.return_value = (
            SimpleNamespace(
                status="completed",
                output=[llamada],
            )
        )

    def test_ruta_analisis(self):

        texto = "El producto llegó defectuoso."

        self.simular_decision(
            "clasificar_sentimiento",
            {"texto": texto},
        )

        decision = self.router.decidir(
            f"Analiza esta reseña: {texto}"
        )

        self.assertEqual(
            decision.ruta,
            "analisis",
        )

        self.assertEqual(
            decision.texto,
            texto,
        )

    def test_ruta_nlp(self):

        texto = "No me gustó el producto."

        self.simular_decision(
            "procesar_texto",
            {"texto": texto},
        )

        decision = self.router.decidir(
            f"Explica el procesamiento NLP: {texto}"
        )

        self.assertEqual(
            decision.ruta,
            "nlp",
        )

    def test_ruta_metricas(self):

        self.simular_decision(
            "consultar_metricas",
            {},
        )

        decision = self.router.decidir(
            "¿Cuál es el F1 macro?"
        )

        self.assertEqual(
            decision.ruta,
            "metricas",
        )

        self.assertIsNone(
            decision.texto
        )

    def test_solicitud_incompleta(self):

        self.simular_decision(
            "solicitar_informacion",
            {},
        )

        decision = self.router.decidir(
            "Quiero analizar una reseña."
        )

        self.assertEqual(
            decision.ruta,
            "informacion_incompleta",
        )

    def test_fuera_de_alcance(self):

        self.simular_decision(
            "fuera_de_alcance",
            {},
        )

        decision = self.router.decidir(
            "Escribe un programa en Java."
        )

        self.assertEqual(
            decision.ruta,
            "fuera_de_alcance",
        )

    def test_funcion_no_autorizada(self):

        self.simular_decision(
            "funcion_desconocida",
            {},
        )

        with self.assertRaises(ErrorRouter):

            self.router.decidir(
                "Ejecuta una función desconocida."
            )

    def test_texto_modificado(self):

        self.simular_decision(
            "clasificar_sentimiento",
            {
                "texto": "El producto es bueno."
            },
        )

        with self.assertRaises(ErrorRouter):

            self.router.decidir(
                "El producto no es bueno."
            )

    def test_argumentos_adicionales(self):

        self.simular_decision(
            "clasificar_sentimiento",
            {
                "texto": "Producto excelente.",
                "extra": True,
            },
        )

        with self.assertRaises(ErrorRouter):

            self.router.decidir(
                "Producto excelente."
            )

    def test_solicitud_vacia(self):

        with self.assertRaises(ErrorRouter):

            self.router.decidir("   ")

        self.cliente.client.responses.create.assert_not_called()

    def test_solicitud_demasiado_extensa(self):

        with self.assertRaises(ErrorRouter):

            self.router.decidir("a" * 5001)

        self.cliente.client.responses.create.assert_not_called()


class TestHerramientasAgente(unittest.TestCase):

    def setUp(self):

        self.herramientas = HerramientasAgente(
            crear_config()
        )

    def test_herramienta_no_autorizada(self):

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.ejecutar(
                "herramienta_desconocida",
                {},
            )

    def test_argumentos_json_invalidos(self):

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.ejecutar(
                "clasificar_sentimiento",
                "{JSON incorrecto",
            )

    def test_argumentos_faltantes(self):

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.ejecutar(
                "clasificar_sentimiento",
                {},
            )

    def test_texto_vacio(self):

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.clasificar_sentimiento(
                ""
            )

    @patch("src.agent.tools.requests.request")
    def test_servicio_desconectado(
        self,
        solicitud_http,
    ):

        solicitud_http.side_effect = (
            requests.exceptions.ConnectionError()
        )

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.clasificar_sentimiento(
                "El producto es excelente."
            )

    @patch("src.agent.tools.requests.request")
    def test_timeout(
        self,
        solicitud_http,
    ):

        solicitud_http.side_effect = (
            requests.exceptions.Timeout()
        )

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.consultar_metricas()

    @patch("src.agent.tools.requests.request")
    def test_metricas_incompletas(
        self,
        solicitud_http,
    ):

        respuesta = Mock()

        respuesta.status_code = 200

        respuesta.json.return_value = {
            "prueba": {}
        }

        solicitud_http.return_value = respuesta

        with self.assertRaises(ErrorHerramienta):

            self.herramientas.consultar_metricas()


if __name__ == "__main__":
    unittest.main()
