
"""Pruebas automatizadas del orquestador."""

from __future__ import annotations

import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.agent.config import ConfigAgente
from src.agent.execution_logger import RegistroEjecuciones
from src.agent.orchestrator import OrquestadorAgente

from src.agent.schemas import (
    DecisionRuta,
    ResultadoEspecialista,
)

from src.agent.llm_client import ErrorLLM


class TestOrquestadorAgente(unittest.TestCase):

    def setUp(self):

        self.temporal = TemporaryDirectory()

        self.addCleanup(
            self.temporal.cleanup
        )

        self.archivo_log = (
            Path(self.temporal.name)
            / "ejecuciones.jsonl"
        )

        self.texto = (
            "El producto llegó defectuoso "
            "y no funciona."
        )

        self.datos = {
            "texto": self.texto,
            "sentimiento": "negativo",
            "probabilidades": {
                "negativo": 0.87391,
                "neutral": 0.08795,
                "positivo": 0.03814,
            },
            "preprocesamiento": {
                "metodo": "lemma",
                "tokens": [
                    "el",
                    "producto",
                    "llegó",
                    "defectuoso",
                    "y",
                    "no",
                    "funciona",
                ],
                "stop_words_eliminadas": [
                    "el", "llegó", "y"
                ],
                "tokens_finales": [
                    "producto",
                    "defectuoso",
                    "no",
                    "funcionar",
                ],
            },
        }

    def crear_agente(
        self,
        max_llm_calls=4,
    ):

        config = ConfigAgente(
            modelo_llm="gpt-4.1-mini",
            sentiment_api_url=(
                "http://127.0.0.1:8000"
            ),
            max_tool_calls=3,
            max_llm_calls=max_llm_calls,
            max_input_chars=5000,
            max_output_tokens=800,
            timeout_seconds=30,
        )

        registro = RegistroEjecuciones(
            config=config,
            archivo=self.archivo_log,
        )

        return OrquestadorAgente(
            config=config,
            registro=registro,
        )

    def ejecutar_simulado(
        self,
        max_llm_calls=4,
        fallo_explicacion=False,
        fallo_herramienta=False,
        fuera_de_alcance=False,
        informacion_incompleta=False,
    ):

        agente = self.crear_agente(
            max_llm_calls
        )

        with (
            patch(
                "src.agent.orchestrator.ClienteLLM"
            ) as cliente,
            patch(
                "src.agent.orchestrator.RouterAgente"
            ) as router,
            patch(
                "src.agent.orchestrator.EspecialistasAgente"
            ) as especialistas,
            patch.object(
                agente,
                "_generar_explicacion",
            ) as explicacion,
        ):

            decision = DecisionRuta(
                ruta="analisis",
                texto=self.texto,
                call_id="call_prueba",
            )

            resultado = ResultadoEspecialista(
                ruta="analisis",
                estado="ok",
                especialista="analisis_sentimientos",
                herramienta="clasificar_sentimiento",
                datos=self.datos,
                llamadas_herramientas=1,
            )

            solicitud = self.texto

            if fallo_herramienta:

                resultado = ResultadoEspecialista(
                    ruta="analisis",
                    estado="error",
                    especialista="analisis_sentimientos",
                    herramienta="clasificar_sentimiento",
                    mensaje=(
                        "No se pudo conectar "
                        "con el servicio."
                    ),
                    llamadas_herramientas=1,
                )

            if fuera_de_alcance:

                solicitud = (
                    "Escribe un programa en Java."
                )

                decision = DecisionRuta(
                    ruta="fuera_de_alcance",
                    call_id="call_prueba",
                )

                resultado = ResultadoEspecialista(
                    ruta="fuera_de_alcance",
                    estado="fuera_de_alcance",
                    especialista="control_alcance",
                    mensaje=(
                        "Solicitud fuera del alcance."
                    ),
                )

            if informacion_incompleta:

                solicitud = (
                    "Quiero analizar una reseña."
                )

                decision = DecisionRuta(
                    ruta="informacion_incompleta",
                    call_id="call_prueba",
                )

                resultado = ResultadoEspecialista(
                    ruta="informacion_incompleta",
                    estado="requiere_informacion",
                    especialista="control_solicitudes",
                    mensaje="Proporciona una reseña.",
                )

            router.return_value.decidir.return_value = (
                decision
            )

            especialistas.return_value.ejecutar.return_value = (
                resultado
            )

            explicacion.return_value = (
                "El cliente informa que recibió "
                "un producto defectuoso."
            )

            if fallo_explicacion:

                explicacion.side_effect = ErrorLLM(
                    "Fallo simulado del LLM."
                )

            respuesta = agente.ejecutar(
                solicitud
            )

            cliente.return_value.cerrar.assert_called_once()

            return SimpleNamespace(
                respuesta=respuesta,
                llamadas_explicacion=(
                    explicacion.call_count
                ),
                llamadas_router=(
                    router.return_value.decidir.call_count
                ),
            )

    def test_clasificacion_exitosa(self):

        prueba = self.ejecutar_simulado()

        respuesta = prueba.respuesta

        self.assertEqual(
            respuesta.estado,
            "ok",
        )

        self.assertEqual(
            respuesta.datos["sentimiento"],
            "negativo",
        )

        self.assertEqual(
            respuesta.llamadas_llm,
            2,
        )

        self.assertEqual(
            respuesta.llamadas_herramientas,
            1,
        )

        self.assertEqual(
            prueba.llamadas_explicacion,
            1,
        )

        self.assertTrue(
            respuesta.registro_guardado
        )

    def test_limite_llm(self):

        prueba = self.ejecutar_simulado(
            max_llm_calls=1
        )

        respuesta = prueba.respuesta

        self.assertEqual(
            respuesta.estado,
            "ok",
        )

        self.assertEqual(
            respuesta.llamadas_llm,
            1,
        )

        self.assertIsNone(
            respuesta.explicacion
        )

        self.assertIsNotNone(
            respuesta.advertencia
        )

        self.assertEqual(
            prueba.llamadas_explicacion,
            0,
        )

    def test_fallo_explicacion(self):

        prueba = self.ejecutar_simulado(
            fallo_explicacion=True
        )

        respuesta = prueba.respuesta

        self.assertEqual(
            respuesta.estado,
            "ok",
        )

        self.assertIsNotNone(
            respuesta.datos
        )

        self.assertIsNone(
            respuesta.explicacion
        )

        self.assertIsNotNone(
            respuesta.advertencia
        )

        self.assertEqual(
            respuesta.llamadas_llm,
            2,
        )

    def test_fallo_herramienta(self):

        prueba = self.ejecutar_simulado(
            fallo_herramienta=True
        )

        respuesta = prueba.respuesta

        self.assertEqual(
            respuesta.estado,
            "error",
        )

        self.assertEqual(
            respuesta.tipo_error,
            "ErrorHerramienta",
        )

        self.assertEqual(
            respuesta.llamadas_llm,
            1,
        )

        self.assertEqual(
            prueba.llamadas_explicacion,
            0,
        )

        self.assertIsNone(
            respuesta.datos
        )

    def test_fuera_de_alcance(self):

        prueba = self.ejecutar_simulado(
            fuera_de_alcance=True
        )

        self.assertEqual(
            prueba.respuesta.estado,
            "fuera_de_alcance",
        )

        self.assertEqual(
            prueba.respuesta.llamadas_herramientas,
            0,
        )

        self.assertEqual(
            prueba.llamadas_explicacion,
            0,
        )

    def test_informacion_incompleta(self):

        prueba = self.ejecutar_simulado(
            informacion_incompleta=True
        )

        self.assertEqual(
            prueba.respuesta.estado,
            "requiere_informacion",
        )

        self.assertEqual(
            prueba.respuesta.llamadas_herramientas,
            0,
        )

        self.assertEqual(
            prueba.llamadas_explicacion,
            0,
        )

    def test_entrada_vacia(self):

        agente = self.crear_agente()

        with patch(
            "src.agent.orchestrator.ClienteLLM"
        ) as cliente:

            respuesta = agente.ejecutar("")

            cliente.assert_not_called()

        self.assertEqual(
            respuesta.estado,
            "error",
        )

        self.assertEqual(
            respuesta.tipo_error,
            "EntradaInvalida",
        )

        self.assertEqual(
            respuesta.llamadas_llm,
            0,
        )

        self.assertTrue(
            respuesta.registro_guardado
        )

    def test_entrada_demasiado_extensa(self):

        agente = self.crear_agente()

        with patch(
            "src.agent.orchestrator.ClienteLLM"
        ) as cliente:

            respuesta = agente.ejecutar(
                "a" * 5001
            )

            cliente.assert_not_called()

        self.assertEqual(
            respuesta.estado,
            "error",
        )

        self.assertEqual(
            respuesta.llamadas_llm,
            0,
        )

    def test_probabilidades_invalidas(self):

        self.datos["probabilidades"] = {
            "negativo": 0.9,
            "neutral": 0.5,
            "positivo": 0.2,
        }

        prueba = self.ejecutar_simulado()

        self.assertEqual(
            prueba.respuesta.estado,
            "error",
        )

        self.assertEqual(
            prueba.respuesta.tipo_error,
            "RespuestaHerramientaInvalida",
        )

        self.assertEqual(
            prueba.llamadas_explicacion,
            0,
        )

    def test_registro_persistente(self):

        prueba = self.ejecutar_simulado()

        contenido = self.archivo_log.read_text(
            encoding="utf-8"
        )

        registro = json.loads(
            contenido.strip()
        )

        self.assertEqual(
            registro["execution_id"],
            prueba.respuesta.execution_id,
        )

        self.assertEqual(
            registro["estado"],
            "ok",
        )

        self.assertEqual(
            registro["llamadas_llm"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
