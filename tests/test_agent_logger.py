
"""Pruebas del registro persistente del agente."""

from __future__ import annotations

import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.agent.execution_logger import (
    RegistroEjecuciones,
    ErrorRegistro,
)

from src.agent.schemas import RespuestaAgente


class TestRegistroEjecuciones(unittest.TestCase):

    def setUp(self):

        self.temporal = TemporaryDirectory()

        self.addCleanup(
            self.temporal.cleanup
        )

        self.archivo = (
            Path(self.temporal.name)
            / "agent_test.jsonl"
        )

        self.registro = RegistroEjecuciones(
            archivo=self.archivo
        )

    def crear_respuesta(self):

        return RespuestaAgente(
            estado="ok",
            ruta="analisis",
            especialista="analisis_sentimientos",
            herramienta="clasificar_sentimiento",
            respuesta="Sentimiento: NEGATIVO",
            explicacion=(
                "EXPLICACION_PRIVADA_DE_PRUEBA"
            ),
            datos={
                "texto": "RESENA_PRIVADA_DE_PRUEBA",
                "sentimiento": "negativo",
                "probabilidades": {
                    "negativo": 0.87391,
                    "neutral": 0.08795,
                    "positivo": 0.03814,
                },
                "preprocesamiento": {
                    "metodo": "lemma",
                    "tokens": [],
                    "stop_words_eliminadas": [],
                    "tokens_finales": [],
                },
            },
            llamadas_llm=2,
            llamadas_herramientas=1,
            execution_id=str(uuid4()),
            fecha_inicio_utc=(
                "2026-12-03T12:00:00+00:00"
            ),
            duracion_ms=1500,
        )

    def test_crear_archivo(self):

        respuesta = self.crear_respuesta()

        self.registro.guardar(
            "Solicitud de prueba",
            respuesta,
        )

        self.assertTrue(
            self.archivo.is_file()
        )

    def test_agregar_sin_sobrescribir(self):

        primera = self.crear_respuesta()
        segunda = self.crear_respuesta()

        self.registro.guardar(
            "Primera solicitud",
            primera,
        )

        self.registro.guardar(
            "Segunda solicitud",
            segunda,
        )

        lineas = self.archivo.read_text(
            encoding="utf-8"
        ).splitlines()

        self.assertEqual(
            len(lineas),
            2,
        )

        self.assertNotEqual(
            json.loads(lineas[0])["execution_id"],
            json.loads(lineas[1])["execution_id"],
        )

    def test_proteger_datos_privados(self):

        respuesta = self.crear_respuesta()

        self.registro.guardar(
            "SOLICITUD_PRIVADA_DE_PRUEBA",
            respuesta,
        )

        contenido = self.archivo.read_text(
            encoding="utf-8"
        )

        self.assertNotIn(
            "SOLICITUD_PRIVADA_DE_PRUEBA",
            contenido,
        )

        self.assertNotIn(
            "RESENA_PRIVADA_DE_PRUEBA",
            contenido,
        )

        self.assertNotIn(
            "EXPLICACION_PRIVADA_DE_PRUEBA",
            contenido,
        )

    def test_registrar_error(self):

        respuesta = RespuestaAgente(
            estado="error",
            respuesta=(
                "La solicitud no puede estar vacía."
            ),
            tipo_error="EntradaInvalida",
            execution_id=str(uuid4()),
        )

        self.registro.guardar(
            "",
            respuesta,
        )

        datos = json.loads(
            self.archivo.read_text(
                encoding="utf-8"
            ).strip()
        )

        self.assertEqual(
            datos["error"]["tipo"],
            "EntradaInvalida",
        )

        self.assertEqual(
            datos["llamadas_llm"],
            0,
        )

    def test_fallo_escritura(self):

        registro_invalido = RegistroEjecuciones(
            archivo=Path(self.temporal.name)
        )

        with self.assertRaises(ErrorRegistro):

            registro_invalido.guardar(
                "Solicitud de prueba",
                self.crear_respuesta(),
            )


if __name__ == "__main__":
    unittest.main()
