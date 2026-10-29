"""Pruebas de integración con el MODELO REAL de la Etapa 4.

A diferencia de test_api.py (que usa un modelo sintético), estas pruebas
cargan artifacts/modelo_sentimientos.joblib y métricas reales. Se omiten si
faltan los artefactos, por ejemplo tras clonar sin haber entrenado aún.

python -m unittest discover -s tests -p 'test_integration.py' -v
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from api.main import crear_app
from src.nlp.preprocessing import ver_pasos

RAIZ = Path(__file__).resolve().parents[1]
MODEL = RAIZ / "artifacts" / "modelo_sentimientos.joblib"
METRICS = RAIZ / "docs" / "model_metrics.json"
COMPARISON = RAIZ / "docs" / "model_comparison.csv"
REQUIRED = [MODEL, METRICS, COMPARISON]


@unittest.skipUnless(all(p.is_file() for p in REQUIRED),
                     "Faltan artefactos reales: python -m src.models.train")
class TestIntegracionReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Cargar .joblib SOLAMENTE de nuestro entrenamiento local.
        cls.pipeline = joblib.load(MODEL)
        cls.app = crear_app(MODEL, METRICS, COMPARISON)
        cls.context = TestClient(cls.app)
        cls.client = cls.context.__enter__()  # Ejecutar lifespan

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_salud_confirma_modelo_real(self):
        respuesta = self.client.get("/health")
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertTrue(datos["modelo_cargado"])
        self.assertEqual(datos["modelo"], type(self.pipeline.named_steps["modelo"]).__name__)
        self.assertEqual(datos["metodo_nlp"], self.pipeline.named_steps["nlp"].metodo)

    def test_prediccion_coincide_con_pipeline_serializado(self):
        texto = "No me gustó, llegó defectuoso y la batería dura muy poco."
        respuesta = self.client.post("/predict", json={"texto": texto})
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertEqual(datos["sentimiento"], str(self.pipeline.predict([texto])[0]))
        probabilidades = self.pipeline.predict_proba([texto])[0]
        clases = self.pipeline.named_steps["modelo"].classes_
        esperado = dict(zip(map(str, clases), map(float, probabilidades)))
        for clase, prob in esperado.items():
            self.assertAlmostEqual(datos["probabilidades"][clase], prob, delta=0.00002)
        self.assertAlmostEqual(sum(datos["probabilidades"].values()), 1.0, delta=0.0001)

    def test_procesamiento_reutiliza_mismo_modulo_nlp(self):
        texto = "¡NO me gustó la batería!"
        respuesta = self.client.post("/preprocess", json={"texto": texto})
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        metodo = self.pipeline.named_steps["nlp"].metodo
        self.assertEqual(datos, ver_pasos(texto, metodo))
        self.assertEqual(datos["texto_procesado"],
                         self.pipeline.named_steps["nlp"].transform([texto])[0])
        self.assertIn("no", datos["tokens_sin_stop_words"])

    def test_metricas_coinciden_con_archivos_documentados(self):
        respuesta = self.client.get("/metrics")
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        metricas = json.loads(METRICS.read_text(encoding="utf-8"))
        self.assertEqual(datos["prueba"]["f1_macro"], metricas["prueba"]["f1_macro"])
        self.assertEqual(datos["prueba"]["confusion_matrix"],
                         metricas["prueba"]["confusion_matrix"])
        self.assertEqual(len(datos["comparacion"]), 8)

    def test_validaciones_rechazan_entradas_incorrectas(self):
        for invalido in ("", "    ", "a" * 5001, 12, None):
            with self.subTest(valor=str(invalido)[:10]):
                respuesta = self.client.post("/predict", json={"texto": invalido})
                self.assertEqual(respuesta.status_code, 422)


if __name__ == "__main__":
    unittest.main()
