"""Pruebas automatizadas de API sin depender de los 13.000 registros reales.

Desde la raíz: python -m unittest discover -s tests -p 'test_api.py' -v
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from api.main import crear_app
from src.models.train import crear_pipeline


EJEMPLOS = [
    ("Excelente producto funciona bien", "positivo"),
    ("Muy buena calidad lo recomiendo", "positivo"),
    ("Buena compra excelente atención", "positivo"),
    ("Producto normal cumple lo básico", "neutral"),
    ("Está bien es un producto regular", "neutral"),
    ("Ni bueno ni malo es normal", "neutral"),
    ("Pésima calidad no funciona", "negativo"),
    ("Muy malo y defectuoso", "negativo"),
    ("Terrible compra no recomiendo", "negativo"),
]


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        modelo_path = base / "modelo.joblib"
        metricas_path = base / "metricas.json"
        comparacion_path = base / "comparacion.csv"

        pipeline = crear_pipeline("stem", (1, 1), "naive_bayes")
        pipeline.fit([texto for texto, _ in EJEMPLOS], [sent for _, sent in EJEMPLOS])
        joblib.dump(pipeline, modelo_path)

        metricas_path.write_text(json.dumps({
            "fecha_utc": "2026-10-28T12:00:00+00:00",
            "semilla": 42,
            "baseline_f1_macro_validacion": 0.19,
            "seleccion": {"modelo": "naive_bayes", "metodo_nlp": "stem"},
            "prueba": {"f1_macro": 0.60, "accuracy": 0.70, "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        }), encoding="utf-8")
        with comparacion_path.open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=[
                "modelo", "metodo_nlp", "ngramas", "accuracy_validacion",
                "f1_macro_validacion", "caracteristicas_tfidf",
            ])
            escritor.writeheader()
            escritor.writerow({
                "modelo": "naive_bayes", "metodo_nlp": "stem", "ngramas": "(1, 1)",
                "accuracy_validacion": 0.7, "f1_macro_validacion": 0.6,
                "caracteristicas_tfidf": 20,
            })

        app = crear_app(modelo_path, metricas_path, comparacion_path)
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()  # Inicia el lifespan y carga el modelo.

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)
        cls.tmp.cleanup()

    def test_health(self):
        respuesta = self.client.get("/health")
        self.assertEqual(respuesta.status_code, 200)
        self.assertEqual(respuesta.json()["estado"], "ok")
        self.assertTrue(respuesta.json()["modelo_cargado"])
        self.assertEqual(respuesta.json()["metodo_nlp"], "stem")

    def test_prediccion_y_probabilidades(self):
        respuesta = self.client.post("/predict", json={"texto": "No me gustó el producto"})
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertIn(datos["sentimiento"], {"positivo", "negativo", "neutral"})
        self.assertEqual(set(datos["probabilidades"]), {"positivo", "negativo", "neutral"})
        self.assertAlmostEqual(sum(datos["probabilidades"].values()), 1.0, places=4)
        self.assertEqual(datos["preprocesamiento"]["metodo"], "stem")
        self.assertIn("no", datos["preprocesamiento"]["tokens_finales"])

    def test_preprocess_mismo_modulo_nlp(self):
        respuesta = self.client.post("/preprocess", json={"texto": "¡NO funciona! 😠"})
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertEqual(datos["texto_normalizado"], "no funciona")
        self.assertEqual(datos["metodo"], "stem")

    def test_metricas_y_comparacion(self):
        respuesta = self.client.get("/metrics")
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertEqual(datos["modelo_produccion"], "naive_bayes")
        self.assertEqual(datos["prueba"]["f1_macro"], 0.6)
        self.assertIsInstance(datos["comparacion"][0]["f1_macro_validacion"], float)

    def test_rechaza_texto_vacio(self):
        for invalido in ("", "   "):
            with self.subTest(texto=invalido):
                respuesta = self.client.post("/predict", json={"texto": invalido})
                self.assertEqual(respuesta.status_code, 422)

    def test_rechaza_texto_largo_y_formato_incorrecto(self):
        for invalido in ("x" * 5001, 23, None):
            with self.subTest(tipo=str(type(invalido))):
                respuesta = self.client.post("/predict", json={"texto": invalido})
                self.assertEqual(respuesta.status_code, 422)

    def test_documentacion_disponible(self):
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)
        self.assertEqual(self.client.get("/docs").status_code, 200)

    def test_falla_clara_si_falta_modelo(self):
        with tempfile.TemporaryDirectory() as base:
            app = crear_app(
                modelo_path=Path(base) / "no_existe.joblib",
                metricas_path=Path(base) / "no_existe.json",
                comparacion_path=Path(base) / "no_existe.csv",
            )
            with self.assertRaisesRegex(FileNotFoundError, "python -m src.models.train"):
                with TestClient(app):
                    pass


if __name__ == "__main__":
    unittest.main()
