"""Pruebas rápidas sin descargar dataset ni entrenar sobre 13.000 textos.

Ejecutar: python -m unittest discover -s tests -p 'test_models.py' -v
"""
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from src.models.train import CLASES, crear_pipeline

EJEMPLOS = [
    ("Excelente producto, funciona bien", "positivo"),
    ("Muy buena calidad, lo recomiendo", "positivo"),
    ("Buen producto y excelente compra", "positivo"),
    ("Producto normal, cumple lo básico", "neutral"),
    ("Está bien, no es especial", "neutral"),
    ("Ni bueno ni malo, regular", "neutral"),
    ("Pésima calidad, no funciona", "negativo"),
    ("Muy malo y defectuoso", "negativo"),
    ("Terrible compra, no recomiendo", "negativo"),
]


class TestModelos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        textos, etiquetas = zip(*EJEMPLOS)
        cls.textos, cls.etiquetas = list(textos), list(etiquetas)

    def test_pipeline_dos_modelos(self):
        for nombre in ("regresion_logistica", "naive_bayes"):
            with self.subTest(nombre=nombre):
                modelo = crear_pipeline("stem", (1, 1), nombre)
                modelo.fit(self.textos, self.etiquetas)
                probs = modelo.predict_proba(["No me gustó el producto"])[0]
                self.assertEqual(len(probs), 3)
                self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5)
                self.assertTrue(set(modelo.predict(self.textos)).issubset(CLASES))

    def test_serializacion_conserva_pipeline(self):
        modelo = crear_pipeline("stem", (1, 2), "naive_bayes")
        modelo.fit(self.textos, self.etiquetas)
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "local.joblib"
            joblib.dump(modelo, ruta)
            recargado = joblib.load(ruta)
            self.assertEqual(
                modelo.predict(["No funciona bien"])[0],
                recargado.predict(["No funciona bien"])[0],
            )
            self.assertEqual(recargado.named_steps["nlp"].metodo, "stem")

    def test_f1_macro(self):
        pred = ["positivo", "neutral", "negativo"]
        verdad = ["positivo", "neutral", "negativo"]
        self.assertAlmostEqual(f1_score(verdad, pred, labels=CLASES, average="macro"), 1.0)


if __name__ == "__main__":
    unittest.main()
