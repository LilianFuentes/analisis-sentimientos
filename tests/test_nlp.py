"""Ejecutar: python -m unittest discover -s tests -p 'test_nlp.py' -v"""

import unittest

import spacy
from sklearn.base import clone

from src.nlp.preprocessing import (
    SpanishTextPreprocessor,
    normalizar_texto,
    ver_pasos,
)


class TestNLP(unittest.TestCase):
    def test_normalizacion(self):
        texto = "¡CAFÉ, Ñandú! 😃 123 https://ejemplo.com"
        self.assertEqual(normalizar_texto(texto), "café ñandú")

    def test_no_se_elimina_negacion(self):
        pasos = ver_pasos("NO es bueno", metodo="stem")
        self.assertIn("no", pasos["tokens_sin_stop_words"])
        self.assertNotIn("es", pasos["tokens_sin_stop_words"])

    def test_procesador_sklearn(self):
        procesador = SpanishTextPreprocessor(metodo="stem")
        resultado = procesador.fit_transform(["La cámara es muy buena", "No funciona"])
        self.assertEqual(len(resultado), 2)
        self.assertIsInstance(resultado[0], str)
        self.assertEqual(clone(procesador).get_params()["metodo"], "stem")

    def test_detalle_coincide_con_transform(self):
        texto = "No recomiendo este teléfono: batería mala."
        detalle = ver_pasos(texto, metodo="stem")
        self.assertEqual(
            detalle["texto_procesado"],
            SpanishTextPreprocessor(metodo="stem").transform([texto])[0],
        )

    @unittest.skipUnless(spacy.util.is_package("es_core_news_sm"), "Instala es_core_news_sm")
    def test_lematizacion(self):
        texto = "Los productos llegaron rápidamente"
        resultado = SpanishTextPreprocessor(metodo="lemma").transform([texto])
        self.assertTrue(resultado[0])
        self.assertEqual(resultado[0], ver_pasos(texto, metodo="lemma")["texto_procesado"])


if __name__ == "__main__":
    unittest.main()
