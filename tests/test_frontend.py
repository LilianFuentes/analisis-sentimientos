"""Pruebas de los módulos puros del frontend; no requieren abrir un navegador."""

import unittest
from unittest.mock import Mock, patch

import requests

from frontend.api_client import ErrorAPI, estado, metricas, predecir, preprocesar
from frontend.formatters import comparaciones, matriz_confusion, puntajes, recall_neutral


class TestClienteFrontend(unittest.TestCase):
    @patch("frontend.api_client.requests.post")
    def test_prediccion_envia_texto_correctamente(self, post):
        post.return_value = Mock(ok=True)
        post.return_value.json.return_value = {
            "sentimiento": "positivo", "probabilidades": {"positivo": 0.9}
        }
        resultado = predecir("  Excelente producto  ")
        self.assertEqual(resultado["sentimiento"], "positivo")
        post.assert_called_once_with(
            "http://127.0.0.1:8000/predict",
            json={"texto": "Excelente producto"}, timeout=15,
        )

    @patch("frontend.api_client.requests.post")
    def test_preprocess_reutiliza_api(self, post):
        post.return_value = Mock(ok=True)
        post.return_value.json.return_value = {"texto_procesado": "no gustar"}
        self.assertEqual(preprocesar("No me gustó")["texto_procesado"], "no gustar")
        self.assertTrue(post.call_args.args[0].endswith("/preprocess"))

    @patch("frontend.api_client.requests.get")
    def test_estado_y_metricas(self, get):
        get.return_value = Mock(ok=True)
        get.return_value.json.return_value = {"estado": "ok"}
        self.assertEqual(estado()["estado"], "ok")
        metricas()
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8000/metrics")

    def test_texto_vacio_y_demasiado_largo(self):
        for invalido in ("", "   ", "x" * 5001):
            with self.subTest(texto_len=len(invalido)):
                with self.assertRaises(ErrorAPI):
                    predecir(invalido)

    @patch("frontend.api_client.requests.get", side_effect=requests.exceptions.ConnectionError())
    def test_servidor_no_disponible(self, get):
        with self.assertRaisesRegex(ErrorAPI, "No se pudo conectar"):
            estado()

    @patch("frontend.api_client.requests.get", side_effect=requests.exceptions.Timeout())
    def test_timeout(self, get):
        with self.assertRaisesRegex(ErrorAPI, "tardó demasiado"):
            metricas()

    @patch("frontend.api_client.requests.post")
    def test_validacion_422(self, post):
        respuesta = Mock(ok=False, status_code=422)
        respuesta.json.return_value = {"detail": [{"msg": "Texto demasiado largo"}]}
        post.return_value = respuesta
        with self.assertRaisesRegex(ErrorAPI, "422.*demasiado largo"):
            predecir("Ejemplo")

    @patch("frontend.api_client.requests.get")
    def test_respuesta_no_json(self, get):
        get.return_value = Mock(ok=True)
        get.return_value.json.side_effect = ValueError("JSON inválido")
        with self.assertRaisesRegex(ErrorAPI, "JSON válido"):
            metricas()

    def test_probabilidades(self):
        filas = puntajes({"negativo": .1, "neutral": .2, "positivo": .7})
        self.assertEqual([f["Probabilidad"] for f in filas], [10.0, 20.0, 70.0])

    def test_orden_comparaciones(self):
        filas = comparaciones([
            {"modelo": "naive_bayes", "metodo_nlp": "stem", "ngramas": "(1, 1)", "f1_macro_validacion": .5},
            {"modelo": "regresion_logistica", "metodo_nlp": "lemma", "ngramas": "(1, 2)", "f1_macro_validacion": .6},
        ])
        self.assertEqual(filas[0]["F1 macro"], .6)

    def test_matriz_y_recall_neutral(self):
        matriz = matriz_confusion({"prueba": {"confusion_matrix": [
            [482, 55, 63], [133, 58, 109], [65, 31, 504]
        ]}})
        self.assertAlmostEqual(recall_neutral(matriz), 58/300)

    def test_matriz_invalida(self):
        with self.assertRaisesRegex(ValueError, "3x3"):
            matriz_confusion({"prueba": {"confusion_matrix": [[1, 2]]}})


if __name__ == "__main__":
    unittest.main()
