"""Prueba HTTP real de la API y, opcionalmente, disponibilidad del frontend.

Primero iniciar Uvicorn en otra terminal. Después:
  python -m scripts.smoke_test
  python -m scripts.smoke_test --frontend
"""

from __future__ import annotations

import argparse
import sys
from urllib.parse import urlparse

import requests

CLASES = {"negativo", "neutral", "positivo"}
TEXTO = "No me gustó el producto, la batería dura muy poco."


def base_segura(url: str) -> str:
    url = url.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"URL inválida: {url!r}")
    return url


def ejecutar(base_url: str, frontend_url: str | None = None) -> None:
    api = base_segura(base_url)
    with requests.Session() as s:
        s.headers.update({"Accept": "application/json"})

        respuesta = s.get(f"{api}/health", timeout=15)
        respuesta.raise_for_status()
        salud = respuesta.json()
        assert salud["estado"] == "ok" and salud["modelo_cargado"] is True, "Modelo no cargado"
        assert set(salud["clases"]) == CLASES, "Clases incompletas"
        print("[OK] GET /health: modelo cargado")

        respuesta = s.get(f"{api}/metrics", timeout=15)
        respuesta.raise_for_status()
        metricas = respuesta.json()
        assert len(metricas["comparacion"]) == 8, "La comparación no contiene 8 variantes"
        assert len(metricas["prueba"]["confusion_matrix"]) == 3, "Falta matriz de confusión"
        print("[OK] GET /metrics: métricas y comparaciones disponibles")

        respuesta = s.post(f"{api}/predict", json={"texto": TEXTO}, timeout=90)
        respuesta.raise_for_status()
        pred = respuesta.json()
        assert pred["sentimiento"] in CLASES
        assert set(pred["probabilidades"]) == CLASES
        assert abs(sum(pred["probabilidades"].values()) - 1.0) < 0.001
        assert pred["preprocesamiento"]["metodo"] == salud["metodo_nlp"]
        print(f"[OK] POST /predict: clase={pred['sentimiento']}, probabilidades válidas")

        respuesta = s.post(f"{api}/preprocess", json={"texto": TEXTO}, timeout=45)
        respuesta.raise_for_status()
        pasos = respuesta.json()
        assert pasos == pred["preprocesamiento"], "El detalle de NLP difiere entre endpoints"
        assert "no" in pasos["tokens_sin_stop_words"], "Se eliminó una negación importante"
        print("[OK] POST /preprocess: mismos pasos NLP y negación conservada")

        for texto in ("", "   ", "x" * 5001):
            respuesta = s.post(f"{api}/predict", json={"texto": texto}, timeout=15)
            assert respuesta.status_code == 422, f"Entrada inválida obtuvo HTTP {respuesta.status_code}"
        print("[OK] POST /predict: rechaza texto vacío y longitud excesiva (HTTP 422)")

        respuesta = s.get(f"{api}/openapi.json", timeout=15)
        respuesta.raise_for_status()
        assert "/predict" in respuesta.json()["paths"]
        print("[OK] GET /openapi.json: API documentada")

    if frontend_url:
        url = base_segura(frontend_url)
        respuesta = requests.get(url, timeout=15)
        respuesta.raise_for_status()
        assert "streamlit" in respuesta.text.lower(), "No parece una página de Streamlit"
        print("[OK] Frontend HTTP: Streamlit responde (esto NO valida los botones visuales)")
    print("\nPRUEBA DE INTEGRACIÓN HTTP SUPERADA.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--frontend", action="store_true", help="Comprueba que Streamlit esté levantado")
    parser.add_argument("--frontend-url", default="http://127.0.0.1:8501")
    args = parser.parse_args()
    try:
        ejecutar(args.api_url, args.frontend_url if args.frontend else None)
    except (requests.RequestException, AssertionError, KeyError, ValueError) as exc:
        print(f"\n[ERROR] Falló la prueba: {exc}", file=sys.stderr)
        print("Comprueba que Uvicorn (y Streamlit si usaste --frontend) estén funcionando.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
