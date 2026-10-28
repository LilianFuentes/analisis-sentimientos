"""Consulta un modelo entrenado desde la consola.

Ejemplo:
    python -m src.models.predict --texto "El producto es muy bueno"
    python -m src.models.predict --texto "No funciona" --quick
"""

import argparse
import json
from pathlib import Path
import joblib

from src.nlp.preprocessing import ver_pasos

RAIZ = Path(__file__).resolve().parents[2]


def predecir(texto: str, *, rapido: bool = False) -> dict:
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("Escribe un texto no vacío")
    if len(texto) > 5000:
        raise ValueError("Máximo 5000 caracteres")
    ruta = RAIZ / "artifacts" / ("quick_modelo_sentimientos.joblib" if rapido else "modelo_sentimientos.joblib")
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta.name}. Ejecuta el entrenamiento primero.")
    # Cargar SOLO archivos generados localmente por nuestro propio entrenamiento.
    modelo = joblib.load(ruta)
    pred = str(modelo.predict([texto])[0])
    probabilidades = modelo.predict_proba([texto])[0]
    clases = modelo.named_steps["modelo"].classes_
    metodo = modelo.named_steps["nlp"].metodo
    return {
        "texto": texto,
        "sentimiento": pred,
        "probabilidades": {str(clase): round(float(p), 5) for clase, p in zip(clases, probabilidades)},
        "preprocesamiento": ver_pasos(texto, metodo),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texto", required=True, help="Reseña a clasificar")
    parser.add_argument("--quick", action="store_true", help="Usa el modelo de prueba rápida")
    args = parser.parse_args()
    print(json.dumps(predecir(args.texto, rapido=args.quick), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
