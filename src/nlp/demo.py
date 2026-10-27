"""Mostrar el NLP antes/después y las diferencias TF-IDF de n-gramas.

Desde la raíz del proyecto: python -m src.nlp.demo
"""

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.nlp.preprocessing import SpanishTextPreprocessor, ver_pasos

RAIZ = Path(__file__).resolve().parents[2]
TRAIN = RAIZ / "data" / "train.csv"


def main():
    if not TRAIN.exists():
        raise FileNotFoundError("Falta data/train.csv. Ejecuta primero la etapa 2.")

    ejemplo = "¡NO me gustó! 😠 La batería dura 2 horas; mira https://ejemplo.com"
    for metodo in ("stem", "lemma"):
        print(f"\n{'=' * 12} {metodo.upper()} {'=' * 12}")
        pasos = ver_pasos(ejemplo, metodo)
        for clave, valor in pasos.items():
            print(f"{clave}: {valor}")

    df = pd.read_csv(TRAIN)
    # La muestra es solo para mostrar las dimensiones, NO para evaluar métricas.
    muestra = df.groupby("sentimiento", group_keys=False).sample(n=100, random_state=42)
    textos = muestra["texto"].astype(str)
    print(f"\nDemostración de TF-IDF con {len(textos)} textos de entrenamiento")

    for metodo in ("stem", "lemma"):
        for rango in ((1, 1), (1, 2)):
            pipeline = Pipeline([
                ("nlp", SpanishTextPreprocessor(metodo=metodo)),
                ("tfidf", TfidfVectorizer(
                    lowercase=False, ngram_range=rango, min_df=2,
                    max_df=0.95, max_features=20000,
                    token_pattern=r"(?u)\b\w+\b",
                )),
            ])
            matriz = pipeline.fit_transform(textos)
            print(f"{metodo}, ngram_range={rango}: {matriz.shape[0]} documentos, "
                  f"{matriz.shape[1]} características")

    print("\nLa comparación de métricas F1 de estas variantes se hará en la Etapa 4.")


if __name__ == "__main__":
    main()
