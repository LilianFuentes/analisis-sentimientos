"""Descarga y prepara una muestra reproducible de reseñas en español.

Ejecutar desde la raíz del proyecto:
    python -m src.models.prepare_data
"""

from datetime import date
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi
import pandas as pd

DATASET_ID = "SetFit/amazon_reviews_multi_es"
SEED = 42
# Cantidad de reseñas POR CALIFICACIÓN ORIGINAL (0, 1, 2, 3, 4).
POR_ETIQUETA = {"train": 2000, "validation": 300, "test": 300}
SENTIMIENTOS = {0: "negativo", 1: "negativo", 2: "neutral", 3: "positivo", 4: "positivo"}
RAIZ = Path(__file__).resolve().parents[2]
DATA_DIR = RAIZ / "data"
META_PATH = RAIZ / "docs" / "dataset_metadata.json"


def crear_muestra(df: pd.DataFrame, n_por_etiqueta: int, usados: set[str]) -> pd.DataFrame:
    """Limpia registros, evita texto idéntico entre particiones y muestrea estratificadamente."""
    df = df[["id", "text", "label"]].rename(columns={
        "text": "texto", "label": "etiqueta_original"
    }).copy()
    df = df.dropna(subset=["texto", "etiqueta_original"])
    df["texto"] = df["texto"].astype(str).str.strip()
    df = df[df["texto"].str.len() > 0]
    df = df.drop_duplicates(subset=["texto"])
    df = df[~df["texto"].isin(usados)]

    presentes = set(df["etiqueta_original"].astype(int).unique())
    if presentes != set(SENTIMIENTOS):
        raise ValueError(f"Se esperaban etiquetas 0..4 y se encontraron: {sorted(presentes)}")

    conteos = df["etiqueta_original"].value_counts()
    insuficientes = conteos[conteos < n_por_etiqueta]
    if not insuficientes.empty:
        raise ValueError(f"Datos insuficientes por etiqueta: {insuficientes.to_dict()}")

    muestra = (
        df.groupby("etiqueta_original", group_keys=False)
        .sample(n=n_por_etiqueta, random_state=SEED)
        .sort_values(["etiqueta_original", "id"])
        .reset_index(drop=True)
    )
    muestra["sentimiento"] = muestra["etiqueta_original"].map(SENTIMIENTOS)
    usados.update(muestra["texto"].tolist())
    return muestra[["id", "texto", "etiqueta_original", "sentimiento"]]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    META_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Reusar el commit del dataset en ejecuciones posteriores para tener la misma fuente.
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        revision = meta["revision"]
    else:
        revision = HfApi().dataset_info(DATASET_ID).sha
        meta = {
            "origen": DATASET_ID,
            "url": f"https://huggingface.co/datasets/{DATASET_ID}",
            "revision": revision,
            "fecha_primera_descarga": date.today().isoformat(),
            "semilla": SEED,
            "muestra_por_etiqueta": POR_ETIQUETA,
            "uso": "Proyecto académico. No redistribuir los textos del corpus.",
        }

    print(f"Descargando dataset {DATASET_ID}, revisión {revision[:12]}...")
    conjunto = load_dataset(DATASET_ID, revision=revision)

    usados: set[str] = set()
    # Respetamos las particiones oficiales: NUNCA construimos test desde train.
    for particion, cantidad in POR_ETIQUETA.items():
        df = conjunto[particion].to_pandas()
        muestra = crear_muestra(df, cantidad, usados)
        destino = DATA_DIR / f"{particion}.csv"
        muestra.to_csv(destino, index=False, encoding="utf-8-sig")
        print(f"\n{particion}: {len(muestra)} registros -> {destino}")
        print(muestra["sentimiento"].value_counts().to_string())

    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPreparación completada. Revisión del dataset registrada en docs/dataset_metadata.json")


if __name__ == "__main__":
    main()
