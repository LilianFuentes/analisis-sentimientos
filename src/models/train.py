"""Entrena, compara y guarda modelos de sentimientos sin fuga de datos.

Ejecutar en la raíz del proyecto:
    python -m src.models.train
    python -m src.models.train --quick       # prueba rápida sobre una muestra
    python -m src.models.train --from-raw    # reproduce datos + entrenamiento

Los modelos contienen NLP + TF-IDF + clasificador en un único Pipeline.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.nlp.preprocessing import SpanishTextPreprocessor

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
ARTIFACTS = RAIZ / "artifacts"
DOCS = RAIZ / "docs"
SEED = 42
CLASES = ["negativo", "neutral", "positivo"]


def cargar_particion(nombre: str) -> pd.DataFrame:
    ruta = DATA / f"{nombre}.csv"
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No existe {ruta}. Primero ejecuta: python -m src.models.prepare_data"
        )
    df = pd.read_csv(ruta, encoding="utf-8-sig")
    columnas = {"texto", "sentimiento"}
    if not columnas.issubset(df.columns):
        raise ValueError(f"{ruta.name} necesita las columnas {sorted(columnas)}")
    if df[["texto", "sentimiento"]].isna().any().any() or df.empty:
        raise ValueError(f"{ruta.name} contiene datos faltantes o está vacío")
    if not set(df.sentimiento).issubset(CLASES):
        raise ValueError(f"{ruta.name} contiene sentimientos desconocidos")
    return df


def muestrear_estratificado(df: pd.DataFrame, total: int) -> pd.DataFrame:
    """Muestra proporcional para ensayos rápidos, sin alterar archivos originales."""
    if total >= len(df):
        return df.copy()
    partes = []
    for clase in CLASES:
        grupo = df[df.sentimiento == clase]
        n = round(total * len(grupo) / len(df))
        partes.append(grupo.sample(n=min(max(n, 1), len(grupo)), random_state=SEED))
    return pd.concat(partes, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)


def crear_pipeline(metodo: str, ngramas: tuple[int, int], modelo: str) -> Pipeline:
    if modelo == "regresion_logistica":
        clasificador = LogisticRegression(max_iter=1000, random_state=SEED)
    elif modelo == "naive_bayes":
        clasificador = MultinomialNB(alpha=1.0)
    else:
        raise ValueError("Modelo no soportado")
    return Pipeline([
        ("nlp", SpanishTextPreprocessor(metodo=metodo)),
        ("tfidf", TfidfVectorizer(
            lowercase=False,
            ngram_range=ngramas,
            min_df=2,
            max_df=0.95,
            max_features=20000,
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        )),
        ("modelo", clasificador),
    ])


def leer_columnas(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    return df["texto"].astype(str).tolist(), df["sentimiento"].astype(str).tolist()


def evaluar_modelo(pipeline: Pipeline, x: list[str], y: list[str]) -> dict:
    predicciones = pipeline.predict(x)
    return {
        "accuracy": round(float(accuracy_score(y, predicciones)), 5),
        "f1_macro": round(float(f1_score(y, predicciones, labels=CLASES, average="macro", zero_division=0)), 5),
    }


def entrenar(*, rapido: bool = False, desde_cero: bool = False) -> dict:
    if desde_cero:
        from src.models.prepare_data import main as preparar_datos
        preparar_datos()

    train = cargar_particion("train")
    valid = cargar_particion("validation")
    test = cargar_particion("test")
    if rapido:
        train = muestrear_estratificado(train, 600)
        valid = muestrear_estratificado(valid, 150)
        test = muestrear_estratificado(test, 150)
        print("MODO RÁPIDO: resultados de prueba, no aptos para el informe final.\n")

    x_train, y_train = leer_columnas(train)
    x_val, y_val = leer_columnas(valid)
    x_test, y_test = leer_columnas(test)

    # Baseline que predice siempre la clase mayoritaria, sin mirar las reseñas.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit([[0]] * len(y_train), y_train)
    base_pred = dummy.predict([[0]] * len(y_val))
    base_score = round(float(f1_score(y_val, base_pred, labels=CLASES, average="macro", zero_division=0)), 5)
    print(f"Línea base (F1 macro en validación): {base_score:.5f}\n")

    comparaciones = []
    ganador = None
    mejor_f1 = -1.0
    nombres_modelos = ("regresion_logistica", "naive_bayes")

    # Experimento factorial NLP (stem/lemma) × ngramas (1,1)/(1,2) × 2 modelos.
    # Se usa validation SOLO para escoger la configuración; test sigue intocable.
    for metodo in ("stem", "lemma"):
        for ngramas in ((1, 1), (1, 2)):
            for nombre in nombres_modelos:
                pipeline = crear_pipeline(metodo, ngramas, nombre)
                pipeline.fit(x_train, y_train)
                valores = evaluar_modelo(pipeline, x_val, y_val)
                fila = {
                    "modelo": nombre,
                    "metodo_nlp": metodo,
                    "ngramas": str(ngramas),
                    "accuracy_validacion": valores["accuracy"],
                    "f1_macro_validacion": valores["f1_macro"],
                    "caracteristicas_tfidf": int(len(pipeline.named_steps["tfidf"].get_feature_names_out())),
                }
                comparaciones.append(fila)
                print(f"{nombre:19} {metodo:5} {str(ngramas):6} "
                      f"F1 macro={valores['f1_macro']:.5f}  accuracy={valores['accuracy']:.5f}")
                # En caso de empate, conservar la primera configuración para ser reproducible.
                if valores["f1_macro"] > mejor_f1:
                    mejor_f1 = valores["f1_macro"]
                    ganador = (nombre, metodo, ngramas, pipeline)

    assert ganador is not None
    nombre, metodo, ngramas, mejor_pipeline = ganador
    print(f"\nMejor configuración inicial: {nombre}, {metodo}, {ngramas} F1={mejor_f1:.5f}")

    # GridSearchCV SOLO en train, con 3 folds estratificados; test NO participa.
    rejilla = ({"modelo__C": [0.5, 1.0, 2.0]}
               if nombre == "regresion_logistica"
               else {"modelo__alpha": [0.5, 1.0, 2.0]})
    grid = GridSearchCV(
        estimator=crear_pipeline(metodo, ngramas, nombre),
        param_grid=rejilla,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        n_jobs=1,  # Compatible con Windows y modelos spaCy; evita procesos anidados.
        refit=True,
        error_score="raise",
    )
    print("Ajustando hiperparámetros con validación cruzada (3 folds)...")
    grid.fit(x_train, y_train)
    tuned = grid.best_estimator_
    score_tuned = evaluar_modelo(tuned, x_val, y_val)
    print(f"CV mejor F1={grid.best_score_:.5f}; params={grid.best_params_}; "
          f"validación F1={score_tuned['f1_macro']:.5f}")

    usar_ajustado = score_tuned["f1_macro"] >= mejor_f1
    final = tuned if usar_ajustado else mejor_pipeline

    # Entrenamiento final usa train + validation después de seleccionar los parámetros.
    # test se evalúa UNA sola vez para obtener el resultado final.
    x_final = x_train + x_val
    y_final = y_train + y_val
    final.fit(x_final, y_final)
    pred_test = final.predict(x_test)
    reporte = classification_report(
        y_test, pred_test, labels=CLASES, output_dict=True, zero_division=0
    )
    matriz = confusion_matrix(y_test, pred_test, labels=CLASES).tolist()
    test_f1 = float(f1_score(y_test, pred_test, labels=CLASES, average="macro", zero_division=0))
    print(f"\nPRUEBA FINAL — F1 macro: {test_f1:.5f}")
    print("Matriz de confusión [negativo, neutral, positivo]:")
    for fila in matriz:
        print(fila)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    prefijo = "quick_" if rapido else ""
    modelo_ruta = ARTIFACTS / f"{prefijo}modelo_sentimientos.joblib"
    metrics_ruta = DOCS / f"{prefijo}model_metrics.json"
    tabla_ruta = DOCS / f"{prefijo}model_comparison.csv"
    errores_ruta = DATA / f"{prefijo}errores_test.csv"  # Se ignora en Git: datos del corpus.

    joblib.dump(final, modelo_ruta)
    pd.DataFrame(comparaciones).sort_values("f1_macro_validacion", ascending=False).to_csv(
        tabla_ruta, index=False, encoding="utf-8-sig"
    )
    tabla_errores = test.loc[[pred != real for pred, real in zip(pred_test, y_test)], ["texto", "sentimiento"]].copy()
    tabla_errores["prediccion"] = [pred for pred, real in zip(pred_test, y_test) if pred != real]
    tabla_errores.head(50).to_csv(errores_ruta, index=False, encoding="utf-8-sig")

    resultado = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "modo_rapido": rapido,
        "semilla": SEED,
        "clases_ordenadas": CLASES,
        "tamano": {"train": len(train), "validation": len(valid), "test": len(test)},
        "baseline_f1_macro_validacion": base_score,
        "seleccion": {
            "modelo": nombre,
            "metodo_nlp": metodo,
            "ngramas": list(ngramas),
            "f1_macro_validacion_inicial": mejor_f1,
            "hiperparametros_cv": grid.best_params_,
            "f1_macro_cv": round(float(grid.best_score_), 5),
            "f1_macro_validacion_ajustado": score_tuned["f1_macro"],
            "usa_modelo_ajustado": usar_ajustado,
            "parametros_finales": final.named_steps["modelo"].get_params(),
        },
        "prueba": {
            "accuracy": round(float(accuracy_score(y_test, pred_test)), 5),
            "f1_macro": round(test_f1, 5),
            "classification_report": reporte,
            "confusion_matrix": matriz,
            "total_errores": int(sum(pred != real for pred, real in zip(pred_test, y_test))),
        },
        "modelo_path": str(modelo_ruta.relative_to(RAIZ)).replace('\\', '/'),
        "comparacion_path": str(tabla_ruta.relative_to(RAIZ)).replace('\\', '/'),
        "version_sklearn": sklearn.__version__,
    }
    metrics_ruta.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModelo guardado en: {modelo_ruta}")
    print(f"Métricas: {metrics_ruta}")
    print(f"Comparación: {tabla_ruta}")
    print(f"Errores (datos locales, NO subir a GitHub): {errores_ruta}")
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Prueba rápida con submuestra")
    parser.add_argument("--from-raw", action="store_true", help="Descarga datos antes de entrenar")
    args = parser.parse_args()
    entrenar(rapido=args.quick, desde_cero=args.from_raw)


if __name__ == "__main__":
    main()
