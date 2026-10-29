"""Ayudas puras para interpretar las respuestas reales de la API."""

from __future__ import annotations

from typing import Any

CLASES = ("negativo", "neutral", "positivo")
NOMBRES = {"negativo": "Negativo", "neutral": "Neutral", "positivo": "Positivo"}


def mostrar_sentimiento(sentimiento: str) -> str:
    return NOMBRES.get(sentimiento, str(sentimiento).capitalize())


def puntajes(probabilidades: dict[str, float]) -> list[dict[str, Any]]:
    """Tabla para graficar probabilidades en el orden de las etiquetas originales."""
    return [
        {"Sentimiento": mostrar_sentimiento(c), "Probabilidad": round(float(probabilidades.get(c, 0)) * 100, 2)}
        for c in CLASES
    ]


def comparaciones(filas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    resultado = []
    for fila in filas:
        nombre = {"regresion_logistica": "Regresión Logística", "naive_bayes": "Naive Bayes"}.get(
            str(fila.get("modelo")), str(fila.get("modelo", "Desconocido"))
        )
        nlp = str(fila.get("metodo_nlp", ""))
        ngramas = str(fila.get("ngramas", ""))
        resultado.append({
            "Configuración": f"{nombre} · {nlp} · {ngramas}",
            "Modelo": nombre,
            "NLP": nlp,
            "N-gramas": ngramas,
            "F1 macro": float(fila.get("f1_macro_validacion", 0)),
            "Accuracy": float(fila.get("accuracy_validacion", 0)),
        })
    return sorted(resultado, key=lambda x: x["F1 macro"], reverse=True)


def matriz_confusion(datos: dict[str, Any]) -> list[list[int]]:
    """Las etiquetas del entrenamiento están en este orden fijo."""
    matriz = datos.get("prueba", {}).get("confusion_matrix", [])
    if len(matriz) != 3 or any(not isinstance(fila, list) or len(fila) != 3 for fila in matriz):
        raise ValueError("La API no devolvió una matriz de confusión 3x3 válida")
    return [[int(v) for v in fila] for fila in matriz]


def recall_neutral(matriz: list[list[int]]) -> float:
    """Porcentaje de reseñas realmente neutrales predichas como neutrales."""
    total = sum(matriz[1])
    return matriz[1][1] / total if total else 0.0
