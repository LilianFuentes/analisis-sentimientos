# Informe técnico — Sistema Inteligente de Análisis de Sentimientos

**Materia:** Tópicos y Programación Avanzada  
**Modalidad:** desarrollo individual (confirmar autorización del docente)  
**Estudiante:** [COMPLETAR NOMBRE]  
**Repositorio:** https://github.com/LilianFuentes/analisis-sentimientos (privado)  
**Fecha de entrega:** 2 de noviembre de 2026, hasta las 23:59  
**Fecha de presentación:** 3 de noviembre de 2026

> Estado de la evidencia: las métricas numéricas siguientes proceden de la salida del entrenamiento oficial compartida durante el desarrollo. Antes de entregar, confirmar que corresponden a `docs/model_metrics.json` y `docs/model_comparison.csv` en la rama final. No afirmar que las pruebas de integración están completas hasta revisar sus resultados reales.

## 1. Planteamiento del problema

Los usuarios publican reseñas de productos en lenguaje natural. Clasificarlas manualmente como positivas, neutrales o negativas puede consumir tiempo. El proyecto desarrolla una aplicación educativa capaz de recibir una reseña en español, aplicar un pipeline NLP reproducible y asignar una categoría de sentimiento mediante un clasificador supervisado. El resultado se ofrece por API REST y una interfaz web.

**Objetivo general.** Construir y evaluar un sistema web para clasificación de sentimiento en reseñas de productos en español con técnicas de procesamiento de lenguaje natural y modelos de machine learning.

**Objetivos específicos.** Preparar y explorar un corpus; implementar y comparar técnicas NLP; entrenar y evaluar modelos; serializar el pipeline; publicar predicciones, métricas y el preprocesamiento por API; integrar una interfaz web y probar la reproducibilidad.

## 2. Datos y preparación

- **Fuente:** `SetFit/amazon_reviews_multi_es`, adaptación española del Multilingual Amazon Reviews Corpus (MARC).
- **URL:** https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es
- **Condiciones de uso:** consultar `docs/DATASET.md`; material del corpus original sujeto a condiciones para investigación académica. No publicar los textos crudos ni muestras del corpus en el repositorio.
- **Versión de datos y fecha de descarga:** ver el archivo `docs/dataset_metadata.json` generado en la computadora del estudiante; [VERIFICAR REVISION/FECHA ANTES DE ENTREGAR].
- **Preparación:** limpieza de campos vacíos, deduplicación de textos según el script de la Etapa 2 y muestreo estratificado con `random_state=42`. Se respetan las particiones oficiales de entrenamiento, validación y prueba.

| Conjunto | Negativas | Neutrales | Positivas | Total |
|---|---:|---:|---:|---:|
| Entrenamiento | 4.000 | 2.000 | 4.000 | 10.000 |
| Validación | 600 | 300 | 600 | 1.500 |
| Prueba | 600 | 300 | 600 | 1.500 |
| **Total** | **5.200** | **2.600** | **5.200** | **13.000** |

**Definición de etiquetas:** 1–2 estrellas = negativo; 3 estrellas = neutral; 4–5 estrellas = positivo. En el dataset preparado las etiquetas numéricas originales van de 0 a 4, por lo que se hace la correspondencia 0,1 → negativo; 2 → neutral; 3,4 → positivo. Esta traducción por estrellas es una aproximación, no una anotación semántica perfecta.

La distribución por sentimientos es 40 % negativa, 20 % neutral y 40 % positiva; se observan menos ejemplos neutrales. En el notebook `notebooks/01_eda.ipynb` se analizan clases, longitudes, palabras frecuentes y valores faltantes. [AGREGAR, SI SE DESEA, UNA FIGURA EXPORTADA DEL NOTEBOOK].

## 3. Pipeline de NLP

El pipeline aplica los siguientes pasos:

1. **Normalización:** Unicode NFKC, minúsculas; eliminación de URLs, números, puntuación y emojis; conservación de tildes y `ñ`.
2. **Tokenización:** separación de palabras con spaCy en español.
3. **Stop words:** eliminación de palabras frecuentes, conservando negaciones como `no`, `nunca`, `ni`, `sin`, `jamás` y `tampoco`, que pueden invertir la polaridad.
4. **Stemming y lematización:** SnowballStemmer de NLTK frente a lemas de spaCy (`es_core_news_sm`); ambas variantes se experimentan.
5. **N-gramas:** comparación entre unigramas `(1,1)` y unigramas + bigramas `(1,2)`.
6. **TF-IDF:** transformación del texto procesado en vectores numéricos, con `max_features=20000`, `min_df=2`, `max_df=0.95` y `sublinear_tf=True`.

**Ejemplo documentado en la Etapa 3:** «¡NO me gustó! 😠 La batería dura 2 horas; mira https://ejemplo.com» se normaliza como «no me gustó la batería dura horas mira» y, con lematización, queda «no gustar batería duro hora mirar». La reducción de «dura» a «duro» y la eliminación del número son límites del procesamiento que podrían modificar la información útil.

La salida del NLP, TF-IDF y el clasificador se guardan en un `sklearn.pipeline.Pipeline` único para que inferencia y entrenamiento utilicen exactamente la misma transformación; el backend no reconstruye manualmente los pasos.

## 4. Experimentos y metodología de evaluación

Se compararon ocho configuraciones de dos algoritmos (Regresión Logística, Naive Bayes multinomial), dos estrategias NLP (stemming, lematización) y dos rangos de n-gramas. La métrica principal de selección fue **F1 macro** sobre validación, porque da el mismo peso a cada categoría. Se comparó además una línea base `DummyClassifier` que predice siempre la clase mayoritaria.

| Modelo | NLP | N-gramas | F1 macro (validación) | Accuracy (validación) |
|---|---|---|---:|---:|
| Regresión Logística | stem | (1,1) | 0,58647 | 0,68467 |
| Naive Bayes | stem | (1,1) | 0,49578 | 0,65533 |
| Regresión Logística | stem | (1,2) | 0,59144 | 0,69533 |
| Naive Bayes | stem | (1,2) | 0,50364 | 0,67400 |
| Regresión Logística | lemma | (1,1) | 0,57379 | 0,67533 |
| Naive Bayes | lemma | (1,1) | 0,49410 | 0,65333 |
| **Regresión Logística** | **lemma** | **(1,2)** | **0,59604** | **0,70133** |
| Naive Bayes | lemma | (1,2) | 0,49968 | 0,67133 |

**Línea base:** F1 macro 0,19048 en validación. La configuración inicial ganadora fue Regresión Logística + lematización + (1,2). Se ajustó `C` mediante `GridSearchCV` y validación cruzada estratificada de tres folds, **solamente sobre entrenamiento**. El mejor `C` fue 2,0: F1 macro medio CV 0,57015 y F1 macro en validación, tras ajustar, 0,59753. Una vez tomada la decisión, se reentrenó con `train + validation` y se evaluó una sola vez sobre `test`.

La línea base y los F1 de las ocho configuraciones proceden de **validación**; el resultado final siguiente procede de **prueba**. No son resultados sobre el mismo subconjunto.

## 5. Resultados de prueba y errores

**Modelo final:** Regresión Logística, lematización, TF-IDF con unigramas y bigramas, `C=2.0`.  
**F1 macro en prueba:** **0,60145**.  
**Accuracy en prueba:** **0,69600** (1.044 aciertos entre 1.500; derivado de la matriz de confusión).

**Matriz de confusión — filas reales, columnas predichas; orden: negativo, neutral, positivo**

| Real \ Predicho | Negativo | Neutral | Positivo |
|---|---:|---:|---:|
| Negativo | 482 | 55 | 63 |
| Neutral | 133 | 58 | 109 |
| Positivo | 65 | 31 | 504 |

El modelo recupera 482/600 reseñas negativas (80,3 %) y 504/600 positivas (84,0 %), pero solamente 58/300 neutrales (19,3 %). La clase neutral es la principal limitación observada. Posibles causas por investigar con `data/errores_test.csv`: opiniones mixtas, ambigüedad, sarcasmo y que una calificación de 3 estrellas no implica siempre lenguaje verdaderamente neutral. No atribuir causas a ejemplos concretos sin inspeccionarlos.

## 6. Arquitectura y aplicación

```text
Dataset MARC (Hugging Face)
   ↓ prepare_data.py
CSV train / validation / test
   ↓ SpanishTextPreprocessor + TfidfVectorizer
Regresión Logística (Pipeline serializado joblib)
   ↓ carga al iniciar la API
FastAPI  /health  /predict  /preprocess  /metrics
   ↑ HTTP JSON
Streamlit: clasificar reseñas | ver NLP | consultar métricas
```

**Backend:** FastAPI (`api/main.py`, `api/schemas.py`), carga el pipeline entrenado una sola vez, valida texto no vacío y máximo 5.000 caracteres, devuelve sentimiento, probabilidades, pasos NLP, estado y métricas; incluye documentación Swagger en `/docs`. **Frontend:** Streamlit (`frontend/app.py`) con tres pestañas, consulta al backend mediante cliente HTTP (`frontend/api_client.py`); no vuelve a entrenar ni a recalcular TF-IDF.

## 7. Reproducibilidad y pruebas

Todos los comandos se ejecutan desde la raíz del repositorio (Python 3.12, entorno virtual activo):

```powershell
python -m pip install -r requirements.txt
python -m spacy download es_core_news_sm
python -m src.models.train --from-raw
python -m scripts.verify_project
python -m unittest discover -s tests -p "test_*.py" -v
# Terminal 1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
# Terminal 2
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
# Terminal 3 (con ambos servidores activos)
python -m scripts.smoke_test --frontend
```

**Pendiente de verificar antes de cerrar el informe:** [ ] resultado real de `verify_project`; [ ] suite de pruebas sin fallas y sin omisiones inesperadas; [ ] smoke test real; [ ] tres pestañas probadas en navegador; [ ] clon limpio; [ ] versión exacta de dependencias y metadatos de descarga. El entorno de preparación de este material no tiene acceso confirmado a tu repositorio privado ni a los resultados locales de esas pruebas.

## 8. Limitaciones y posibles mejoras

- Clase neutral con recall bajo (19,3 %) y distribución menos numerosa (20 %).
- Asignar el sentimiento a partir de estrellas simplifica la etiquetación y puede introducir ruido.
- Eliminar números y emojis puede perder señales de sentimiento o contexto del producto.
- TF-IDF con n-gramas capta patrones lexicales, no interpreta sarcasmo ni contexto semántico largo.
- Este producto es académico; no se afirma que las probabilidades sean calibradas ni que sea apto para decisiones sensibles.

**Mejoras futuras:** revisar errores reales; probar conservar números/emojis de forma controlada; experimentar con otras ponderaciones de clases y umbrales; ampliar/curar datos de la clase neutral; evaluar con nuevos textos externos.

## 9. Trabajo individual, repositorio y uso de IA

El desarrollo fue realizado de forma individual con apoyo de un asistente de IA para planificación, explicación, propuestas de código, documentación y depuración. La responsabilidad de ejecutar, revisar, adaptar, comprender, registrar y defender los cambios es del estudiante. No deben atribuirse commits o aprobaciones a terceros ni inventarse revisiones. La consigna original plantea grupos de 3–4 estudiantes: **confirmar y documentar la autorización docente para la modalidad individual** y cómo se adaptan las revisiones por pares.

La evidencia real de autoría son los commits y pull requests del repositorio, junto a `CONTRIBUCIONES.md`; deben coincidir con el trabajo efectivamente realizado. No adjuntar datos restringidos, modelos binarios innecesarios ni credenciales.

## 10. Referencias

1. Consigna de la asignatura: *Proyecto Integrador – Primer Parcial, Tópicos y Programación Avanzada* (PDF proporcionado por el docente).
2. Keung, P., Lu, Y., Szarvas, G. y Smith, N. A. (2020). *The Multilingual Amazon Reviews Corpus*. EMNLP. https://aclanthology.org/2020.emnlp-main.369/
3. Dataset de trabajo. https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es
4. Scikit-learn. https://scikit-learn.org/stable/
5. spaCy. https://spacy.io/
6. FastAPI. https://fastapi.tiangolo.com/
7. Streamlit. https://docs.streamlit.io/
