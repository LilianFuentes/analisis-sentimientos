# Etapa 5 — API REST con FastAPI

## Propósito

Exponer **el mismo pipeline entrenado en la Etapa 4** (`NLP + TF-IDF + clasificador`), sin reimplementar el preprocesamiento. El modelo real de producción se carga una sola vez al iniciar la API desde `artifacts/modelo_sentimientos.joblib`.

## Requisitos previos

Desde la raíz del proyecto, con el entorno virtual de Python 3.12 activado:

```powershell
python -m pip install fastapi uvicorn httpx
python -m pip freeze > requirements.txt
```

Asegúrate de que existan:

- `artifacts/modelo_sentimientos.joblib`: generado mediante `python -m src.models.train` (no el `quick_...`).
- `docs/model_metrics.json`.
- `docs/model_comparison.csv`.
- El modelo `es_core_news_sm` de spaCy, que ya se instaló en la Etapa 3.

Si faltan artefactos, el servidor fallará al iniciar con una explicación y el comando para regenerarlos. No copies un archivo `.joblib` de Internet: utiliza solo el generado localmente.

## Ejecución local

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

- Documentación interactiva: http://127.0.0.1:8000/docs
- Estado: http://127.0.0.1:8000/health
- Métricas: http://127.0.0.1:8000/metrics

El servidor se detiene con `Ctrl + C`.

## Endpoints

| Método | Ruta | Propósito |
|---|---|---|
| GET | `/` | Mensaje inicial |
| GET | `/health` | Estado, nombre de clase del modelo y técnica de NLP |
| POST | `/predict` | Sentimiento, probabilidades y explicación del preprocesamiento |
| POST | `/preprocess` | Muestra los pasos del NLP con el método del modelo cargado |
| GET | `/metrics` | Métricas reales de prueba y tabla de comparación de los 8 experimentos |

### Ejemplo: POST /predict

```json
{"texto": "El celular es excelente y funciona muy bien"}
```

Respuesta de ejemplo de **formato** (el valor y las probabilidades reales dependen del modelo):

```json
{
  "texto": "El celular es excelente y funciona muy bien",
  "sentimiento": "positivo",
  "probabilidades": {"negativo": 0.04, "neutral": 0.08, "positivo": 0.88},
  "preprocesamiento": {
    "texto_original": "El celular es excelente y funciona muy bien",
    "texto_normalizado": "el celular es excelente y funciona muy bien",
    "metodo": "lemma",
    "tokens": ["el", "celular", "es", "excelente", "y", "funciona", "muy", "bien"],
    "stop_words_eliminadas": ["el", "es", "y", "muy"],
    "tokens_sin_stop_words": ["celular", "excelente", "funciona", "bien"],
    "tokens_finales": ["celular", "excelente", "funcionar", "bien"],
    "texto_procesado": "celular excelente funcionar bien"
  }
}
```

*El bloque anterior es ilustrativo, no una predicción ejecutada. Las listas reales dependen de spaCy y las stop words definidas en `src/nlp/preprocessing.py`.*

### Validaciones

`POST /predict` y `POST /preprocess` requieren un JSON que contenga `texto` como cadena no vacía y con un máximo de 5.000 caracteres. Cadenas vacías, solamente espacios, datos incorrectos o textos excesivamente largos producen un error `HTTP 422`, descrito automáticamente por FastAPI y Pydantic.

## Pruebas

```powershell
python -m unittest discover -s tests -p "test_api.py" -v
```

Las pruebas crean un pequeño modelo temporal de tipo `stem` y una tabla de métricas ficticia. **No necesitan entrenar el corpus completo ni descargar los datos originales**. Verifican status HTTP, predicción, probabilidades, preprocesamiento, documentación, métricas y rechazos de entradas inválidas.

## Reproducibilidad y precauciones

- La API llama a `predict` / `predict_proba` del pipeline serializado, que ya incluye `SpanishTextPreprocessor` y `TfidfVectorizer`.
- El procesamiento de diagnóstico reutiliza la función `ver_pasos` del mismo módulo NLP.
- No se debe entrenar de nuevo al hacer cada predicción.
- Fija versiones ejecutando `python -m pip freeze > requirements.txt` y vuelve a generar el modelo si las bibliotecas cambian de versión de manera incompatible.
- La API está preparada para desarrollo local (sin autenticación). No exponer públicamente sin configurar seguridad, privacidad y límites de tráfico.

## Cómo se conecta el frontend

En la Etapa 6, Streamlit enviará `POST http://127.0.0.1:8000/predict` con el JSON `{"texto": "..."}` y usará `GET /metrics` para el panel de resultados.

## Posibles cambios en vivo durante la defensa

- Cambiar el máximo de caracteres: `api/schemas.py` (y actualizar pruebas).
- Validar un mínimo de palabras: `TextoEntrada.validar_contenido`.
- Añadir un endpoint: `api/main.py`.
- Mostrar más información de métricas: `metrics` en `api/main.py`.
