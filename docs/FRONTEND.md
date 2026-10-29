# Etapa 6 — Frontend Streamlit

## Objetivo

Interfaz web para consumir la API de la Etapa 5. El frontend **no** vuelve a cargar
el modelo ni reimplementa la normalización NLP; realiza solicitudes HTTP a FastAPI.

## Requisitos

- Python 3.12 y entorno `.venv` de las etapas anteriores.
- Modelo generado por `python -m src.models.train`.
- Librerías `streamlit` y `requests` instaladas en ese entorno.

## Ejecución desde la raíz del repositorio

**Terminal 1 (API):**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 (frontend):**

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py --server.port 8501
```

Abrir http://localhost:8501 .

La URL de la API por defecto es `http://127.0.0.1:8000`. Si cambia,
modificar el campo «URL del backend» en la barra lateral o establecer la
variable de entorno `SENTIMENT_API_URL`.

## Componentes

- `frontend/app.py`: interfaz, pestañas, gráficos y formularios.
- `frontend/api_client.py`: conexión HTTP, manejo de errores y validaciones.
- `frontend/formatters.py`: transformación de métricas para la visualización.
- `tests/test_frontend.py`: pruebas del cliente y formateadores.

## Pestañas

1. **Clasificar reseña:** texto, sentimiento y probabilidades de clase.
2. **Procesamiento NLP:** normalización, tokens, stop words, lema/raíz y texto final.
3. **Métricas del modelo:** F1 macro, accuracy, comparación de ocho variantes,
   matriz de confusión y análisis de la clase neutral.

## Contrato con FastAPI

- `GET /health` devuelve `estado`, `modelo_cargado`, `modelo`, `metodo_nlp` y `clases`.
- `POST /predict` recibe `{ "texto": "..." }` y devuelve `sentimiento`,
  `probabilidades` y `preprocesamiento`.
- `POST /preprocess` recibe `{ "texto": "..." }` y devuelve los pasos NLP.
- `GET /metrics` devuelve `seleccion`, `prueba`, `comparacion` y línea base.

## Pruebas

```powershell
python -m unittest discover -s tests -p "test_frontend.py" -v
python -m unittest discover -s tests -p "test_*.py" -v
```

Las pruebas del cliente simulan respuestas HTTP y no necesitan levantar Uvicorn.
**Además**, comprobar manualmente con la API real todas las pantallas.

## Limitaciones y decisiones

- La predicción depende de un servidor FastAPI accesible desde la máquina que
  ejecuta Streamlit; si está caído, el frontend muestra un mensaje y no intenta
  inferir por su cuenta.
- El resultado de `predict_proba` es una estimación del modelo, no una certeza.
- La matriz de confusión utiliza el orden original de etiquetas:
  `[negativo, neutral, positivo]`.
- El modelo clasifica peor la clase neutral en la evaluación de la Etapa 4.
- No se guarda historial de reseñas ni información personal en un servidor.
- La API y el frontend deben ejecutarse en **dos terminales**.
