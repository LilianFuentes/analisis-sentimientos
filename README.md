# Analizador inteligente de sentimientos en reseñas

**Proyecto Integrador - Tópicos y Programación Avanzada**

Aplicación web que clasifica reseñas de productos en español como **negativas, neutrales o positivas**. Utiliza un pipeline reproducible de **normalización + tokenización + stop words + stemming/lematización + TF-IDF + Machine Learning**, una API REST con FastAPI y un frontend con Streamlit.

> Proyecto académico. Las predicciones pueden fallar, especialmente con reseñas neutrales.

## 1. Arquitectura

```text
Dataset (Hugging Face)
    -> src/models/prepare_data.py (CSV locales)
    -> src/nlp/preprocessing.py (NLP)
    -> src/models/train.py (8 experimentos + CV + prueba)
    -> artifacts/modelo_sentimientos.joblib
    -> api/main.py (FastAPI)
    -> frontend/app.py (Streamlit)
```

El modelo guardado es un **único Pipeline de scikit-learn**: `SpanishTextPreprocessor` -> `TfidfVectorizer` -> clasificador. El backend no entrena ni reconstruye los pasos de NLP.

## 2. Requisitos

- **Python 3.12** (versión usada en el desarrollo: 3.12.0).
- Git, conexión a Internet para descargar dependencias y dataset.
- Windows PowerShell y VS Code recomendados; los módulos Python funcionan también en otros sistemas compatibles.
- `requirements.txt`: dependencias fijadas desde el entorno usado para entrenar. **No actualizar librerías entre entrenar y cargar el modelo** sin regenerar el `.joblib`.

## 3. Instalación desde cero en Windows

Clonar el repositorio (necesitas acceso si es privado):

```powershell
git clone https://github.com/LilianFuentes/analisis-sentimientos.git
cd analisis-sentimientos
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

También puedes ejecutar el instalador:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
```

**Desde los datos crudos hasta el modelo final, con un comando:**

```powershell
python -m src.models.train --from-raw
```

Esto descarga el dataset en su revisión registrada (`docs/dataset_metadata.json`), crea los CSV y entrena las ocho configuraciones de NLP/ML. El entrenamiento oficial puede consumir recursos; para verificar el procedimiento con una muestra pequeña, usa primero:

```powershell
python -m src.models.prepare_data
python -m src.models.train --quick
```

El modo `--quick` **no sustituye** el modelo oficial: crea archivos `quick_...` y no es válido para el backend final.

Si ya tienes los CSV locales: `python -m src.models.train` evita volver a descargarlos.

## 4. Verificar antes de iniciar

```powershell
python -m scripts.verify_project
python -m unittest discover -s tests -p "test_*.py" -v
```

`verify_project` comprueba integridad de datos, clases, repartición, artefactos y consistencia de métricas. Las pruebas en `test_integration.py` **se omiten si falta el modelo real**: antes de dar por terminada la entrega, deben ejecutarse sin omisiones por esta causa.

## 5. Iniciar API y frontend

Abre **dos terminales** en la raíz del repositorio y activa `.venv` en ambas.

Terminal 1 (backend):

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (interfaz):

```powershell
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

- Aplicación: http://127.0.0.1:8501
- Swagger / API: http://127.0.0.1:8000/docs
- Estado del backend: http://127.0.0.1:8000/health
- Métricas del backend: http://127.0.0.1:8000/metrics

Con ambos servidores encendidos, en una **tercera terminal**:

```powershell
python -m scripts.smoke_test --frontend
```

La prueba HTTP verifica endpoints, predicciones, probabilidades, tratamiento NLP y validaciones. Para comprobar la experiencia visual, también es imprescindible probar **manualmente las tres pestañas** de Streamlit.

## 6. Modelo, evaluación y resultados

- Dataset: [SetFit/amazon_reviews_multi_es](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es), reseñas en español. Se utiliza para investigación académica respetando sus condiciones.
- Etiquetas originales 0–4: negativos (0,1), neutral (2), positivos (3,4).
- Muestra: 10.000 train, 1.500 validation, 1.500 test; semilla fija `42`.
- Modelos: Regresión Logística y Naive Bayes. Técnicas NLP: stemming y lematización; unigramas y unigramas + bigramas (ocho combinaciones).
- Ajuste: GridSearchCV con 3 folds, comparación sobre validación; prueba final reservada.
- Según la **ejecución registrada en el desarrollo**, se eligió Regresión Logística con lematización, unigramas + bigramas y `C=2.0`. Su F1 macro de prueba fue **0.60145**. En la matriz de confusión, solo **58 de 300** reseñas neutrales se clasificaron correctamente.
- Los resultados precisos y reproducibles en tu clon se consultan en `docs/model_metrics.json` y `docs/model_comparison.csv` (regenerados al entrenar).

## 7. Organización del repositorio

```text
data/                  CSV locales (no se suben)
notebooks/             EDA y experimentos
src/nlp/               Preprocesamiento
src/models/            Preparación, entrenamiento, predicción
artifacts/             Pipeline guardado (no se sube)
api/                   FastAPI
frontend/              Streamlit
scripts/               Instalación y verificaciones
 tests/                 Pruebas unitarias e integración
 docs/                  Informe y documentación técnica
 README.md
 CONTRIBUCIONES.md
 requirements.txt
```

## 8. Endpoints de la API

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado del servicio y modelo cargado |
| POST | `/predict` | Sentimiento, probabilidades y pasos NLP |
| POST | `/preprocess` | Preprocesamiento explicativo |
| GET | `/metrics` | Resultados y comparaciones |

Ejemplo de entrada: `{"texto":"No me gustó la batería"}`.

## 9. Entrega y autoría

- Crear commits significativos de manera regular, conservar PR y registrar trabajo propio en `CONTRIBUCIONES.md`.
- No registrar autores ficticios ni reutilizar commits ajenos. Consultar al docente si se acepta la modalidad individual, dado que el enunciado original requiere 3 a 4 integrantes.
- Declarar en el informe el uso de herramientas de asistencia de IA, según las reglas del proyecto.
- Antes de la entrega: ejecutar las pruebas, probar la interfaz, revisar archivos y crear la etiqueta **`entrega-final`** en el commit final autorizado.
- **No subir** datos protegidos, archivos `.joblib` o credenciales.

## 10. Documentación adicional

- `docs/DATASET.md` — dataset y licencia.
- `docs/NLP.md` — decisiones de NLP.
- `docs/MODELOS.md` — entrenamiento y métricas.
- `docs/API.md` — backend y respuestas.
- `docs/FRONTEND.md` — interfaz.
- `docs/INTEGRACION.md` — verificación completa y solución de problemas.


---

# Proyecto Final — Agente Inteligente de IA

## Descripción

Esta versión amplía el Sistema Inteligente de
Análisis de Sentimientos desarrollado durante
el primer parcial.

Se incorpora un agente inteligente basado en
GPT-4.1 mini que permite interpretar solicitudes
en lenguaje natural, seleccionar herramientas
y explicar los resultados del modelo original.

## Versión del proyecto base

- Tag: primer-parcial-v1.0
- Commit: 41a4cfb
- Modelo: Regresión Logística
- Método NLP: lematización
- TF-IDF: unigramas y bigramas
- Hiperparámetro C: 2
- F1 macro de prueba: 0.60145
- Accuracy de prueba: 69.60%

## Patrones de diseño agéntico

1. Tool Use.
2. Router y especialistas.

## Funcionalidades del agente

- Clasificación de sentimientos.
- Interpretación de reseñas.
- Recomendaciones comerciales.
- Respuestas sugeridas para clientes.
- Explicación del procesamiento NLP.
- Consulta de métricas del modelo.
- Control de solicitudes incompletas.
- Control de solicitudes fuera del alcance.
- Registro persistente de ejecuciones.

## Tecnologías adicionales

- OpenAI SDK.
- GPT-4.1 mini.
- Function Calling.
- Python-dotenv.
- JSON Lines.
- Unittest y Mock.

## Configuración del agente

Crear un archivo .env en la raíz del proyecto
utilizando .env.example como referencia.

Configurar las siguientes variables:

- OPENAI_API_KEY
- OPENAI_MODEL
- SENTIMENT_API_URL
- AGENT_MAX_TOOL_CALLS
- AGENT_MAX_LLM_CALLS
- AGENT_MAX_INPUT_CHARS
- AGENT_MAX_OUTPUT_TOKENS
- AGENT_TIMEOUT_SECONDS
- AGENT_API_TOKEN
- AGENT_UI_PASSWORD

Las credenciales son privadas y no deben
incorporarse al repositorio.

## Instalación

Utilizar Python 3.12 y ejecutar desde PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Verificar que el modelo entrenado y el modelo
lingüístico de spaCy estén disponibles siguiendo
las instrucciones del proyecto base.

## Ejecutar FastAPI

    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1

Documentación Swagger:

http://127.0.0.1:8000/docs

## Ejecutar Streamlit

En otra terminal con el entorno virtual activado:

    python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501

Aplicación web:

http://127.0.0.1:8501

La cuarta pestaña corresponde al Agente IA.

## Ejecutar el agente desde terminal

    python -m src.agent.demo_orchestrator

FastAPI debe encontrarse en ejecución.

## Endpoints

| Método | Endpoint | Descripción |
|---|---|---|
| GET | /health | Estado del servicio |
| POST | /predict | Clasificación de sentimientos |
| POST | /preprocess | Procesamiento NLP |
| GET | /metrics | Métricas del modelo |
| POST | /agent | Ejecución del agente inteligente |

El endpoint /agent requiere autenticación
mediante la cabecera X-Agent-Token.

## Ejemplo de solicitud

Analiza esta reseña y dime qué debería mejorar
mi empresa: El producto llegó defectuoso y no funciona.

## Pruebas automatizadas

Ejecutar las pruebas del agente:

    python -m unittest discover -s tests -p "test_agent_*.py" -v

Ejecutar todas las pruebas:

    python -m unittest discover -s tests -p "test_*.py" -v

Resultados verificados:

- 44 pruebas nuevas del agente: satisfactorias.
- 33 pruebas del proyecto base: satisfactorias.
- 77 pruebas totales: satisfactorias.

Las nuevas pruebas automatizadas utilizan mocks
y no requieren consumo de OpenAI.

## Registros de ejecución

El agente almacena sus registros técnicos en:

    logs/agent_executions.jsonl

Los registros contienen identificadores únicos,
rutas, herramientas, resultados técnicos, tiempos,
límites, errores y advertencias.

## Documentación

- docs/agent_architecture.md
- docs/agent_test_cases.md
- docs/evidencias/

## Limitaciones

- El agente utiliza un servicio LLM externo.
- Las solicitudes son independientes.
- El historial de Streamlit es visual.
- El modelo presenta menor rendimiento en
  la clasificación de sentimientos neutrales.
- Las recomendaciones requieren revisión humana.
- Los límites actuales se aplican por solicitud.
- No existe todavía un sistema completo de cuotas
  individuales ni presupuesto global.
- Se deben utilizar reseñas sin datos confidenciales.

## Autoría

Proyecto desarrollado individualmente con apoyo
de herramientas de inteligencia artificial para
planificación, programación, documentación,
explicación y resolución de errores.

La implementación, validación y defensa son
responsabilidad del estudiante.

