# Etapa 7 - Integración, pruebas y reproducibilidad

## Propósito

Demostrar que las cinco capas del proyecto funcionan juntas: **dataset → NLP → modelo ML → FastAPI → Streamlit**. Además, acreditar que otra persona puede clonar el repositorio y **reproducir el entrenamiento**, sin recibir los CSV ni un modelo serializado que no esté autorizado para distribuirse.

## Componentes y responsabilidades

| Capa | Evidencia | Comprobación |
|---|---|---|
| Dataset | `data/{train,validation,test}.csv` | 10.000/1.500/1.500; clases 40/20/40; sin textos idénticos entre particiones |
| NLP | `src/nlp/preprocessing.py` | normalización, tokenización, stop words, stemming/lematización, preservación de `no` |
| ML | `artifacts/modelo_sentimientos.joblib` | Pipeline NLP + TF-IDF + clasificador; métricas y 8 experimentos |
| Backend | `api/main.py` | health, predict, preprocess, metrics; rechaza entradas inválidas |
| Frontend | `frontend/app.py` | consulta API, muestra resultados, procesamiento y panel de métricas |

## Pruebas en este orden

Partir desde la **raíz** del repositorio, con el entorno virtual `.venv` activo.

### A. Precondiciones e integridad de artefactos

```powershell
python -m scripts.verify_project
```

Comprueba que existan el modelo español spaCy, los datos locales y los artefactos oficiales. Verifica los 13.000 ejemplos, balance por clase, textos duplicados entre particiones, ocho variantes y coherencia de la configuración del pipeline guardado con los archivos de métricas. **Falla** con código de salida 1 si encuentra un problema. No regenera ni cambia el contenido.

Si falta algún archivo local, ejecutar:

```powershell
python -m src.models.train --from-raw
```

La descarga consulta el commit de Hugging Face registrado en `docs/dataset_metadata.json` y el código fija la semilla `42`. Este comando entrena el modelo final; no utilizar `--quick` para entrega.

### B. Suite automatizada completa

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Incluye pruebas de NLP, modelos, API, frontend y ahora **integración con artefactos reales**. Revisar la cantidad de `skipped`: `tests/test_integration.py` se omite si falta el modelo o las métricas. **Un resultado `OK (skipped=5)` no demuestra integración real**: primero se debe entrenar y volver a ejecutar.

### C. API encendida (terminal 1)

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Verifica http://127.0.0.1:8000/health y http://127.0.0.1:8000/docs.

### D. Frontend encendido (terminal 2)

```powershell
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Verifica http://127.0.0.1:8501.

### E. Prueba HTTP de extremo a extremo (terminal 3)

```powershell
python -m scripts.smoke_test --frontend
```

Se comprueba: API disponible, modelo cargado, métricas, predicción, suma de probabilidades, mismo preprocesamiento en los endpoints, preservación de `no`, HTTP 422 para entradas incorrectas, documentación de API y respuesta HTTP del frontend.

**Límite:** la comprobación HTTP del frontend solo revisa que Streamlit responde. No equivale a probar los botones en el navegador.

### F. Verificación manual (imprescindible)

| Prueba | Acción | Resultado esperado |
|---|---|---|
| Clasificación | Escribir una reseña positiva, otra negativa y una ambigua | El sistema muestra clase y probabilidades; no asumir acierto universal |
| NLP | Abrir pestaña NLP y enviar `No me gustó la batería` | Se ven tokens, stop words, lemas y negación conservada |
| Métricas | Abrir pestaña Métricas | F1, accuracy, comparación de 8 variantes y matriz 3x3 |
| Validación | Enviar solo espacios o cadena vacía | Se bloquea o presenta error claro |
| Error de conexión | Detener FastAPI y recargar Streamlit | Se informa falla de conexión sin cerrarse la interfaz |
| Recuperación | Reiniciar FastAPI y volver a consultar | Vuelve a responder correctamente |

## Cómo simular un clon limpio SIN perder el proyecto actual

1. No borres el proyecto que tienes funcionando.
2. Usa **otra carpeta** o equipo para clonar el repositorio privado con tu cuenta autorizada.
3. En esa carpeta nueva ejecuta, con Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download es_core_news_sm
python -m src.models.train --from-raw
python -m scripts.verify_project
python -m unittest discover -s tests -p "test_*.py" -v
```

4. Abre FastAPI y Streamlit en dos terminales. Ejecuta `python -m scripts.smoke_test --frontend` desde una tercera.
5. Comprueba manualmente las tres secciones de Streamlit.

La descarga de modelos puede necesitar acceso a Internet; el archivo `docs/dataset_metadata.json` permite fijar la revisión original del corpus. No compares métricas entre entornos con librerías diferentes sin registrar las versiones.

## Problemas frecuentes

- **`No module named ...`**: activa `.venv`; `python -m pip install -r requirements.txt`.
- **`Falta es_core_news_sm`**: `python -m spacy download es_core_news_sm` y reinicia la terminal o API.
- **`Falta modelo_sentimientos.joblib`**: `python -m src.models.train` (o `--from-raw` si no hay CSV).
- **`Connection refused`**: inicia Uvicorn; comprueba el puerto 8000 y la URL mostrada en la barra lateral de Streamlit.
- **Puerto ocupado**: detén la sesión anterior o cambia el puerto del servidor y la URL del frontend.
- **Error al cargar joblib**: confirma que usas un artefacto propio y versiones compatibles con las del entrenamiento, guardadas en `requirements.txt` y `docs/model_metrics.json`. No intentes cargar modelos descargados de terceros.
- **Error `multiprocess.resource_tracker` al cerrar la descarga**: si los tres CSV ya se crearon, verifica integridad con `python -m scripts.verify_project` antes de repetir el proceso.
- **Pruebas de integración omitidas**: son pruebas del modelo *real*. Primero ejecuta el entrenamiento final, luego repite la suite.
- **Problemas con PowerShell al activar `.venv`**: se puede ejecutar `.\.venv\Scripts\python.exe` directamente sin activar.

## Resultados previamente obtenidos

Durante el desarrollo se observó un **F1 macro de prueba 0.60145** en Regresión Logística con lematización, unigramas + bigramas y `C=2.0`. La clase neutral tuvo recall `58/300 = 19.3%`. No prometer una precisión universal: el problema de reseñas ambiguas permanece.

La **fuente de verdad** son `docs/model_metrics.json` y `docs/model_comparison.csv` generados en tu entrenamiento local.

## Evidencia para el docente

- Captura de `python -m scripts.verify_project` (finalización correcta).
- Captura del resumen completo de `unittest` sin omisiones de integración real.
- Captura de la prueba HTTP y del frontend abierto en el navegador.
- README probado sobre un clon limpio, con el comando único `python -m src.models.train --from-raw`.
- Commits reales y PR registrados en GitHub; documentación de autoría en `CONTRIBUCIONES.md`.

La Etapa 8 completará informe final, capturas, diapositivas, ensayo de exposición y preparación para cambios en vivo.
