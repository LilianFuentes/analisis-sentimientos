# Guion de exposición individual — 10 minutos aproximados

> Ensayar con la aplicación abierta y el backend corriendo. El texto siguiente es apoyo; no recitar resultados que no puedas demostrar. Tu docente puede ajustar el tiempo. Como el enunciado original prevé presentación grupal, confirma el tiempo permitido para la modalidad individual.

| Tiempo | Diapositiva | Qué explicar |
|---|---|---|
| 0:00–0:40 | 1. Portada | Proyecto: clasificar reseñas reales en tres sentimientos; problema y objetivo. |
| 0:40–1:25 | 2. Problema | Entrada = reseña; salida = sentimiento y probabilidades. No es clasificación manual por palabras. |
| 1:25–2:15 | 3. Dataset | Fuente MARC en español; 13.000 ejemplos; 10.000/1.500/1.500; 40/20/40; etiquetas a partir de estrellas. |
| 2:15–3:05 | 4. Arquitectura | Recorrido real: Streamlit → FastAPI → Pipeline serializado → respuesta JSON. |
| 3:05–4:15 | 5. NLP | Normalizar, tokenizar, stop words, stemming/lemmatización, bigramas y TF-IDF. Conservar «no». Mostrar ejemplo del demo. |
| 4:15–5:20 | 6. Experimentos | 2 modelos × 2 técnicas NLP × 2 n-gramas = 8 experimentos; F1 macro valida selección. Línea base 0,19048 en validación. |
| 5:20–6:25 | 7. Modelo final | Regresión Logística + lemma + (1,2); C=2 mediante 3 folds; F1 prueba 0,60145 y accuracy 69,6 %. |
| 6:25–8:15 | 8. Demostración | Clasificar una reseña; abrir NLP paso a paso; mostrar métricas y matriz; enseñar Swagger /docs si hay tiempo. |
| 8:15–9:15 | 9. Limitaciones | 58/300 neutrales detectadas (19,3 %); confusión con clases extremas; mencionar pérdida de números/emojis. |
| 9:15–10:00 | 10. Reproducibilidad | Mostrar comandos, pruebas y git log; explicar cómo regenerar el pipeline. Cerrar con una mejora futura. |

## Preguntas probables y respuestas breves

**1. ¿Qué es NLP?** Técnicas para preparar y representar lenguaje natural de forma que un algoritmo pueda procesarlo.

**2. ¿Por qué conservar «no»?** La negación cambia el significado: «funciona» y «no funciona» expresan valoraciones distintas.

**3. ¿Stemming y lematización son iguales?** No. Stemming recorta a raíces que pueden no ser palabras; la lematización aproxima la forma base apoyándose en análisis lingüístico.

**4. ¿Qué es TF-IDF?** Vectoriza documentos: da peso a términos importantes en un texto y menos peso a términos muy frecuentes en el conjunto.

**5. ¿Por qué usar bigramas?** Capturan pares consecutivos, útiles para expresiones como «no funciona».

**6. ¿Por qué Regresión Logística y no Naive Bayes?** Porque en las ocho comparaciones obtuvo el mayor F1 macro de validación (0,59604 inicialmente, frente a resultados inferiores de Naive Bayes). No porque sea universalmente mejor.

**7. ¿Qué significa F1 macro?** Promedio de los F1 individuales de las tres clases con igual peso. Importa porque neutral representa solo 20 % de los datos.

**8. ¿Cómo ajustaste hiperparámetros?** GridSearchCV sobre el conjunto de entrenamiento, con StratifiedKFold de 3 folds; mejor C=2. La validación permitió seleccionar y la prueba final se reservó hasta el cierre.

**9. ¿Qué indica la matriz?** Filas son clases reales, columnas predicciones. En neutral acertó 58 de 300: el principal punto débil.

**10. ¿Por qué hay dos servidores?** Streamlit presenta la interfaz; FastAPI maneja validación, predicción y métricas; se comunican por HTTP/JSON.

**11. ¿Cómo evitas diferencias entre entrenamiento y producción?** Serializo un único Pipeline que contiene NLP, TF-IDF y el clasificador; FastAPI carga ese objeto en vez de reimplementar la transformación.

**12. ¿Cómo se reconstruye el proyecto?** Clonar, crear entorno virtual, instalar `requirements.txt` y modelo spaCy, ejecutar `python -m src.models.train --from-raw`, iniciar FastAPI y Streamlit.

**13. ¿Por qué usaste una IA?** Como asistencia para estudiar, planificar, revisar código y redactar documentación, declarada según la consigna; ejecuté, verifiqué y soy responsable de los cambios incluidos. Ajustar respuesta a lo efectivamente realizado.

**14. ¿Por qué trabajaste solo si el documento dice 3–4?** Responder según la autorización real del docente; no afirmar que fue autorizada si está pendiente.

## Simulacro de modificación en vivo

1. **Backend — cambiar validación del mínimo de caracteres.** Archivo: `api/schemas.py`. Identificar `TextoEntrada` y su `field_validator`. Modificar de forma controlada, ejecutar `python -m unittest discover -s tests -p "test_api.py" -v`, probar Swagger y hacer commit. No afirmar que se cambió si no se ejecutó.
2. **NLP — incorporar una stop word.** Archivo: `src/nlp/preprocessing.py`, conjunto `STOP_WORDS_ES`. Cambiar de manera explicable, mostrar `python -m src.nlp.demo`. **Importante:** si cambia el preprocesamiento de producción, reentrenar y guardar un nuevo Pipeline antes de compararlo en la API; un modelo viejo conserva las condiciones del entrenamiento.
3. **Modelo — cambiar `modelo__C` en la grilla.** Archivo: `src/models/train.py`, rejilla de `GridSearchCV`; repetir entrenamiento (modo quick solo para demostración técnica, NO para reemplazar las métricas oficiales); comparar F1 de validación.
4. **Frontend — añadir una nueva métrica.** Archivo: `frontend/app.py`, función `mostrar_metricas`; leer un dato existente del JSON y representarlo, ejecutar Streamlit y comprobar visualmente.

### Comandos de defensa

```powershell
# Raíz del proyecto, entorno .venv activo
python -m scripts.verify_project
python -m unittest discover -s tests -p "test_*.py" -v
python -m src.nlp.demo
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
# Otra terminal
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
# Si ambos servidores están activos, tercera terminal
python -m scripts.smoke_test --frontend
# Evidencia personal
git log --oneline --decorate -12
```

**Protocolo al modificar en vivo:** explicar primero el comportamiento esperado → cambiar un archivo → mostrar prueba o ejecución → revisar `git diff` → `git add` → `git commit -m "..."` → subir el cambio si docente lo pide. No forzar push ni reescribir historial.
