# Etapa 4: entrenamiento y evaluación de modelos

## Objetivo

Comparar **Regresión Logística** y **Naive Bayes multinomial** sobre reseñas de productos en español. Los pipelines completos contienen, en orden:

`SpanishTextPreprocessor` → `TfidfVectorizer` → `Clasificador`.

Esto garantiza que entrenamiento y predicción apliquen el **mismo** preprocesamiento NLP. El backend de la etapa 5 debe cargar `artifacts/modelo_sentimientos.joblib`, no reconstruir los componentes manualmente.

## Requisitos previos

- Ejecutar la etapa 2 para generar `data/train.csv`, `data/validation.csv` y `data/test.csv`.
- Instalar dependencias y el modelo spaCy de la etapa 3.
- Estar en la **raíz** del proyecto y activar `.venv`.

## Comandos

```powershell
# Opcional: ensayar con menos reseñas para verificar todo el circuito
python -m src.models.train --quick
python -m src.models.predict --texto "No funciona, llegó roto" --quick

# Entrenamiento oficial (los CSV ya existen por la etapa 2)
python -m src.models.train

# Reproducibilidad: desde datos crudos hasta el modelo final en un comando
python -m src.models.train --from-raw

# Predicción con el modelo final
python -m src.models.predict --texto "La batería es excelente"

# Tests
python -m unittest discover -s tests -p "test_models.py" -v
```

## Metodología

1. Se conservan las particiones originales de `train`, `validation` y `test` creadas en la etapa 2, sin mezclar reseñas entre ellas.
2. Se usa una línea base `DummyClassifier` con la clase más frecuente, informada con F1 macro.
3. Se entrenan 8 configuraciones: 2 algoritmos × 2 métodos de NLP (stem/lemma) × 2 rangos de n-gramas (`(1,1)` y `(1,2)`).
4. Se evalúan en `validation` con F1 macro y accuracy. Se elige la de mayor F1 macro.
5. Se aplica `GridSearchCV` al algoritmo/configuración elegido, ajustando `C` o `alpha`, con `StratifiedKFold` de 3 particiones sobre **solo entrenamiento**.
6. La versión ajustada se compara con la configuración original en validación. Se usa la que tenga mayor F1 macro en validación.
7. Una vez elegida la configuración, se reentrena con `train + validation` y finalmente se evalúa **una sola vez** en el conjunto `test`.
8. Se serializa el pipeline completo a `artifacts/modelo_sentimientos.joblib` y se guardan resultados en `docs/model_metrics.json` y `docs/model_comparison.csv`.

Se usa `random_state=42` para muestreos, particiones CV y modelos estocásticos. `n_jobs=1` reduce problemas de multiproceso en Windows.

## Métricas

- **Accuracy:** proporción total de predicciones correctas.
- **Precision:** cuántas predicciones de cada clase resultan correctas.
- **Recall:** cuántas reseñas reales de una clase logra identificar el modelo.
- **F1-score:** media armónica de precision y recall.
- **F1 macro:** promedio de F1 entre clases con igual peso, aun si están desbalanceadas. Se utiliza para seleccionar modelos.
- **Matriz de confusión:** filas = clases reales; columnas = clases predichas, en orden: negativo, neutral, positivo.

## Qué hacer con los errores

La carpeta `data/` contiene un archivo local `errores_test.csv` con un máximo de 50 casos de clasificación incorrecta. **No subirlo a GitHub:** son reseñas originales del corpus. Leer varios ejemplos para el informe y justificar posibles causas: sarcasmo, negaciones complejas, reseñas mixtas, expresiones ambiguas o etiquetas ruidosas; atribuir cada causa solo si el ejemplo lo soporta.

## Cómo interpretar y defender el experimento

- ¿Qué variante mejora más el F1 macro en validación?
- ¿Qué clase presenta menor recall en la evaluación final?
- ¿Cuánto se mejora respecto a la línea base?
- ¿Qué cambia cuando usamos bigramas en lugar de unigramas?
- ¿Qué hiperparámetro ajustamos y con qué validación cruzada?
- ¿Qué limitaciones presenta eliminar números o representar reseñas neutrales?

## Seguridad y reproducibilidad

`joblib.load` utiliza el mecanismo de `pickle`: **solo abrir modelos que hayamos creado nosotros**. Guardar `requirements.txt` con las versiones utilizadas. El modelo en `artifacts/` está excluido de Git por el `.gitignore`; se regenera con `python -m src.models.train --from-raw`.

El código y la decisión de usar asistentes de IA deben declararse en el informe técnico según las reglas de la asignatura.
