# Dataset del proyecto

## Identificación

- **Nombre:** SetFit/amazon_reviews_multi_es
- **URL:** https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es
- **Origen del corpus:** Multilingual Amazon Reviews Corpus (MARC), Keung et al., 2020.
- **Artículo:** https://www.amazon.science/publications/the-multilingual-amazon-reviews-corpus
- **Licencia/condiciones del corpus original:** uso limitado a investigación académica; no redistribuir textos ni utilizarlos comercialmente. Consultar: https://github.com/awslabs/open-data-docs/blob/main/docs/amazon-reviews-ml/license.txt
- **Fecha y revisión exacta de descarga:** registradas automáticamente en `docs/dataset_metadata.json`.

## Variables

El dataset de SetFit contiene `id`, `text`, `label` y `label_text`.
La versión utilizada codifica `label` como enteros 0, 1, 2, 3 y 4, que equivalen a 1, 2, 3, 4 y 5 estrellas.

Para el proyecto se crean los campos `id`, `texto`, `etiqueta_original` y `sentimiento`.

| Etiqueta | Estrellas | Sentimiento |
|---|---:|---|
| 0 | 1 | negativo |
| 1 | 2 | negativo |
| 2 | 3 | neutral |
| 3 | 4 | positivo |
| 4 | 5 | positivo |

**Limitación:** 3 estrellas se utiliza como aproximación de sentimiento neutral; una opinión de tres estrellas puede contener lenguaje positivo y negativo.

## Metodología de muestreo

Se preservan las divisiones oficiales `train`, `validation` y `test`. Se eliminan textos vacíos, textos repetidos dentro de una partición y coincidencias textuales entre las muestras elegidas para las tres particiones. Se aplica muestreo aleatorio con semilla 42, de 2000 reseñas por etiqueta en train y 300 por etiqueta en validation y test.

Resultan, si el corpus permite completar las cuotas: 10 000 reseñas de entrenamiento, 1500 de validación y 1500 de prueba, sin coincidencias exactas de texto entre los tres archivos.

El conjunto `test.csv` se reserva exclusivamente para la evaluación final, sin utilizarse para seleccionar parámetros o modelos.

La proporción esperada de sentimientos es 40 % negativo, 20 % neutral y 40 % positivo, consecuencia de agrupar por estrellas; el desbalance será considerado durante el modelado.

**Reproducibilidad:** `docs/dataset_metadata.json` conserva el hash del commit de Hugging Face. El script reutiliza esa revisión y fija `random_state=42`. Las dependencias se congelan en `requirements.txt`.

## Citas

Keung, P., Lu, Y., Szarvas, G. y Smith, N. A. (2020). *The Multilingual Amazon Reviews Corpus*. EMNLP. https://aclanthology.org/2020.emnlp-main.369/
