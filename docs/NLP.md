# Pipeline de procesamiento de lenguaje natural

## Objetivo

Transformar reseñas de productos escritas en español a una representación numérica
reproducible para modelos de clasificación de sentimiento. El transformador
`SpanishTextPreprocessor` se integrará con `TfidfVectorizer` y el clasificador
en un único pipeline de scikit-learn. El backend cargará ese pipeline y no
implementará un segundo preprocesamiento.

## Decisiones y justificación

1. **Normalización.** Unicode NFKC, minúsculas, eliminación de URLs, números,
   signos de puntuación y emojis. Se conservan vocales acentuadas y `ñ`.
   Se descartan números y emojis para reducir ruido; es una decisión que puede
   perder intensidad/sentimiento y se menciona como limitación.
2. **Tokenización.** Tokenizador de spaCy en español (ej.: `no me gustó` → tokens).
3. **Stop words.** Lista española de spaCy; se mantienen `no`, `nunca`, `ni`,
   `sin`, `jamás` y `tampoco` porque pueden invertir el sentimiento.
4. **Stemming.** SnowballStemmer para español de NLTK: reduce palabras a raíces.
5. **Lematización.** Modelo `es_core_news_sm` de spaCy: busca la forma base según
   el contexto morfológico. La etiqueta `lemma` requiere el paquete instalado.
6. **N-gramas.** Se estudian unigramas `(1,1)` y unigramas+bigrama `(1,2)`.
   El segundo puede preservar frases importantes como `no funciona`.
7. **TF-IDF.** `max_features=20000`, `min_df=2`, `max_df=0.95`,
   `ngram_range` variable. Los valores se ajustan únicamente usando los datos
   de entrenamiento/validación.

## Demostración antes/después

Desde la raíz del proyecto ejecuta:

```powershell
python -m src.nlp.demo
```

El programa imprime texto original, normalizado, tokens, stop words retiradas,
raíces o lemas y texto final. También muestra cuántas características aparecen
con unigrama y unigrama+bigrama. Anota resultados concretos del comando aquí
para incluirlos en el informe.

## Comparaciones que faltan

En **Etapa 4**, entrenaremos modelos para evaluar con F1-macro si stemming o
lematización funciona mejor y si los bigramas mejoran los resultados. NO se
elige una variante mirando el conjunto `test.csv`.

## Observaciones para la defensa

- ¿Por qué no eliminar `no`? Porque `bueno` y `no bueno` expresan opiniones opuestas.
- ¿Por qué TF-IDF? Convierte textos en vectores numéricos ponderando términos
  relevantes sin emplear un modelo profundo.
- ¿Por qué un único pipeline? Para evitar diferencias de normalización entre
  entrenamiento y predicción.
- ¿Qué se sacrifica? Emoticones, números, contexto semántico más allá de los
  bigramas y algunas expresiones ambiguas.
