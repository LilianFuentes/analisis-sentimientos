
# Arquitectura del Agente Inteligente

## 1. Descripción general

El proyecto amplía el Sistema Inteligente de
Análisis de Sentimientos del primer parcial
mediante un agente basado en un modelo de lenguaje.

Se conserva el modelo original de Regresión
Logística y su pipeline de NLP y TF-IDF.

## 2. Tecnologías

- Python 3.12
- NLTK
- spaCy
- Scikit-learn
- Joblib
- FastAPI
- Pydantic
- Streamlit
- OpenAI SDK
- GPT-4.1 mini
- Requests
- Python-dotenv
- JSON Lines
- Unittest
- Git y GitHub

## 3. Patrones de diseño agéntico

### Tool Use

El modelo de lenguaje selecciona herramientas
que permiten consultar los servicios reales
del sistema de análisis de sentimientos.

Herramientas:

- clasificar_sentimiento
- procesar_texto
- consultar_metricas

### Router y especialistas

El LLM identifica la intención de la solicitud
y selecciona una ruta autorizada.

Rutas:

- analisis
- nlp
- metricas
- informacion_incompleta
- fuera_de_alcance

Cada ruta se dirige a un flujo especializado.

## 4. Diagrama de arquitectura

```mermaid
flowchart TD
    U[Usuario] --> F[Streamlit]
    F --> C[Cliente HTTP]
    C --> API[POST /agent]
    API --> O[Orquestador]
    O --> R[Router inteligente]
    R --> L[GPT-4.1 mini]
    R --> S[Especialistas]
    S --> T[Tool Use]
    T --> P[POST /predict]
    T --> N[POST /preprocess]
    T --> M[GET /metrics]
    P --> ML[Regresion Logistica]
    N --> NLP[Pipeline NLP]
    M --> D[Metricas almacenadas]
    ML --> O
    NLP --> O
    D --> O
    O --> E[Explicacion mediante GPT]
    O --> LOG[Registro JSONL]
    O --> F
```

## 5. Flujo de ejecución

1. El usuario envía una solicitud.
2. FastAPI valida la autenticación.
3. El orquestador valida la entrada.
4. GPT identifica la intención.
5. Se selecciona un especialista.
6. Se ejecuta la herramienta autorizada.
7. Se validan los resultados.
8. GPT genera una explicación cuando corresponde.
9. Se registra la ejecución.
10. Streamlit presenta los resultados.

## 6. Seguridad

- Credenciales almacenadas en variables de entorno.
- Token interno para POST /agent.
- Contraseña de acceso a la interfaz del agente.
- Herramientas autorizadas mediante un catálogo.
- Validación de argumentos.
- Restricción de la URL del backend.
- Bloqueo de redirecciones en el cliente del agente.
- Presentación de explicaciones como texto plano.
- Registros sin reseñas completas ni claves privadas.

## 7. Límites

- Máximo de entrada: 5000 caracteres.
- Máximo configurado de llamadas al LLM: 4.
- Máximo configurado de herramientas: 3.
- Flujo actual: hasta 2 llamadas al LLM.
- Flujo actual: hasta 1 herramienta.
- Máximo de salida del LLM: 800 tokens por llamada.
- Máximo de 2 ejecuciones simultáneas por proceso.
- Historial visual de las últimas 10 solicitudes.

## 8. Trazabilidad

Cada ejecución registra:

- Identificador UUID.
- Fecha UTC.
- Ruta seleccionada.
- Especialista.
- Herramienta.
- Resultados técnicos.
- Estado.
- Duración.
- Llamadas realizadas.
- Errores y advertencias.

## 9. Limitaciones

El agente no reemplaza el modelo de clasificación.

Las recomendaciones generadas por el LLM pueden
requerir revisión humana.

Las probabilidades de clasificación no constituyen
una garantía de acierto.

El sistema presenta menor rendimiento en reseñas
neutrales.

El registro JSONL está diseñado inicialmente para
un proceso de servidor.

No existe todavía un sistema completo de cuotas
por usuario ni de presupuesto global.
