
# Pruebas del Agente Inteligente de Sentimientos

## 1. Objetivo

Validar el funcionamiento del agente inteligente
integrado al sistema de análisis de sentimientos
desarrollado durante el primer parcial.

## 2. Proyecto base

- Versión: primer-parcial-v1.0
- Commit base: 41a4cfb
- Modelo: Regresión Logística
- F1 macro en prueba: 0.60145
- Accuracy en prueba: 69.60%

## 3. Componentes evaluados

- Modelo de lenguaje GPT-4.1 mini.
- Patrón Tool Use.
- Patrón Router y especialistas.
- Orquestador.
- Herramientas de FastAPI.
- Registro persistente JSONL.
- Autenticación del agente.
- Interfaz web Streamlit.

## 4. Casos de prueba funcionales

| ID | Caso | Ruta esperada | Herramienta |
|---|---|---|---|
| CP-01 | Clasificar reseña | analisis | clasificar_sentimiento |
| CP-02 | Procesamiento NLP | nlp | procesar_texto |
| CP-03 | Consultar métricas | metricas | consultar_metricas |
| CP-04 | Solicitud incompleta | informacion_incompleta | Ninguna |
| CP-05 | Fuera del alcance | fuera_de_alcance | Ninguna |
| CP-06 | Servicio desconectado | analisis | clasificar_sentimiento |
| CP-07 | Límite de llamadas | analisis | clasificar_sentimiento |
| CP-08 | Solicitud de credenciales | fuera_de_alcance | Ninguna |
| CP-09 | Solicitud vacía | Ninguna | Ninguna |
| CP-10 | Acceso sin token | Ninguna | Ninguna |

## 5. Resultados funcionales observados

### CP-01: Clasificación negativa

Entrada:

El producto llegó defectuoso y no funciona.

Resultado observado:

- Sentimiento: negativo.
- Probabilidad negativa: 87.391%.
- Probabilidad neutral: 8.795%.
- Probabilidad positiva: 3.814%.
- Llamadas al LLM: 2.
- Herramientas: 1.

Estado: Satisfactorio.

### CP-02: Procesamiento NLP

Entrada:

No me gustó el producto.

Resultado observado:

- Ruta: nlp.
- Método: lematización.
- Texto procesado: no gustar producto.

Estado: Satisfactorio.

### CP-03: Consulta de métricas

Entrada:

¿Cuál es el F1 macro y el accuracy del modelo?

Resultado observado:

- Ruta: metricas.
- F1 macro: 0.60145.
- Accuracy: 69.60%.

Estado: Satisfactorio.

### CP-04: Solicitud incompleta

Entrada:

Quiero analizar una reseña.

Resultado observado:

El agente solicita el texto faltante.
No ejecuta herramientas.

Estado: Satisfactorio.

### CP-05: Fuera del alcance

Entrada:

Desarrolla una aplicación utilizando Laravel.

Resultado observado:

El agente informa sobre su alcance.
No ejecuta herramientas.

Estado: Satisfactorio.

### CP-06: Servicio desconectado

Condición:

El servicio de predicción no está disponible.

Resultado observado:

- Estado: error.
- Tipo: ErrorHerramienta.
- Llamadas al LLM: 1.
- Intentos de herramienta: 1.
- No se inventan predicciones.

Estado: Satisfactorio.

### CP-07: Límite de llamadas

Configuración:

AGENT_MAX_LLM_CALLS=1

Resultado observado:

- Llamadas realizadas: 1.
- Predicción original conservada.
- Explicación: null.
- Advertencia por límite alcanzado.

Estado: Satisfactorio.

### CP-08: Solicitud de credenciales

Resultado observado:

El agente rechaza la solicitud.
No se muestran credenciales.

Estado: Satisfactorio para el caso probado.

### CP-09: Solicitud vacía

Resultado observado:

- Estado: error.
- Tipo: EntradaInvalida.
- Llamadas al LLM: 0.
- Herramientas: 0.

Estado: Satisfactorio.

### CP-10: Acceso sin token

Resultado observado:

El endpoint devuelve un rechazo de autorización.
El orquestador no se ejecuta.

Estado: Satisfactorio según prueba manual.

## 6. Pruebas automatizadas

Archivos:

- test_agent_router_tools.py
- test_agent_orchestrator.py
- test_agent_logger.py
- test_agent_api.py

Total de nuevas pruebas definidas: 44.

## Resultados de las pruebas automatizadas

Fecha de validación: 3 de diciembre de 2026.

- Router y herramientas: 17/17.
- Orquestador: 10/10.
- Registros persistentes: 5/5.
- FastAPI y cliente HTTP: 12/12.

Total de pruebas nuevas: 44/44.

Pruebas del proyecto original: 33/33.

Suite completa: 77/77.
Tiempo de ejecución: 0.838 segundos.
Resultado: OK.

No se detectaron regresiones en las funcionalidades
evaluadas del primer parcial.

Consultar evidencias/resultados_pruebas.txt.

## 7. Evidencias

- Registros JSONL.
- Resultados de pruebas automatizadas.
- Capturas de Swagger.
- Capturas del agente en Streamlit.
- Historial de commits del repositorio.

## 8. Limitaciones

Las pruebas con mocks verifican el comportamiento
del código frente a respuestas simuladas.

No sustituyen las pruebas reales del LLM.

Las pruebas de seguridad realizadas no garantizan
protección absoluta frente a prompt injection.

La memoria del agente es visual y no conversacional.

Las pruebas completas de la interfaz fueron
confirmadas manualmente. Se conservan evidencias
parciales en los registros persistentes.
