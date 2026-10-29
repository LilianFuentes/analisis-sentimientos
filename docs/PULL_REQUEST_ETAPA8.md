# Pull Request de la Etapa 8

**Título sugerido:** `docs: finalizar informe, presentación y preparación de defensa`

## Descripción

En este Pull Request se incorporan los entregables finales del Proyecto Integrador **Sistema Inteligente de Análisis de Sentimientos**. Se consolidan las decisiones de NLP, los experimentos de machine learning, el diseño de API y frontend, los resultados observados y las limitaciones documentadas.

## Cambios realizados

- Informe técnico completo con descripción del problema, dataset, pipeline NLP, comparación de ocho configuraciones, validación y resultados de prueba.
- Presentación editable para exposición individual y demostración del sistema.
- Guion de defensa con preguntas técnicas frecuentes y ejemplos de modificación en vivo.
- Lista de control de entregables, pruebas y creación del tag final.
- Plantilla para revisar y completar `CONTRIBUCIONES.md` con el historial real.

## Resultados a destacar

- Modelo seleccionado: Regresión Logística + lematización + unigramas y bigramas.
- `C=2.0` con validación cruzada de tres folds.
- F1 macro final en prueba: **0.60145**; accuracy de prueba: **69.6 %**.
- Recall de clase neutral: **58/300 = 19.3 %**, documentado como principal limitación.

## Validación de la entrega

- [ ] Informe y diapositivas revisados (nombre del estudiante, evidencia y datos confirmados).
- [ ] Verificación de proyecto real completada.
- [ ] Suite de pruebas ejecutada sin fallos.
- [ ] Demo API y Streamlit comprobada.
- [ ] Contrato de trabajo individual aclarado con el docente.

**Importante:** no cerrar el PR afirmando pruebas exitosas si todavía no se han ejecutado en el entorno local. La etiqueta `entrega-final` se crea después de incorporar y verificar todos los cambios.
