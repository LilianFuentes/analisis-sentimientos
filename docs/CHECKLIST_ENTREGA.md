# Lista de control — entrega final y defensa

**Fecha límite:** lunes 2 de noviembre de 2026 a las 23:59 (último commit válido).  
**Presentación:** martes 3 de noviembre de 2026.

## Archivos y requisitos

- [ ] `src/nlp/` contiene normalización, tokenización, stop words, stem, lemma y explicación antes/después.
- [ ] `src/models/` compara ocho configuraciones, línea base y valida hiperparámetros con 3 folds.
- [ ] `artifacts/modelo_sentimientos.joblib` se regenera desde código (no es obligatorio subirlo si se regenera).
- [ ] `notebooks/01_eda.ipynb` y `notebooks/02_comparacion_modelos.ipynb` están ejecutados y guardados (sin reseñas sensibles incrustadas innecesariamente).
- [ ] `api/main.py`, `api/schemas.py` implementan `/predict`, `/metrics`, `/health` y validaciones.
- [ ] `frontend/app.py` permite predicción, pasos NLP y métricas del modelo.
- [ ] `docs/INFORME_TECNICO.md` revisado y personalizado; no quedan campos `[COMPLETAR]` ni verificaciones pendientes.
- [ ] `README.md` permite reconstrucción desde un clon limpio.
- [ ] `CONTRIBUCIONES.md` coincide con commits reales y no inventa autores/revisores.
- [ ] `slides/Presentacion_Final.pptx` abre correctamente y se probó con proyector/pantalla.
- [ ] Declaración de apoyo de IA en informe (según consigna).
- [ ] Autorización de modalidad individual y adaptación de PR/revisión confirmadas con docente.

## Pruebas reales (llenar solo después de ejecutar)

- [ ] `python -m scripts.verify_project` terminó con verificación completa.
- [ ] `python -m unittest discover -s tests -p "test_*.py" -v` sin fallos ni omisiones inesperadas.
- [ ] `python -m scripts.smoke_test --frontend` terminó correctamente con API y Streamlit activos.
- [ ] Probé en navegador tres pestañas de Streamlit y Swagger `/docs`.
- [ ] Repetí la instalación desde un **clon limpio** en otra carpeta sin alterar el proyecto original.
- [ ] Confirmé `docs/model_metrics.json` (F1 0,60145) y `docs/model_comparison.csv` en el proyecto local real.
- [ ] Revisé `git status` y `git diff --cached --name-only` antes del commit final.
- [ ] Comprobé que NO se subirán datasets crudos, `data/errores_test.csv`, modelos `.joblib`, `.venv` o secretos.

## Entrega Git y tag (crear al finalizar, no antes)

```powershell
git switch main
git pull origin main
git status
# Revisar que main contiene todos los PR aceptados y archivos finales
git log --oneline -10
# Crear tag sobre el commit final de main
git tag entrega-final
git push origin main
git push origin entrega-final
# Verificar
git show --no-patch --decorate entrega-final
git ls-remote --tags origin entrega-final
```

**Si la etiqueta ya existe:** no usar `-f` para moverla silenciosamente. Revisar primero qué referencia debe ser la entrega válida y coordinar con el docente.

## Día de la exposición

- [ ] Computadora cargada; conexión a Internet disponible si es necesaria; Git y Python operativos.
- [ ] Copia local accesible por si falla el servicio GitHub.
- [ ] Servidores FastAPI y Streamlit comprobados antes de la presentación.
- [ ] Diapositivas abiertas, demo con tres ejemplos preparados.
- [ ] Ensayar un cambio pequeño y commit con identidad Git real.
- [ ] Preparar una explicación honesta del bajo recall neutral y del papel de la IA.
