# Etapa 8 — Informe, presentación y preparación de defensa

Este paquete contiene **material editable** preparado para el proyecto `analisis-sentimientos`.

## Archivos

- `docs/INFORME_TECNICO.md`: informe en Markdown, ideal para el repositorio.
- `docs/Informe_Tecnico.docx`: versión editable en Word para presentar o ajustar.
- `slides/Presentacion_Final.pptx`: 10 diapositivas editables para la exposición.
- `docs/GUION_DEFENSA.md`: guion orientativo de 10 minutos, preguntas frecuentes y ejercicios de modificación en vivo.
- `docs/CHECKLIST_ENTREGA.md`: requisitos, pruebas y creación del tag `entrega-final`.
- `docs/PLANTILLA_CONTRIBUCIONES.md`: plantilla para actualizar el archivo real `CONTRIBUCIONES.md` sin sobrescribir su historial.
- `docs/PULL_REQUEST_ETAPA8.md`: descripción sugerida del PR.

## Antes de copiar los archivos

1. Confirma que la Etapa 7 fue probada **en tu computadora**. No se recibieron aún sus resultados reales.
2. Actualiza `main` con los PR previos integrados y crea la rama `feature/documentacion-final`.
3. Copia el contenido de este paquete a la raíz del repositorio respetando las carpetas `docs/` y `slides/`.
4. Personaliza nombre del estudiante, versión real del dataset, resultado real de las pruebas y autorización individual (si aplica). Busca `[COMPLETAR]`, `[VERIFICAR]` y `[AGREGAR]`.
5. Revisa `CONTRIBUCIONES.md` existente y actualízalo con commits/PR reales; no reemplazarlo con la plantilla sin verificar.
6. Comprueba que ninguna diapositiva muestre resultados distintos de `docs/model_metrics.json` de tu equipo.

## Git: rama y Pull Request

```powershell
git switch main
git pull origin main
git switch -c feature/documentacion-final
# Después de copiar y personalizar los archivos
# Revisa primero: git status y git diff
# Si los archivos son correctos:
git add docs/INFORME_TECNICO.md docs/Informe_Tecnico.docx
# Archivos de material y checklists
git add docs/GUION_DEFENSA.md docs/CHECKLIST_ENTREGA.md docs/PLANTILLA_CONTRIBUCIONES.md docs/PULL_REQUEST_ETAPA8.md
git add slides/Presentacion_Final.pptx
# Opcional, si ya actualizaste CONTRIBUCIONES.md:
git add CONTRIBUCIONES.md
git diff --cached --name-only
git commit -m "docs: finalizar informe y presentacion del proyecto"
git push -u origin feature/documentacion-final
```

Crear Pull Request en GitHub con base `main` y compare `feature/documentacion-final`. Usa `docs/PULL_REQUEST_ETAPA8.md` como descripción **solo después de marcar las verificaciones que realmente hayas realizado**. Integrar mediante un merge normal, sin squash, siguiendo la revisión autorizada para el trabajo individual.

## Entrega final: lunes 2 de noviembre de 2026, 23:59

- Confirma que el PR final está integrado y la rama `main` incluye todo.
- Ejecuta y documenta las pruebas de integración y el clon limpio.
- Crea la etiqueta `entrega-final` **sobre el último commit de `main` verificado**; no antes.
- Ejecuta: `git tag entrega-final` y `git push origin entrega-final`.
- El 3 de noviembre presenta desde el commit etiquetado y practica una modificación breve seguida de un commit propio.

**No adjuntes el corpus de reseñas ni los modelos serializados si no es necesario; respeta las restricciones del corpus original y la política de tu `.gitignore`.**
