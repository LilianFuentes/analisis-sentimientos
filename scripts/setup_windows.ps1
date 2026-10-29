# Instalación inicial desde Windows PowerShell, en un repositorio recién clonado.
# Uso: powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
# Opcional: powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -Reentrenar
param([switch]$Reentrenar)

$ErrorActionPreference = "Stop"
$Raiz = Split-Path -Parent $PSScriptRoot
Push-Location $Raiz
try {
    if (-not (Test-Path 'requirements.txt')) {
        throw 'Falta requirements.txt. Verifica que el repositorio tenga el archivo.'
    }
    if (-not (Test-Path '.venv\Scripts\python.exe')) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'No se pudo crear el entorno virtual.' }
    }
    $Python = Join-Path $Raiz '.venv\Scripts\python.exe'
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Error al instalar requirements.txt.' }

    & $Python -m spacy download es_core_news_sm
    if ($LASTEXITCODE -ne 0) { throw 'Error al instalar el modelo de spaCy en español.' }

    if ($Reentrenar) {
        & $Python -m src.models.train --from-raw
        if ($LASTEXITCODE -ne 0) { throw 'Error al descargar datos o entrenar.' }
    }

    Write-Host "`n[OK] Dependencias instaladas."
    if ($Reentrenar) {
        & $Python -m scripts.verify_project
        if ($LASTEXITCODE -ne 0) { throw 'La verificación final falló.' }
    } else {
        Write-Host 'Para generar datos/modelo: .\.venv\Scripts\python.exe -m src.models.train --from-raw'
    }
}
finally {
    Pop-Location
}
