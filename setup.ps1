# Prepara el entorno de Python 3.12 de la práctica en .venv.
# Uso: .\setup.ps1 [-PythonExe ruta\python.exe] [-UpdateDependencies]
#   -PythonExe           intérprete con el que se crea el entorno (por defecto, «python»).
#   -UpdateDependencies  instala versiones nuevas y las anota aparte, sin tocar el lock verificado.
param([string]$PythonExe = "python", [switch]$UpdateDependencies)
# Cualquier error detiene el script en vez de continuar con un entorno a medias.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$interpreter = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
# El entorno sólo se crea si no existe; se exige Python 3.12, el verificado.
if (-not (Test-Path -LiteralPath $interpreter)) {
    & $PythonExe -c "import sys; assert sys.version_info[:2] == (3,12), 'Usar Python 3.12 para reproducir el entorno verificado'"
    if ($LASTEXITCODE -ne 0) { throw "Se requiere Python 3.12" }
    & $PythonExe -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "No se pudo crear el entorno" }
}
# requirements-lock.txt fija las versiones exactas con que se obtuvieron los resultados.
$dependencies = if ($UpdateDependencies) { "requirements.txt" } else { "requirements-lock.txt" }
& $interpreter -m pip install -r $dependencies
if ($LASTEXITCODE -ne 0) { throw "Falló la instalación de dependencias" }
# Instala el paquete video_recommender en modo editable (-e), sin volver a resolver dependencias.
& $interpreter -m pip install --no-deps --no-build-isolation -e .
if ($LASTEXITCODE -ne 0) { throw "Falló la instalación del paquete local" }
if ($UpdateDependencies) {
    & $interpreter -m pip freeze --exclude deep-learning-objects | Set-Content requirements-development.txt
    Write-Output "Versiones nuevas registradas en requirements-development.txt; el lock verificado se conserva."
}
# FFmpeg y FFprobe sólo hacen falta para extraer fotogramas de vídeos nuevos.
Get-Command ffmpeg, ffprobe -ErrorAction Stop | Out-Null
Write-Output "Entorno preparado. Ejecutar .\.venv\Scripts\python.exe -m unittest discover -s tests para comprobarlo."
