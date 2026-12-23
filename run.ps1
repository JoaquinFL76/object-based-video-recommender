# Ejecuta una fase de la práctica con el entorno de .venv.
# Uso: .\run.ps1 -Mode pilot|full|report|verify [-RunId nombre]
#   verify  comprueba la ejecución guardada, sin escribir resultados (sólo lectura).
#   report  regenera figuras, cuaderno, memoria e informe desde los resultados guardados.
#   pilot   experimento reducido (10 vídeos por categoría) en una ejecución propia.
#   full    experimento completo: descarga, extracción, entrenamiento y evaluación.
param([ValidateSet("pilot","full","report","verify")][string]$Mode="report", [string]$RunId="")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$interpreter = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $interpreter)) { throw "Ejecuta setup.ps1 con Python 3.12" }
# Sin -RunId, el piloto usa pilot-v2 y el resto, la ejecución de referencia full-v2.
if (-not $RunId) { $RunId = if ($Mode -eq "pilot") { "pilot-v2" } else { "full-v2" } }
switch ($Mode) {
    "pilot" { & $interpreter -m video_recommender full --run $RunId --pilot }
    "full" { & $interpreter -m video_recommender full --run $RunId }
    "report" { & $interpreter -m video_recommender report --run $RunId }
    "verify" { & $interpreter -m video_recommender validate --run $RunId }
}
# $LASTEXITCODE es el código de salida del último programa: distinto de 0 indica error.
if ($LASTEXITCODE -ne 0) { throw "Falló el modo $Mode" }
