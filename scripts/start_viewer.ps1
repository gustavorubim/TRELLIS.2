param(
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'

if (-not (Test-Path $Python)) {
    throw 'The .venv environment is missing. Run scripts\setup_windows.ps1 first.'
}

Push-Location $RepoRoot
try {
    & $Python -m http.server $Port --bind 127.0.0.1
}
finally {
    Pop-Location
}
