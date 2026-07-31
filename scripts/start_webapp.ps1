param(
    [int]$Port = 7860,
    [switch]$Demo
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'

if (-not (Test-Path $Python)) {
    throw 'The .venv environment is missing. Run scripts\setup_windows.ps1 first.'
}

$arguments = @(
    '-u',
    (Join-Path $RepoRoot 'webapp\app.py'),
    '--host', '127.0.0.1',
    '--port', $Port
)
if ($Demo) {
    $arguments += '--demo'
}

Push-Location $RepoRoot
try {
    Write-Host "Starting TRELLIS Studio at http://127.0.0.1:$Port"
    & $Python @arguments
}
finally {
    Pop-Location
}
