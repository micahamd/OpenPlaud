param(
    [int]$Port = 8765,
    [switch]$RebuildFrontend
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $RootDir "frontend"
$DistIndex = Join-Path $FrontendDir "dist\index.html"
$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"

if ($RebuildFrontend -or -not (Test-Path -Path $DistIndex -PathType Leaf)) {
    Write-Host "Building frontend..."
    Push-Location $FrontendDir
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend build failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

if (-not (Test-Path -Path $PythonExe -PathType Leaf)) {
    throw "Python virtualenv executable not found at $PythonExe"
}

Write-Host "Launching OpenPlaud at http://127.0.0.1:$Port"
& $PythonExe -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
