$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

if (-not $env:ALIGNER_RESOURCES_ROOT) {
    $env:ALIGNER_RESOURCES_ROOT = Join-Path (Split-Path $Root -Parent) "AlignerStudioResources"
}
$Python = Join-Path $env:ALIGNER_RESOURCES_ROOT "runtime\python-env\Scripts\python.exe"
$Pnpm = Get-Command pnpm -ErrorAction SilentlyContinue

if (-not (Test-Path $Python)) {
    throw "Missing repository Python environment: $Python"
}
if (-not $Pnpm) {
    throw "Missing pnpm. Install project JavaScript dependencies before starting the demo."
}

$env:PYTHONPATH = ".;services/api"
if (-not $env:ALIGNERSTUDIO_SEGMENTATION_BACKEND) {
    $env:ALIGNERSTUDIO_SEGMENTATION_BACKEND = "toothgroupnet"
}
$env:ALIGNERSTUDIO_VALIDATION_PROCESS_ISOLATION = "0"

$Api = Start-Process -PassThru -FilePath $Python -ArgumentList @(
    "-m", "uvicorn", "app.main:app",
    "--app-dir", "services/api",
    "--host", "127.0.0.1",
    "--port", "8000"
) -WorkingDirectory $Root

$Web = Start-Process -PassThru -FilePath $Pnpm.Source -ArgumentList @(
    "--filter", "@alignerstudio/web", "dev", "--host", "127.0.0.1", "--strictPort"
) -WorkingDirectory $Root

try {
    for ($attempt = 0; $attempt -lt 120; $attempt++) {
        try {
            $health = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
            if ($health.StatusCode -eq 200) { break }
        } catch {}
        Start-Sleep -Milliseconds 250
    }

    Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8000/health" -TimeoutSec 5 | Out-Null

    for ($attempt = 0; $attempt -lt 120; $attempt++) {
        try {
            $frontend = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:5173/" -TimeoutSec 2
            if ($frontend.StatusCode -eq 200) { break }
        } catch {}
        Start-Sleep -Milliseconds 250
    }

    Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:5173/" -TimeoutSec 5 | Out-Null

    Write-Host "AlignerStudio backend:  http://127.0.0.1:8000"
    Write-Host "AlignerStudio frontend: http://127.0.0.1:5173"
    Start-Process "http://127.0.0.1:5173/"

    Write-Host "Press Ctrl+C to stop the demo."
    Wait-Process -Id $Api.Id, $Web.Id -ErrorAction SilentlyContinue
} finally {
    if ($Api -and -not $Api.HasExited) { Stop-Process -Id $Api.Id -Force }
    if ($Web -and -not $Web.HasExited) { Stop-Process -Id $Web.Id -Force }
}
