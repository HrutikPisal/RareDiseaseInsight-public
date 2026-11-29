# start_dev.ps1 - Start API + Next.js for local prototype demo (Windows)
# Usage: .\scripts\start_dev.ps1 [-WithWorkers]

param(
    [switch]$WithWorkers
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

Write-Host "RareDiseaseInsight - local dev startup" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Write-Warning ".env not found. Create .env and set YOUR_EMAIL plus at least one LLM API key."
}

if (-not (Test-Path "chroma_db")) {
    Write-Warning "chroma_db/ missing. Run: python build_vectorstore.py"
}

Write-Host "Starting FastAPI on http://localhost:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ProjectRoot'; uvicorn api.main:app --reload --host 0.0.0.0 --port 8000"

Start-Sleep -Seconds 2

Write-Host "Starting Next.js on http://localhost:3000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ProjectRoot\frontend'; npm run dev"

if ($WithWorkers) {
    Write-Host "Starting Celery worker + beat (watchlist digests) ..." -ForegroundColor Green
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ProjectRoot'; celery -A scheduler.cron_jobs worker --loglevel=info --pool=solo"
    Start-Sleep -Seconds 1
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$ProjectRoot'; celery -A scheduler.cron_jobs beat --loglevel=info"
}

Write-Host ""
Write-Host "Open http://localhost:3000 for the prototype UI." -ForegroundColor Cyan
Write-Host "Watchlist digests: http://localhost:3000/watchlist" -ForegroundColor Cyan
Write-Host "API docs: http://localhost:8000/docs" -ForegroundColor Cyan
if (-not $WithWorkers) {
    Write-Host "Tip: re-run with -WithWorkers to enable scheduled Celery digests." -ForegroundColor DarkGray
}
