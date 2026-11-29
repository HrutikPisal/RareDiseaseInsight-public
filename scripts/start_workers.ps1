# Start Celery worker + beat (uses REDIS_URL from .env via dotenv in cron_jobs).
# Run from repo root in a separate terminal from start_dev.ps1.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".env")) {
    Write-Warning ".env not found — set REDIS_URL (Upstash rediss://...)"
}

Write-Host "Starting Celery worker..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$Root'; celery -A scheduler.cron_jobs worker --loglevel=info -E --pool=solo"
)

Start-Sleep -Seconds 2

Write-Host "Starting Celery beat..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "Set-Location '$Root'; celery -A scheduler.cron_jobs beat --loglevel=info"
)

Write-Host "Done. Verify: python scripts/check_celery.py" -ForegroundColor Green
