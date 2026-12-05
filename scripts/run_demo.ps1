# Sarpa Raksha — demo launcher (Windows PowerShell)
# Starts the 3 local services in separate windows, then opens the app in your browser.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts/run_demo.ps1

$root = Split-Path -Parent $PSScriptRoot   # project root (this script lives in scripts/)
Write-Host "Starting Sarpa Raksha demo services..." -ForegroundColor Cyan

# 1. Model inference service (species + venom)  -> http://127.0.0.1:8000
Start-Process powershell -ArgumentList "-NoExit","-Command","cd '$root'; python src/inference_service.py 8000"

# 2. Node backend (dispatch + hospitals)        -> http://127.0.0.1:5000
Start-Process powershell -ArgumentList "-NoExit","-Command","cd '$root/app/sarpa-raksha/backend'; `$env:PORT=5000; node server.js"

# 3. React frontend (the app)                   -> http://localhost:3000
Start-Process powershell -ArgumentList "-NoExit","-Command","cd '$root/app/sarpa-raksha/frontend'; `$env:PORT=3000; `$env:BROWSER='none'; npm start"

Write-Host "Waiting for the frontend to compile (~30-60s), then opening the app..." -ForegroundColor Cyan
Start-Sleep -Seconds 35
Start-Process "http://localhost:3000"
Write-Host "Open http://localhost:3000  — use your browser's device toolbar (F12 -> phone icon) for mobile view." -ForegroundColor Green
