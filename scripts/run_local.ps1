# Sarpa Raksha - local LAN launcher
# Runs the whole demo on your laptop and lets your phone connect over the SAME WiFi.
# - Backend (dispatch server, real-time)  : port 5000
# - Frontend (the app, static build)      : port 8080
# - AI (wound + snake) runs ON-DEVICE in the browser (no server, works offline)
# Usage: right-click this file -> "Run with PowerShell"   (or:  powershell -ExecutionPolicy Bypass -File scripts/run_local.ps1)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)   # project root (this script lives in scripts/)
$fe = Join-Path $root "app\sarpa-raksha\frontend"
$be = Join-Path $root "app\sarpa-raksha\backend"

# --- find this laptop's WiFi/LAN IPv4 (skip loopback, link-local, VirtualBox 192.168.56.x) ---
$ip = Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.|192\.168\.56\.)' -and
                 $_.IPAddress -match '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)' } |
  Sort-Object InterfaceMetric | Select-Object -First 1 -ExpandProperty IPAddress
if (-not $ip) { $ip = "localhost" }

# --- free ports 8080 (app) and 5000 (backend) if a previous run left them busy ---
foreach ($port in 8080, 5000) {
  try {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
      Select-Object -ExpandProperty OwningProcess -Unique |
      ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
  } catch {}
}
Start-Sleep -Milliseconds 500

# --- build the app if it hasn't been built yet ---
if (-not (Test-Path (Join-Path $fe "build\index.html"))) {
  Write-Host "First run: building the app (a few minutes)..." -ForegroundColor Yellow
  Push-Location $fe; $env:CI = "false"; npm run build; Pop-Location
}

# --- start the backend (dispatch) in its own window ---
Start-Process powershell -ArgumentList "-NoExit","-Command","`$Host.UI.RawUI.WindowTitle='Sarpa backend :5000'; cd '$be'; node server.js"
# --- start the static server for the built app in its own window ---
Start-Process powershell -ArgumentList "-NoExit","-Command","`$Host.UI.RawUI.WindowTitle='Sarpa app :8080'; cd '$fe'; npx --yes serve -s build -l tcp://0.0.0.0:8080"

Start-Sleep -Seconds 3
Write-Host ""
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "  Sarpa Raksha is running." -ForegroundColor Green
Write-Host ""
Write-Host "  On THIS laptop:            http://localhost:8080"
Write-Host "  On your PHONE (same WiFi): http://$ip`:8080"
Write-Host "==========================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  If the phone can't open it, run these ONCE in an Admin PowerShell:" -ForegroundColor Yellow
Write-Host "    New-NetFirewallRule -DisplayName 'Sarpa 8080' -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow"
Write-Host "    New-NetFirewallRule -DisplayName 'Sarpa 5000' -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow"
Write-Host ""
Write-Host "  Close the two popup windows to stop the servers." -ForegroundColor DarkGray
