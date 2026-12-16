# Start AyurAI-Saksi on this laptop and share it through a free Cloudflare quick tunnel.
# Usage (PowerShell, from the repo folder):  .\scripts\start_tunnel_windows.ps1
# The public link works only while this window stays open and the laptop is online.
param([int]$Port = 8001)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

# 1. cloudflared (no account needed for quick tunnels)
$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (!$cf) {
    $cf = Join-Path $projectRoot 'tools\cloudflared.exe'
    if (!(Test-Path -LiteralPath $cf)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $cf) | Out-Null
        Write-Host 'Downloading cloudflared...'
        & curl.exe -fL --retry 3 --output $cf 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe'
        if ($LASTEXITCODE -ne 0) { throw "cloudflared download failed (curl exit $LASTEXITCODE)" }
    }
}

# 2. The app, in its own window (stop it by closing that window)
$health = "http://127.0.0.1:$Port/api/health"
$up = $false
try { Invoke-RestMethod $health -TimeoutSec 3 | Out-Null; $up = $true } catch {}
if (!$up) {
    Write-Host "Starting the app on port $Port in a new window..."
    Start-Process powershell -ArgumentList @('-NoExit', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'start_windows.ps1'), '-Port', $Port)
}
Write-Host 'Waiting for the models to load (first start can take a few minutes)...'
$deadline = (Get-Date).AddMinutes(15)
while ($true) {
    try { if ((Invoke-RestMethod $health -TimeoutSec 5).engine_loaded) { break } } catch {}
    if ((Get-Date) -gt $deadline) { throw 'The app did not become ready in 15 minutes. Check the app window for errors.' }
    Start-Sleep -Seconds 5
}
Write-Host 'App is ready.'

# 3. The tunnel
$log = Join-Path $env:TEMP 'saksi-cloudflared.log'
Remove-Item -LiteralPath $log -ErrorAction SilentlyContinue
$proc = Start-Process -FilePath $cf -ArgumentList @('tunnel', '--no-autoupdate', '--url', "http://127.0.0.1:$Port") -RedirectStandardError $log -PassThru -WindowStyle Hidden
$url = $null
for ($i = 0; $i -lt 60 -and !$url; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path -LiteralPath $log) {
        $m = Select-String -LiteralPath $log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value }
    }
}
if (!$url) { Stop-Process -Id $proc.Id -ErrorAction SilentlyContinue; throw "No tunnel URL. See $log" }

$pages = "https://sudarsan2507-hue.github.io/Ayurai-saski/app.html?api=$url"
Write-Host ''
Write-Host '=== AyurAI-Saksi is live ===' -ForegroundColor Green
Write-Host "App (direct):        $url/app"
Write-Host "Showcase (Pages):    $pages"
Write-Host 'The link changes every time this script runs. Press Ctrl+C to stop sharing.'
Set-Clipboard -Value "$url/app" -ErrorAction SilentlyContinue
try { Wait-Process -Id $proc.Id } finally { Stop-Process -Id $proc.Id -ErrorAction SilentlyContinue }
