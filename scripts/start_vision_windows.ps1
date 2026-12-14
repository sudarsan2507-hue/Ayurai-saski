param([int]$Port = 8007, [string]$ModelsRoot = 'D:\Ayurai-models')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$model = Join-Path $ModelsRoot 'VisionPsy2-850M'
if (!(Test-Path -LiteralPath (Join-Path $model 'model.safetensors'))) {
    throw "VisionPsy2-850M is missing from $model"
}
$env:SAKSI_VISIONPSY_DIR = [System.IO.Path]::GetFullPath($model)
if (!$env:SAKSI_THREADS) { $env:SAKSI_THREADS = '1' }
$python = 'D:\Ayurai-torch-gpu\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw "GPU Python not found: $python" }
& $python -m uvicorn saksi.vision_service:app --host 127.0.0.1 --port $Port
