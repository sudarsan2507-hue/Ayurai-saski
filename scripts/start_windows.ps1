param([int]$Port = 8001, [string]$ModelsRoot = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (!$ModelsRoot) {
    if ($env:SAKSI_MODELS_DIR) {
        $ModelsRoot = $env:SAKSI_MODELS_DIR
    } elseif (Test-Path -LiteralPath 'D:\Ayurai-models\AyurParam-Q4_K_M.gguf') {
        $ModelsRoot = 'D:\Ayurai-models'
    } else {
        $ModelsRoot = Join-Path $projectRoot 'models'
    }
}
$required = @('AyurParam-Q4_K_M.gguf', 'multilingual-e5-small\config.json', 'bge-reranker-base\config.json', 'MiniCheck-Flan-T5-Large\config.json', 'sam2.1-hiera-tiny\config.json')
foreach ($file in $required) {
    if (!(Test-Path -LiteralPath (Join-Path $ModelsRoot $file))) {
        throw "Missing model: $file. Run scripts\download_models_windows.ps1 first."
    }
}
$env:SAKSI_MODELS_DIR = [System.IO.Path]::GetFullPath($ModelsRoot)
if (!$env:NVIDIA_API_KEY) {
    $env:NVIDIA_API_KEY = [Environment]::GetEnvironmentVariable('NVIDIA_API_KEY', 'User')
}
if (!$env:SAKSI_THREADS) { $env:SAKSI_THREADS = '1' }
$visionPsy = Join-Path $ModelsRoot 'VisionPsy2-850M'
if (!$env:SAKSI_VISIONPSY_DIR -and (Test-Path -LiteralPath $visionPsy)) {
    $env:SAKSI_VISIONPSY_DIR = [System.IO.Path]::GetFullPath($visionPsy)
}
if (!$env:SAKSI_VISION_URL) { $env:SAKSI_VISION_URL = 'http://127.0.0.1:8007' }
if (!$env:AYURPARAM_GPU_LAYERS) { $env:AYURPARAM_GPU_LAYERS = '0' }
Write-Host "Starting AyurAI at http://127.0.0.1:$Port"
$gpuPython = 'D:\Ayurai-torch-gpu\Scripts\python.exe'
if (Test-Path -LiteralPath $gpuPython) {
    & $gpuPython -m uvicorn saksi.api:app --host 127.0.0.1 --port $Port
} else {
    python -m uvicorn saksi.api:app --host 127.0.0.1 --port $Port
}
