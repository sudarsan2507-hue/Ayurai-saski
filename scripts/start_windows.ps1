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
$python = 'python'
$gpuPython = 'D:\Ayurai-torch-gpu\Scripts\python.exe'
if (Test-Path -LiteralPath $gpuPython) { $python = $gpuPython }

# Use the GPU by default when this Python can reach one (e.g. RTX 4060 8 GB:
# AyurParam ~1.7 GB + MiniCheck ~1.6 GB fp16 fit with VisionPsy2 and SAM).
# Set AYURPARAM_GPU_LAYERS=0 or SAKSI_MINICHECK_DEVICE=cpu to force the CPU.
$probe = @'
import json
out = {"torch_cuda": False, "gpu": None, "llama_gpu": False}
try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        out.update(torch_cuda=True, gpu=f"{p.name}, {p.total_memory // 2**20} MB")
except Exception:
    pass
try:
    import llama_cpp
    out["llama_gpu"] = bool(llama_cpp.llama_supports_gpu_offload())
except Exception:
    pass
print(json.dumps(out))
'@
$gpu = $null
try { $gpu = (& $python -c $probe | Select-Object -Last 1) | ConvertFrom-Json } catch { }
if (!$env:SAKSI_MINICHECK_DEVICE) {
    $env:SAKSI_MINICHECK_DEVICE = if ($gpu -and $gpu.torch_cuda) { 'cuda' } else { 'cpu' }
}
if (!$env:AYURPARAM_GPU_LAYERS) {
    $env:AYURPARAM_GPU_LAYERS = if ($gpu -and $gpu.llama_gpu) { '99' } else { '0' }
}
if ($gpu -and $gpu.gpu) { Write-Host "GPU: $($gpu.gpu)" } else { Write-Host "No CUDA GPU found for $python; running on CPU." }
Write-Host "MiniCheck on $env:SAKSI_MINICHECK_DEVICE; AyurParam GPU layers: $env:AYURPARAM_GPU_LAYERS"
if ($gpu -and $gpu.torch_cuda -and -not $gpu.llama_gpu) {
    Write-Host "llama-cpp-python here is a CPU build, so AyurParam stays on the CPU. Install a CUDA build to move it to the GPU."
}
Write-Host "Starting AyurAI at http://127.0.0.1:$Port"
& $python -m uvicorn saksi.api:app --host 127.0.0.1 --port $Port
