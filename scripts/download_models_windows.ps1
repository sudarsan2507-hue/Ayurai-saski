param([string]$ModelsRoot = (Join-Path $PSScriptRoot '..\models'), [switch]$RetrievalVisionOnly)
$ErrorActionPreference = 'Stop'
$modelsRoot = [System.IO.Path]::GetFullPath($ModelsRoot)
$hf = 'https://huggingface.co'
New-Item -ItemType Directory -Force -Path $modelsRoot | Out-Null
$env:SAKSI_MODELS_DIR = $modelsRoot

function Get-HfFiles([string]$repo, [string[]]$files) {
    $dir = Join-Path $modelsRoot ($repo.Split('/')[-1])
    foreach ($file in $files) {
        $dest = Join-Path $dir ($file -replace '/', '\')
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
        $marker = "$dest.complete"
        if (Test-Path $marker) { continue }
        Write-Host "Downloading $repo/$file"
        & curl.exe -4 -fsSL --retry 5 --retry-all-errors --connect-timeout 30 --speed-limit 1024 --speed-time 60 --max-time 900 --continue-at - --output $dest "$hf/$repo/resolve/main/$file"
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $repo/$file (curl exit $LASTEXITCODE)" }
        Set-Content -Path $marker -Value 'complete' -NoNewline
    }
}

$gguf = Join-Path $modelsRoot 'AyurParam-Q4_K_M.gguf'
if (!$RetrievalVisionOnly -and !(Test-Path "$gguf.complete")) {
    Write-Host 'Downloading AyurParam 2.9B GGUF'
    & curl.exe -fL --retry 5 --retry-all-errors --max-time 900 --continue-at - --output $gguf "$hf/arunmcops/AyurParam-GGUF/resolve/main/AyurParam-Q4_K_M.gguf"
    if ($LASTEXITCODE -ne 0) { throw "AyurParam download failed (curl exit $LASTEXITCODE)" }
    Set-Content -Path "$gguf.complete" -Value 'complete' -NoNewline
}

if (!$RetrievalVisionOnly) {
    Get-HfFiles 'lytang/MiniCheck-Flan-T5-Large' @('config.json','generation_config.json','pytorch_model.bin','spiece.model','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json')
}
Get-HfFiles 'intfloat/multilingual-e5-small' @('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model','modules.json','sentence_bert_config.json','1_Pooling/config.json')
Get-HfFiles 'BAAI/bge-reranker-base' @('config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model')
Get-HfFiles 'facebook/sam2.1-hiera-tiny' @('config.json','model.safetensors','preprocessor_config.json','processor_config.json')

Write-Host "All model files are in $modelsRoot"
Write-Host 'Set this for each PowerShell session before starting the app:'
Write-Host ('$env:SAKSI_MODELS_DIR = "' + $modelsRoot + '"')
