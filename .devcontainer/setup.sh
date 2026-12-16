#!/usr/bin/env bash
# One-time setup for a Codespace (same steps as the Dockerfile). Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends cmake libsndfile1 >/dev/null
python -m pip install -q --upgrade pip
# torchvision is needed by the SAM tongue segmenter; without it SAM falls back to slow GrabCut
python -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu \
  || python -m pip install -q torch torchvision   # fallback: PyPI build (larger, also works on CPU)
python -m pip install -q -r requirements.txt
python -c "import llama_cpp" 2>/dev/null || CMAKE_ARGS="-DGGML_NATIVE=OFF" python -m pip install -q llama-cpp-python==0.3.38
bash scripts/fetch_assets.sh
python scripts/prepare_space.py   # sample tongue photos + calibration sample
echo "Setup finished."
