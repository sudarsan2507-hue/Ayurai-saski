#!/usr/bin/env bash
# Downloads models and the classical corpus at build time. Nothing here is
# bundled in the repo (see LICENCES.md). Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=https://huggingface.co
MODELS_DIR=${SAKSI_MODELS_DIR:-models}
dl() { # repo file...
  local repo=$1; shift; local dir=$MODELS_DIR/$(basename "$repo")
  for f in "$@"; do
    mkdir -p "$dir/$(dirname "$f")"
    [ -s "$dir/$f" ] || curl -fsSL --retry 5 -C - -o "$dir/$f" "$HF/$repo/resolve/main/$f"
  done
}
mkdir -p "$MODELS_DIR" data/corpus/raw
[ -s "$MODELS_DIR/AyurParam-Q4_K_M.gguf" ] || curl -fsSL --retry 5 -C - -o "$MODELS_DIR/AyurParam-Q4_K_M.gguf" \
  "$HF/arunmcops/AyurParam-GGUF/resolve/main/AyurParam-Q4_K_M.gguf"
dl lytang/MiniCheck-Flan-T5-Large config.json generation_config.json pytorch_model.bin spiece.model tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json
dl intfloat/multilingual-e5-small config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model modules.json sentence_bert_config.json 1_Pooling/config.json
dl BAAI/bge-reranker-base config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
dl facebook/sam2.1-hiera-tiny config.json model.safetensors preprocessor_config.json processor_config.json

G=https://gretil.sub.uni-goettingen.de/gretil/corpustei/transformations/plaintext
for f in sa_vAgbhaTa-aSTAGgahRdayasUtra sa_agniveza-carakasaMhitA-parts-comm sa_bhAvamizra-bhAvaprakAza; do
  [ -s data/corpus/raw/$f.txt ] || curl -fsSL --retry 5 -o data/corpus/raw/$f.txt "$G/$f.txt"
done
python saksi/corpus/build.py
python - <<'EOF'
import json, sys
sys.path.insert(0, "data/corpus")
from gloss_core import G
with open("data/corpus/gloss.jsonl", "w", encoding="utf-8") as f:
    for k, en in G.items():
        f.write(json.dumps({"id": k, "en": en, "method": "draft:claude", "reviewer": None}, ensure_ascii=False) + "\n")
print(len(G), "draft glosses")
EOF
