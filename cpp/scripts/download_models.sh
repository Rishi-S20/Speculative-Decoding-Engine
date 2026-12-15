#!/usr/bin/env bash
# Download Qwen2.5 Instruct checkpoints from Hugging Face with plain curl.
#
#   cpp/scripts/download_models.sh                       # 0.5B + 1.5B (~4 GB) -> ~/models
#   cpp/scripts/download_models.sh /data/models          # somewhere else
#   cpp/scripts/download_models.sh ~/models Qwen2.5-7B-Instruct   # extra models (7B: ~15 GB)
#
# The tests look in ~/models, or in $SPECDEC_MODELS_DIR.
set -euo pipefail
dest="${1:-${SPECDEC_MODELS_DIR:-$HOME/models}}"
shift || true
models=(Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct "$@")

fetch() {  # fetch <model> <file>
  local out="$dest/$1/$2"
  if [[ -s "$out" ]]; then echo "have $1/$2"; return; fi
  echo "downloading $1/$2"
  curl -fL --retry 3 -o "$out.part" "https://huggingface.co/Qwen/$1/resolve/main/$2"
  mv "$out.part" "$out"
}

for model in "${models[@]}"; do
  mkdir -p "$dest/$model"
  fetch "$model" config.json
  fetch "$model" generation_config.json
  # Big models are split into shards listed in an index file. (Check for a
  # local index first, so re-running offline works.)
  if [[ -s "$dest/$model/model.safetensors.index.json" ]] ||
     curl -fsIL "https://huggingface.co/Qwen/$model/resolve/main/model.safetensors.index.json" >/dev/null 2>&1; then
    fetch "$model" model.safetensors.index.json
    for shard in $(grep -o 'model-[0-9]*-of-[0-9]*\.safetensors' "$dest/$model/model.safetensors.index.json" | sort -u); do
      fetch "$model" "$shard"
    done
  else
    fetch "$model" model.safetensors
  fi
done
echo "models are in $dest"
