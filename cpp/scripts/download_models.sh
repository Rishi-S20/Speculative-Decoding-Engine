#!/usr/bin/env bash
# Download the two Qwen2.5 Instruct checkpoints the engine is tested with
# (~4 GB total) into $1 (default: ~/models), using plain curl.
#
#   cpp/scripts/download_models.sh            # -> ~/models
#   SPECDEC_MODELS_DIR=/data/models cpp/scripts/download_models.sh
set -euo pipefail
dest="${1:-${SPECDEC_MODELS_DIR:-$HOME/models}}"
for model in Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct; do
  mkdir -p "$dest/$model"
  for f in config.json generation_config.json model.safetensors; do
    if [[ -s "$dest/$model/$f" ]]; then
      echo "have $model/$f"
    else
      echo "downloading $model/$f"
      curl -fL --retry 3 -o "$dest/$model/$f" "https://huggingface.co/Qwen/$model/resolve/main/$f"
    fi
  done
done
echo "models are in $dest (the tests look in ~/models, or set SPECDEC_MODELS_DIR=$dest)"
