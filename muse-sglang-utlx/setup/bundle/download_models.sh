#!/usr/bin/env bash
# Download the BF16 Muse Spark Open checkpoint (1644 GB, 65 shards) and the DFlash2 draft (9.8 GB)
# into the Hugging Face cache (~/.cache/huggingface/hub). Re-run to resume an interrupted download;
# the server cannot start until both are complete.
# Needs a Hugging Face login with access to meta-models (`hf auth login`, or HF_TOKEN).
set -euo pipefail

BUNDLE="$(cd "$(dirname "$0")" && pwd)"
source "${WORKDIR:-$BUNDLE}/sglang-rocm-venv/bin/activate"
export HTTPS_PROXY=${HTTPS_PROXY:-http://fwdproxy:8080} HTTP_PROXY=${HTTP_PROXY:-http://fwdproxy:8080}

hf download RadixArk/Muse-Spark-Open-DFlash2
hf download meta-models/Muse-Spark-Open-816B-A42B --max-workers 16

# Both snapshots must be complete; a partial download fails at server start.
SNAP=$(ls -d ~/.cache/huggingface/hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots/*/)
SHARDS=$(ls "$SNAP" | grep -c 'safetensors$')
echo "base model shards: $SHARDS/65"
[ "$SHARDS" -eq 65 ]
ls ~/.cache/huggingface/hub/models--RadixArk--Muse-Spark-Open-DFlash2/snapshots/*/model.safetensors
