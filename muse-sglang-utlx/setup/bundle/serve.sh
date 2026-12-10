#!/usr/bin/env bash
# Serve BF16 Muse Spark Open on all 8 MI355X GPUs (TP8/EP8) with DFlash2 speculative decoding,
# FlyDSL MoE experts and AITER attention. OpenAI-compatible API on port 30000.
# Extra arguments are appended to the server command, e.g. ./serve.sh --context-length 32768
set -euo pipefail

BUNDLE="$(cd "$(dirname "$0")" && pwd)"
source "${WORKDIR:-$BUNDLE}/sglang-rocm-venv/bin/activate"

export ROCM_HOME=/opt/rocm
export PATH=$ROCM_HOME/bin:$ROCM_HOME/llvm/bin:$PATH
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

export CARGO_HTTP_PROXY=http://fwdproxy:8080
export CARGO_HTTP_CAINFO=/etc/pki/tls/certs/fb_certs.pem

# Weights are already in the HF cache (download_models.sh); don't let startup try to re-download.
export HF_HUB_OFFLINE=1

export SGLANG_USE_AITER=1
export SGLANG_USE_AITER_UNIFIED_ATTN=1
export MUSE_MOE_BACKEND=flydsl

exec sglang serve \
  --model-path meta-models/Muse-Spark-Open-816B-A42B \
  --tp-size 8 \
  --ep-size 8 \
  --dtype bfloat16 \
  --attention-backend aiter \
  --page-size 16 \
  --mem-fraction-static 0.92 \
  --host 0.0.0.0 \
  --port 30000 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
  --speculative-draft-attention-backend triton \
  --speculative-num-draft-tokens 8 \
  --reasoning-parser muse \
  --tool-call-parser muse \
  "$@"
