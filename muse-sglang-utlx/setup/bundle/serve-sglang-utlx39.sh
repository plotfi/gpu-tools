#!/usr/bin/env bash
# Serve BF16 Muse Spark Open on all 8 MI355X GPUs (TP8/EP8) with DFlash2 speculative decoding, from the
# Triton 3.9 + uTLX venv (sglang-utlx39-venv): torch 2.15.0+rocm7.14, triton-rocm 3.9.0, triton-utlx
# 3.9.0.post4, aiter 285579b6 with the ported Muse patches (aiter-patches/patches-285579b6), and SGLang
# plotfi-utlx-gemm-moe installed from its own worktree. OpenAI-compatible API on port 30000.
#
# Same server flags as serve.sh. Differences: the venv; ROCM_HOME is the venv's pip ROCm 7.14 SDK
# rather than /opt/rocm (7.0.2), so aiter's JIT builds with the HIP that torch was built against;
# TRITON_DEFAULT_FP_FUSION is set for Triton 3.9; and the TLX MoE and GEMM backends are on by default.
#
# Overrides (environment):
#   MUSE_MOE_BACKEND=flydsl     use the FlyDSL experts instead of TLX
#   SGLANG_USE_TLX_GEMM=0       keep unquantized linears off the TLX GEMM
#   HIP_VISIBLE_DEVICES=...     GPU list (default 0-7)
# Extra arguments are appended to the server command, e.g. ./serve-sglang-utlx39.sh --context-length 32768
set -euo pipefail

BUNDLE="$(cd "$(dirname "$0")" && pwd)"
VENV="${WORKDIR:-$BUNDLE}/sglang-utlx39-venv"
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "error: $VENV not found; build the Triton 3.9 + uTLX venv first" >&2
  exit 1
fi
source "$VENV/bin/activate"

# The pip ROCm SDK (rocm[devel]) that matches torch's HIP; hipcc and the HIP headers come from here.
if ! ROCM_HOME="$(rocm-sdk path --root 2>/dev/null)"; then
  echo "error: rocm-sdk path --root failed; install rocm[devel] matching torch's ROCm into $VENV" >&2
  exit 1
fi
export ROCM_HOME ROCM_PATH="$ROCM_HOME"
export PATH="$ROCM_HOME/bin:$PATH"
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

export CARGO_HTTP_PROXY=http://fwdproxy:8080
export CARGO_HTTP_CAINFO=/etc/pki/tls/certs/fb_certs.pem

# Weights are already in the HF cache (download_models.sh); don't let startup try to re-download.
export HF_HUB_OFFLINE=1

# Triton 3.9 warns that this default flips in 3.10; pin today's behavior.
export TRITON_DEFAULT_FP_FUSION=${TRITON_DEFAULT_FP_FUSION:-1}

export SGLANG_USE_AITER=1
export SGLANG_USE_AITER_UNIFIED_ATTN=1
# With --attention-backend aiter and context > 8192, SGLang scales --mem-fraction-static by 0.85
# (0.92 -> 0.782). This tree also counts the DFlash2 draft weights, so 0.782 leaves no KV cache
# ("raise --mem-fraction-static above 0.822"). Use the 0.92 below as given.
export SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=${SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION:-1}
# aiter's tuned bf16 GEMM tables (configs/model_configs/*bf16_tuned_gemm*.csv, including the Muse
# table) pin hipBLASLt solution indices from the ROCm 7.0 hipBLASLt. ROCm 7.14's hipBLASLt rejects
# them (HIPBLAS_STATUS_INVALID_VALUE, then the process exits during CUDA graph capture). Serve from a
# merged copy without the hipblaslt rows; those shapes fall back to aiter's default torch GEMM.
AITER_GEMM_CSV="$BUNDLE/aiter-bf16-tuned-gemm-rocm714.csv"
python -P - "$(python -P -c 'import aiter, os; print(os.path.dirname(aiter.__file__))')/configs" \
  "$AITER_GEMM_CSV" <<'EOF'
import glob, sys
import pandas as pd
configs, out = sys.argv[1:]
files = [f"{configs}/bf16_tuned_gemm.csv"] + sorted(
    f for f in glob.glob(f"{configs}/model_configs/*bf16_tuned_gemm*.csv") if "untuned" not in f)
merged = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates()
kept = merged[merged["libtype"] != "hipblaslt"]
kept.to_csv(out, index=False)
print(f"aiter bf16 GEMM table: {len(kept)} rows kept, {len(merged) - len(kept)} hipblaslt rows dropped -> {out}")
EOF
export AITER_CONFIG_GEMM_BF16="$AITER_GEMM_CSV"

export MUSE_MOE_BACKEND=${MUSE_MOE_BACKEND:-tlx}
export SGLANG_USE_TLX_GEMM=${SGLANG_USE_TLX_GEMM:-1}

# Fail before the 8-rank launch if the venv is incomplete. torch is imported before TLX on purpose:
# with torch 2.15 and triton-utlx 3.9.0.post4, loading uTLX first aborts with an LLVM option clash.
# -P keeps the CWD off sys.path: the bundle's ./sglang checkout would shadow the installed package.
python -P - <<'EOF'
import torch, triton
import triton.language.extra.tlx  # noqa: F401  registered by the uTLX .pth hook
import aiter, sglang  # noqa: F401
print(
    f"torch {torch.__version__} (HIP {torch.version.hip}), triton {triton.__version__}, "
    f"sglang from {sglang.__file__.rsplit('/python/', 1)[0]}"
)
EOF
echo "ROCM_HOME=$ROCM_HOME MUSE_MOE_BACKEND=$MUSE_MOE_BACKEND SGLANG_USE_TLX_GEMM=$SGLANG_USE_TLX_GEMM"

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
