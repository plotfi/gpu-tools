#!/usr/bin/env bash
# Serve Muse Spark Open 816B-A42B on all 8 MI355X (TP8/EP8, DFlash2 speculative decoding) from the uTLX environment,
# in one of two kernel configurations, with the admin key and profiler directory needed for tracing.
#
#   ./serve.sh baseline|tlx [VAR=VALUE ...] [extra sglang serve args]
#
#   baseline   no TLX anywhere: FlyDSL MoE and attention, aiter all-reduce, Triton split-K loop
#   tlx        every TLX path: MoE, GEMM, split-K loop, boundary norm, router GEMM, all-reduce,
#              sequence-parallel collectives, full-layer prefill (extend) and verify attention
#
# Leading VAR=VALUE arguments override one flag of the mode, e.g.  ./serve.sh tlx SGLANG_USE_TLX_ALLREDUCE=0
# Other arguments go to sglang serve, e.g.  ./serve.sh tlx --context-length 65536
# Runs in the foreground (Ctrl-C, or ./stop_server.sh from another terminal). Output is also logged to
# $PROF_DIR/logs/. See env.sh for MUSE_ROOT, BUNDLE, PROF_DIR, PORT, KEY_FILE.
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

MODE="${1:-}"
case $MODE in
  baseline)
    FLAGS=(
      MUSE_MOE_BACKEND=flydsl
      SGLANG_USE_TLX_GEMM=0
      SGLANG_USE_TLX_SPLITK_LOOP=0
      SGLANG_USE_TLX_ALLREDUCE=0
      SGLANG_USE_TLX_SP_COLLECTIVES=0
      SGLANG_USE_TLX_BOUNDARY_NORM=0
      SGLANG_USE_TLX_ROUTER_GEMM=0
      SGLANG_ROCM_MUSE_EXTEND_TLX=0
      SGLANG_ROCM_MUSE_VERIFY_TLX=0
    ) ;;
  tlx)
    FLAGS=(
      MUSE_MOE_BACKEND=tlx
      SGLANG_USE_TLX_GEMM=1
      SGLANG_USE_TLX_SPLITK_LOOP=1
      SGLANG_USE_TLX_SP_COLLECTIVES=1
      SGLANG_ROCM_MUSE_EXTEND_TLX=1
      SGLANG_ROCM_MUSE_VERIFY_TLX=1
      SGLANG_USE_TLX_ALLREDUCE=1
      SGLANG_USE_TLX_BOUNDARY_NORM=1
      SGLANG_USE_TLX_ROUTER_GEMM=1
    ) ;;
  *)
    awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0" >&2
    exit 2 ;;
esac
shift
while [[ ${1:-} =~ ^[A-Z_][A-Z0-9_]*= ]]; do FLAGS+=("$1"); shift; done

if [[ ! -x $BUNDLE/serve-sglang-utlx39.sh || ! -x $PY ]]; then
  echo "error: no serving tree at $BUNDLE; build it with setup/reproduce-env.sh (or set MUSE_ROOT/BUNDLE)" >&2
  exit 1
fi
if c -o /dev/null --max-time 3 "$BASE_URL/health"; then
  echo "error: something already answers on port $PORT; stop it first (./stop_server.sh)" >&2
  exit 1
fi
# The server takes ~287 GB on every GPU; another job on any GPU makes startup fail or skews every all-reduce.
busy=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ {gb = $NF / 1e9; if (gb > 8) printf " %s=%.0fGB", $1, gb}')
if [[ -n $busy ]]; then
  echo "warning: GPUs already in use:$busy (rocm-smi --showpids shows by whom)" >&2
fi

for kv in "${FLAGS[@]}"; do export "${kv?}"; done
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-$(openssl rand -hex 16)}"
(umask 077 && printf '%s\n' "$SGLANG_ADMIN_API_KEY" > "$KEY_FILE")
# expandable_segments breaks aiter's custom all-reduce (hipIpcGetMemHandle).
unset PYTORCH_CUDA_ALLOC_CONF
mkdir -p "$PROF_DIR/logs"
export SGLANG_TORCH_PROFILER_DIR="$PROF_DIR"
LOG="$PROF_DIR/logs/server-$MODE-$(date +%m%d-%H%M%S).log"

echo "mode $MODE: ${FLAGS[*]}"
for v in SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK SGLANG_DEBUG_SPLITK_SHADOW SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE; do
  [[ -n ${!v:-} ]] && echo "also set in your shell: $v=${!v}"
done
echo "admin key -> $KEY_FILE; profiler dir $PROF_DIR; log $LOG"

cd "$BUNDLE"
exec > >(tee -a "$LOG") 2>&1
exec ./serve-sglang-utlx39.sh --mem-fraction-static 0.88 --watchdog-timeout 3600 \
  --admin-api-key "$SGLANG_ADMIN_API_KEY" "$@"
