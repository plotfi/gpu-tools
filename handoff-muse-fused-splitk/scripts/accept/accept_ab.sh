#!/usr/bin/env bash
# Acceptance A/B: for each config, start the TP8 server (serve-sglang-utlx39.sh), run client.py (24 prompts greedy +
# 2x sampled, plus Shahnameh small/medium), stop the server. No profiler.
#   ./accept_ab.sh OUT_DIR config...     configs: see config_env
set -uo pipefail
export HF_HUB_OFFLINE=1
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
P=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-tracing-kit/prompts
OUT="$1"; shift
mkdir -p "$OUT"
BASE="MUSE_MOE_BACKEND=flydsl SGLANG_USE_TLX_GEMM=0 SGLANG_USE_TLX_SPLITK_LOOP=0 SGLANG_USE_TLX_BOUNDARY_NORM=0 SGLANG_USE_TLX_ROUTER_GEMM=0"
ALL="MUSE_MOE_BACKEND=tlx SGLANG_USE_TLX_GEMM=1 SGLANG_USE_TLX_SPLITK_LOOP=1 SGLANG_USE_TLX_SP_COLLECTIVES=1 SGLANG_ROCM_MUSE_EXTEND_TLX=1 SGLANG_ROCM_MUSE_VERIFY_TLX=1 SGLANG_USE_TLX_ALLREDUCE=1 SGLANG_USE_TLX_BOUNDARY_NORM=1 SGLANG_USE_TLX_ROUTER_GEMM=1 SGLANG_USE_TLX_SPEC_ACCEPT=1 SGLANG_USE_TLX_RMSNORM=1"
config_env() {
  case "$1" in
    baseline) echo "$BASE" ;;
    alltlx) echo "$ALL" ;;
    alltlx_flydslmoe) echo "$ALL MUSE_MOE_BACKEND=flydsl" ;;
    alltlx_nospec) echo "$ALL SGLANG_USE_TLX_SPEC_ACCEPT=0" ;;
    alltlx_noattn) echo "$ALL SGLANG_ROCM_MUSE_VERIFY_TLX=0 SGLANG_ROCM_MUSE_EXTEND_TLX=0" ;;
    alltlx_nogemm) echo "$ALL SGLANG_USE_TLX_GEMM=0 SGLANG_USE_TLX_ROUTER_GEMM=0 SGLANG_USE_TLX_BOUNDARY_NORM=0 SGLANG_USE_TLX_RMSNORM=0" ;;
    baseline_tlxmoe) echo "$BASE MUSE_MOE_BACKEND=tlx" ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
}
c() { curl --noproxy '*' -s "$@"; }
for cfg in "$@"; do
  env_s=$(config_env "$cfg") || exit 1
  if c -o /dev/null --max-time 3 http://127.0.0.1:30000/health; then echo "port 30000 busy; stop"; exit 1; fi
  echo "=== $cfg: $env_s  ($(date +%T))"
  # setsid in a background subshell execs in place (no job control), so $! is the server's session leader.
  # shellcheck disable=SC2086
  (unset PYTORCH_CUDA_ALLOC_CONF; cd "$B" && exec env $env_s setsid ./serve-sglang-utlx39.sh --watchdog-timeout 3600 > "$OUT/$cfg.server.log" 2>&1) &
  SPID=$!
  ok=0
  for _ in $(seq 1 720); do
    [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:30000/health) == 200 ]] && { ok=1; break; }
    kill -0 "$SPID" 2> /dev/null || break
    sleep 5
  done
  if [[ $ok == 1 ]]; then
    echo "$cfg: healthy at $(date +%T)"
    (cd "$B" && sglang-utlx39-venv/bin/python -P "$HERE/client.py" "$OUT/$cfg.json" --long "$P/shahnameh_small.json" "$P/shahnameh_medium.json") 2>&1 | grep -v -i warn | tee "$OUT/$cfg.client.log"
  else
    echo "$cfg: server failed; see $OUT/$cfg.server.log"; tail -5 "$OUT/$cfg.server.log"
  fi
  # Everything in the server's session (schedulers, detokenizer, compile workers), and nothing else.
  pkill -TERM -s "$SPID" 2> /dev/null
  for _ in $(seq 1 60); do pgrep -s "$SPID" > /dev/null || break; sleep 2; done
  pkill -KILL -s "$SPID" 2> /dev/null
  sleep 20
done
echo "=== done $OUT ($(date +%T))"
