#!/usr/bin/env bash
# Greedy determinism control: two server instances (same code, --random-seed 1234), greedy pass twice on the first,
# once on the second.   ./determinism.sh OUT_DIR
set -uo pipefail
export HF_HUB_OFFLINE=1
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
OUT="$1"; mkdir -p "$OUT"
ALL="MUSE_MOE_BACKEND=tlx SGLANG_USE_TLX_GEMM=1 SGLANG_USE_TLX_SPLITK_LOOP=1 SGLANG_USE_TLX_SP_COLLECTIVES=1 SGLANG_ROCM_MUSE_EXTEND_TLX=1 SGLANG_ROCM_MUSE_VERIFY_TLX=1 SGLANG_USE_TLX_ALLREDUCE=1 SGLANG_USE_TLX_BOUNDARY_NORM=1 SGLANG_USE_TLX_ROUTER_GEMM=1 SGLANG_USE_TLX_SPEC_ACCEPT=1 SGLANG_USE_TLX_RMSNORM=1"
c() { curl --noproxy '*' -s "$@"; }
for inst in 1 2; do
  if c -o /dev/null --max-time 3 http://127.0.0.1:30000/health; then echo "port busy"; exit 1; fi
  # shellcheck disable=SC2086
  (unset PYTORCH_CUDA_ALLOC_CONF; cd "$B" && exec env $ALL setsid ./serve-sglang-utlx39.sh --watchdog-timeout 3600 --random-seed 1234 > "$OUT/server$inst.log" 2>&1) &
  SPID=$!; ok=0
  for _ in $(seq 1 720); do
    [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:30000/health) == 200 ]] && { ok=1; break; }
    kill -0 "$SPID" 2> /dev/null || break; sleep 5
  done
  if [[ $ok == 1 ]]; then
    for rep in $( [[ $inst == 1 ]] && echo "a b" || echo "a" ); do
      (cd "$B" && GREEDY_ONLY=1 sglang-utlx39-venv/bin/python -P "$HERE/client.py" "$OUT/inst${inst}_$rep.json") 2>&1 | grep -v -i "warn\|transformers" | tee "$OUT/inst${inst}_$rep.log"
    done
  else echo "server $inst failed"; tail -5 "$OUT/server$inst.log"; fi
  pkill -TERM -s "$SPID" 2> /dev/null
  for _ in $(seq 1 60); do pgrep -s "$SPID" > /dev/null || break; sleep 2; done
  pkill -KILL -s "$SPID" 2> /dev/null; sleep 20
done
echo "=== done $(date +%T)"
