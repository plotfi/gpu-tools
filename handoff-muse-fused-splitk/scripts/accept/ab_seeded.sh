#!/usr/bin/env bash
# Seeded A/B: for each "name|EXTRA_ENV|PYTHONPATH" config start a fresh all-TLX TP8 server (--random-seed 1234), run
# the greedy client (bitwise-comparable across configs), then time 3 prefills of the full Shahnameh prompt (183K
# tokens, max_new_tokens 1, prefix cache flushed before each). Stops the server.   ./ab_seeded.sh OUT "cfg" ...
# GREEDY_ONLY= (empty) also runs the sampled mode.
set -uo pipefail
export HF_HUB_OFFLINE=1
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
P=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-tracing-kit/prompts
OUT="$1"; shift; mkdir -p "$OUT"
ALL="MUSE_MOE_BACKEND=tlx SGLANG_USE_TLX_GEMM=1 SGLANG_USE_TLX_SPLITK_LOOP=1 SGLANG_USE_TLX_SP_COLLECTIVES=1 SGLANG_ROCM_MUSE_EXTEND_TLX=1 SGLANG_ROCM_MUSE_VERIFY_TLX=1 SGLANG_USE_TLX_ALLREDUCE=1 SGLANG_USE_TLX_BOUNDARY_NORM=1 SGLANG_USE_TLX_ROUTER_GEMM=1 SGLANG_USE_TLX_SPEC_ACCEPT=1 SGLANG_USE_TLX_RMSNORM=1"
c() { curl --noproxy '*' -s "$@"; }
KEY=$(openssl rand -hex 16)
for spec in "$@"; do
  IFS='|' read -r name extra pypath <<< "$spec"
  if c -o /dev/null --max-time 3 http://127.0.0.1:30000/health; then echo "port busy"; exit 1; fi
  echo "=== $name: extra='$extra' pythonpath='${pypath:-worktree}' ($(date +%T))"
  # shellcheck disable=SC2086
  (unset PYTORCH_CUDA_ALLOC_CONF; cd "$B" && exec env $ALL $extra ${pypath:+PYTHONPATH=$pypath} setsid ./serve-sglang-utlx39.sh \
     --watchdog-timeout 3600 --random-seed 1234 --admin-api-key "$KEY" > "$OUT/$name.server.log" 2>&1) &
  SPID=$!; ok=0
  for _ in $(seq 1 720); do
    [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:30000/health) == 200 ]] && { ok=1; break; }
    kill -0 "$SPID" 2> /dev/null || break; sleep 5
  done
  if [[ $ok == 1 ]]; then
    (cd "$B" && GREEDY_ONLY=${GREEDY_ONLY-1} sglang-utlx39-venv/bin/python -P "$HERE/client.py" "$OUT/$name.json") 2>&1 | grep -v -i "warn\|transformers" | tee "$OUT/$name.client.log"
    python3 - "$P/shahnameh_full.json" > "$OUT/prefill_req.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d["max_tokens"] = 1; print(json.dumps(d))
PY
    for rep in $(seq 1 "${PREFILL_REPS:-3}"); do
      c -X POST http://127.0.0.1:30000/flush_cache -H "Authorization: Bearer $KEY" > /dev/null
      t0=$(date +%s.%N); c http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d @"$OUT/prefill_req.json" -o /dev/null; t1=$(date +%s.%N)
      echo "$name prefill rep $rep: $(python3 -c "print(f'{$t1 - $t0:.3f}')") s" | tee -a "$OUT/$name.client.log"
    done
  else echo "$name: server failed"; tail -5 "$OUT/$name.server.log"; fi
  pkill -TERM -s "$SPID" 2> /dev/null
  for _ in $(seq 1 60); do pgrep -s "$SPID" > /dev/null || break; sleep 2; done
  pkill -KILL -s "$SPID" 2> /dev/null; sleep 20
done
echo "=== done $(date +%T)"
