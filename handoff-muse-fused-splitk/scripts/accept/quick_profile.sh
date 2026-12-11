#!/usr/bin/env bash
# Start the all-TLX server with EXTRA env, profile ~30 decode steps of one short greedy request (CPU+GPU), stop.
#   ./quick_profile.sh OUT "EXTRA_ENV"   (SAMPLED=1: temperature 1, top_k 64; PREFILL_JSON=req.json: a long prefill first)
set -uo pipefail
export HF_HUB_OFFLINE=1
B=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
OUT="$1"; EXTRA="${2:-}"; mkdir -p "$OUT"
ALL="MUSE_MOE_BACKEND=tlx SGLANG_USE_TLX_GEMM=1 SGLANG_USE_TLX_SPLITK_LOOP=1 SGLANG_USE_TLX_SP_COLLECTIVES=1 SGLANG_ROCM_MUSE_EXTEND_TLX=1 SGLANG_ROCM_MUSE_VERIFY_TLX=1 SGLANG_USE_TLX_ALLREDUCE=1 SGLANG_USE_TLX_BOUNDARY_NORM=1 SGLANG_USE_TLX_ROUTER_GEMM=1 SGLANG_USE_TLX_SPEC_ACCEPT=1 SGLANG_USE_TLX_RMSNORM=1"
c() { curl --noproxy '*' -s "$@"; }
KEY=$(openssl rand -hex 16)
# shellcheck disable=SC2086
(unset PYTORCH_CUDA_ALLOC_CONF; cd "$B" && exec env $ALL $EXTRA SGLANG_TORCH_PROFILER_DIR="$OUT" setsid ./serve-sglang-utlx39.sh --watchdog-timeout 3600 --random-seed 1234 --admin-api-key "$KEY" ${SERVER_ARGS:-} > "$OUT/server.log" 2>&1) &
SPID=$!; ok=0
for _ in $(seq 1 720); do
  [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:30000/health) == 200 ]] && { ok=1; break; }
  kill -0 "$SPID" 2> /dev/null || break; sleep 5
done
if [[ $ok == 1 ]]; then
  SP='"temperature": 0'; [[ -n "${SAMPLED:-}" ]] && SP='"temperature": 1.0, "top_k": 64'
  REQ='{"text": "Explain how a transformer decoder layer works, step by step.", "sampling_params": {'"$SP"', "max_new_tokens": 300}}'
  c http://127.0.0.1:30000/generate -H 'Content-Type: application/json' -d "$REQ" > /dev/null   # warm-up
  c -X POST http://127.0.0.1:30000/start_profile -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "{\"output_dir\": \"$OUT/prof\", \"num_steps\": 30, \"activities\": [\"CPU\", \"GPU\"]}"; echo
  if [[ -n "${PREFILL_JSON:-}" ]]; then   # a long chat prompt (max_tokens 1) inside the profiled steps first
    c http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' -d @"$PREFILL_JSON" -o /dev/null
  fi
  c http://127.0.0.1:30000/generate -H 'Content-Type: application/json' -d "$REQ" > /dev/null
  for _ in $(seq 1 120); do f=("$OUT"/prof/*.trace.json.gz); [[ -e "${f[0]}" && ${#f[@]} -ge 8 ]] && gzip -t "${f[@]}" 2> /dev/null && break; sleep 5; done
  ls "$OUT"/prof | wc -l
else echo "server failed"; tail -5 "$OUT/server.log"; fi
pkill -TERM -s "$SPID" 2> /dev/null
for _ in $(seq 1 60); do pgrep -s "$SPID" > /dev/null || break; sleep 2; done
pkill -KILL -s "$SPID" 2> /dev/null
echo "=== done $(date +%T)"
