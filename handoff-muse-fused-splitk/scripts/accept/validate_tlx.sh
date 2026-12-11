#!/usr/bin/env bash
# Start the all-TLX TP8 server, run client.py (greedy + sampled + Shahnameh small/medium), profile ~40 decode steps of
# one request (GPU only), stop the server.   ./validate_tlx.sh OUT_DIR
set -uo pipefail
export HF_HUB_OFFLINE=1
HERE="$(cd "$(dirname "$0")" && pwd)"
B=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
P=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-tracing-kit/prompts
OUT="$1"; mkdir -p "$OUT"
ALL="MUSE_MOE_BACKEND=tlx SGLANG_USE_TLX_GEMM=1 SGLANG_USE_TLX_SPLITK_LOOP=1 SGLANG_USE_TLX_SP_COLLECTIVES=1 SGLANG_ROCM_MUSE_EXTEND_TLX=1 SGLANG_ROCM_MUSE_VERIFY_TLX=1 SGLANG_USE_TLX_ALLREDUCE=1 SGLANG_USE_TLX_BOUNDARY_NORM=1 SGLANG_USE_TLX_ROUTER_GEMM=1 SGLANG_USE_TLX_SPEC_ACCEPT=1 SGLANG_USE_TLX_RMSNORM=1"
c() { curl --noproxy '*' -s "$@"; }
if c -o /dev/null --max-time 3 http://127.0.0.1:30000/health; then echo "port 30000 busy"; exit 1; fi
KEY=$(openssl rand -hex 16)
# shellcheck disable=SC2086
(unset PYTORCH_CUDA_ALLOC_CONF; cd "$B" && exec env $ALL SGLANG_TORCH_PROFILER_DIR="$OUT" setsid ./serve-sglang-utlx39.sh --watchdog-timeout 3600 --admin-api-key "$KEY" > "$OUT/server.log" 2>&1) &
SPID=$!
ok=0
for _ in $(seq 1 720); do
  [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:30000/health) == 200 ]] && { ok=1; break; }
  kill -0 "$SPID" 2> /dev/null || break
  sleep 5
done
if [[ $ok == 1 ]]; then
  echo "healthy at $(date +%T)"
  (cd "$B" && sglang-utlx39-venv/bin/python -P "$HERE/client.py" "$OUT/client.json" --long "$P/shahnameh_small.json" "$P/shahnameh_medium.json") 2>&1 | grep -v -i "warn\|transformers" | tee "$OUT/client.log"
  c -X POST http://127.0.0.1:30000/start_profile -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "{\"output_dir\": \"$OUT/prof\", \"num_steps\": 40, \"activities\": [\"GPU\"]}"; echo
  c http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
    -d '{"text": "Explain how a transformer decoder layer works, step by step.", "sampling_params": {"temperature": 0, "max_new_tokens": 400}}' > /dev/null
  for _ in $(seq 1 120); do f=("$OUT"/prof/*.trace.json.gz); [[ -e "${f[0]}" && ${#f[@]} -ge 8 ]] && gzip -t "${f[@]}" 2> /dev/null && break; sleep 5; done
  ls "$OUT"/prof | head -3
else
  echo "server failed"; tail -20 "$OUT/server.log"
fi
pkill -TERM -s "$SPID" 2> /dev/null
for _ in $(seq 1 60); do pgrep -s "$SPID" > /dev/null || break; sleep 2; done
pkill -KILL -s "$SPID" 2> /dev/null
echo "=== done $(date +%T)"
