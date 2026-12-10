#!/usr/bin/env bash
# Trace one Shahnameh request end to end on the running server (torch profiler, all 8 ranks), then analyze it.
#
#   ./trace_shahnameh.sh RUN_NAME [full|medium|small]      e.g. ./trace_shahnameh.sh tlx_1209
#
# Steps: wait for /health, warm up untraced (TLX kernels compile on first use of each shape), flush the prefix cache
# so the prefill really runs, profile exactly one request, wait for all 8 rank traces, run analyze.sh.
# Output: $PROF_DIR/shahnameh_<size>_<RUN_NAME>/ (+ .response.json). Env: WARMUP=0, ANALYZE=0.
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

RUN="${1:?usage: $0 RUN_NAME [full|medium|small]}"
SIZE="${2:-full}"
PROMPT="$HERE/prompts/shahnameh_$SIZE.json"
OUT="$PROF_DIR/shahnameh_${SIZE}_$RUN"
[[ -f $PROMPT ]] || { echo "error: no prompt $PROMPT" >&2; exit 1; }
[[ -e $OUT ]] && { echo "error: $OUT exists; pick a new RUN_NAME so traces don't mix" >&2; exit 1; }
AUTH="Authorization: Bearer $(admin_key)"

wait_healthy
if [[ ${WARMUP:-1} == 1 ]]; then
  echo "== warm-up request (untraced)"
  c "$BASE_URL/v1/chat/completions" -H 'Content-Type: application/json' -d @"$PROMPT" -o /dev/null
fi

echo "== flush prefix cache"
c -X POST "$BASE_URL/flush_cache" -H "$AUTH"; echo
mkdir -p "$OUT"
c "$BASE_URL/get_server_info" -o "$OUT.server_info.json" || true

echo "== profile one request -> $OUT"
reply=$(c -X POST "$BASE_URL/start_profile" -H "$AUTH" -H 'Content-Type: application/json' \
  -d "{\"output_dir\": \"$OUT\", \"activities\": [\"CPU\", \"GPU\"], \"record_shapes\": true}")
echo "$reply"
[[ $reply == Start\ profiling* ]] || { echo "error: start_profile failed (401/403 = wrong admin key)" >&2; exit 1; }
start=$(date +%s.%N)
c "$BASE_URL/v1/chat/completions" -H 'Content-Type: application/json' -d @"$PROMPT" -o "$OUT.response.json" || true
end=$(date +%s.%N)
c -X POST "$BASE_URL/stop_profile" -H "$AUTH"; echo
python3 - "$OUT.response.json" "$start" "$end" <<'EOF'
import json, sys
path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
r = json.load(open(path))
if "usage" not in r:
    sys.exit(f"request failed: {json.dumps(r)[:500]}")
u = r["usage"]
reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
print(f"request: {t1 - t0:.1f} s (traced), prompt {u['prompt_tokens']}, completion {u['completion_tokens']} "
      f"(reasoning {reasoning}) tokens")
print("answer starts:", (r["choices"][0]["message"].get("content") or "")[:300].replace("\n", " "))
EOF

echo "== waiting for 8 complete rank traces (export takes minutes)"
while :; do
  n=0
  for f in "$OUT"/*.trace.json.gz; do [[ -f $f ]] && gzip -t "$f" 2>/dev/null && n=$((n + 1)); done
  echo "  $n/8 valid"
  [[ $n -ge 8 ]] && break
  sleep 20
done

if [[ ${ANALYZE:-1} == 1 ]]; then
  "$HERE/analyze.sh" "$OUT"
fi
echo "done: $OUT"
