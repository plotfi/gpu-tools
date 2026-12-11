#!/usr/bin/env bash
# Alternating A/B of SGLANG_USE_TLX_SPLITK_LOOP on the Shahnameh trace workload: does the TLX main loop of the fused
# split-K kernels cause the multi-second collective stalls? Per run: start the server (muse-tracing-kit), profile one
# request (trace_shahnameh.sh), time 3 more unprofiled requests (prefix cache flushed before each), stop the server,
# then the kernel inventory and stall statistics.
#   ./tlx_ports/ab_stalls.sh [configs...]      default: tlx triton tlx triton
set -uo pipefail
KIT=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-tracing-kit
source "$KIT/env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
TAG=$(date +%m%d-%H%M)
LOG="$PROF_DIR/ab_stalls_$TAG"
mkdir -p "$LOG"
CONFIGS=("$@")
[[ ${#CONFIGS[@]} -gt 0 ]] || CONFIGS=(tlx triton tlx triton)
PROMPT="$KIT/prompts/shahnameh_full.json"

i=0
for cfg in "${CONFIGS[@]}"; do
  i=$((i + 1))
  case $cfg in
    tlx) loop=1 ;;
    triton) loop=0 ;;
    *) echo "unknown config $cfg"; continue ;;
  esac
  run="ab${TAG}_${i}_$cfg"
  echo "=== $run (SGLANG_USE_TLX_SPLITK_LOOP=$loop) $(date +%T)"
  SGLANG_USE_TLX_SPLITK_LOOP=$loop setsid "$KIT/start_server.sh" > "$LOG/$run.server.log" 2>&1 &
  server=$!
  ANALYZE=0 timeout 5400 "$KIT/trace_shahnameh.sh" "$run" full > "$LOG/$run.trace.log" 2>&1
  echo "trace: $(grep -E '^request:' "$LOG/$run.trace.log")"
  KEY=$(cat "$KEY_FILE")
  for r in 1 2 3; do
    c -X POST "$BASE_URL/flush_cache" -H "Authorization: Bearer $KEY" > /dev/null
    t0=$(date +%s.%N)
    c "$BASE_URL/v1/chat/completions" -H 'Content-Type: application/json' -d @"$PROMPT" -o "$LOG/$run.untraced$r.json"
    t1=$(date +%s.%N)
    python3 - "$LOG/$run.untraced$r.json" "$t0" "$t1" <<'EOF' | tee -a "$LOG/$run.untraced.txt"
import json, sys
r = json.load(open(sys.argv[1])); u = r.get("usage", {})
print(f"untraced: {float(sys.argv[3]) - float(sys.argv[2]):.1f} s, completion {u.get('completion_tokens')}, "
      f"reasoning {(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}")
EOF
  done
  "$KIT/stop_server.sh" -y > /dev/null 2>&1
  kill -- -"$server" 2> /dev/null
  sleep 20
  "$KIT/analyze.sh" "$PROF_DIR/shahnameh_full_$run" > "$LOG/$run.analyze.log" 2>&1
  python3 "$HERE/stall_stats.py" "$PROF_DIR/shahnameh_full_$run" | tee "$LOG/$run.stalls.txt"
done
echo "=== done: $LOG"
