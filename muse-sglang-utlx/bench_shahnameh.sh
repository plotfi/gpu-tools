#!/usr/bin/env bash
# Benchmark the running server on the Shahnameh prompt, without the profiler: one warm-up, then N timed streaming
# requests (prefix cache flushed before each), reporting TTFT, decode tok/s and total time.
#
#   ./bench_shahnameh.sh LABEL [N] [full|medium|small]      e.g. ./bench_shahnameh.sh tlx 5
#
# Appends one JSON line per request to $PROF_DIR/bench/shahnameh_<size>.jsonl (label, times, tokens), so runs of
# different servers (baseline vs tlx) collect in one file; the per-run log goes next to it. Env: WARMUP (default 1).
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

LABEL="${1:?usage: $0 LABEL [N] [full|medium|small]}"
N="${2:-3}"
SIZE="${3:-full}"
PROMPT="$HERE/prompts/shahnameh_$SIZE.json"
[[ -f $PROMPT ]] || { echo "error: no prompt $PROMPT" >&2; exit 1; }
admin_key > /dev/null
mkdir -p "$PROF_DIR/bench"
OUT="$PROF_DIR/bench/shahnameh_$SIZE.jsonl"
LOG="$PROF_DIR/bench/shahnameh_${SIZE}_${LABEL}_$(date +%m%d-%H%M%S).log"

wait_healthy
# Hand the key over through a private file rather than the command line.
tmpkey=$(mktemp)
trap 'rm -f "$tmpkey"' EXIT
admin_key > "$tmpkey"
python3 -I "$HERE/bench_shahnameh.py" --url "$BASE_URL" --prompt "$PROMPT" --key-file "$tmpkey" \
  -n "$N" --warmup "${WARMUP:-1}" --label "$LABEL" --out "$OUT" | tee "$LOG"
echo "results appended to $OUT; summary: ./bench_summary.py $OUT"
