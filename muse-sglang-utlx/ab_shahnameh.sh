#!/usr/bin/env bash
# Unattended A/B: for each mode in turn, start the server, benchmark the Shahnameh prompt (and optionally trace one
# request), then stop that server. Alternate modes to average out the host's run-to-run drift.
#
#   ./ab_shahnameh.sh [MODE ...]          default: baseline tlx baseline tlx      (MODE: baseline | tlx)
#
# Env: N=3 timed requests per server, SIZE=full, TRACE=0 (1: also trace one request per server and analyze it).
# Needs all 8 GPUs and refuses to start if anything answers on $PORT. It stops only the servers it started.
# Results: $PROF_DIR/ab_<tag>/ (server, bench and trace logs) and $PROF_DIR/bench/shahnameh_<size>.jsonl, where every
# server of one mode in this A/B shares the label <mode>_<tag>, so the summary at the end pools them per mode.
set -uo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

MODES=("$@")
[[ ${#MODES[@]} -gt 0 ]] || MODES=(baseline tlx baseline tlx)
N="${N:-3}"
SIZE="${SIZE:-full}"
TAG=$(date +%m%d-%H%M)
LOG="$PROF_DIR/ab_$TAG"
if c -o /dev/null --max-time 3 "$BASE_URL/health"; then
  echo "error: a server already answers on port $PORT; this script starts its own" >&2
  exit 1
fi
mkdir -p "$LOG"

server=""
cleanup() { [[ -n $server ]] && kill -- -"$server" 2>/dev/null; }
trap cleanup EXIT

i=0
for mode in "${MODES[@]}"; do
  i=$((i + 1))
  [[ $mode == baseline || $mode == tlx ]] || { echo "unknown mode $mode"; continue; }
  label="${mode}_${TAG}_$i"
  echo "=== $label: starting server $(date +%T)"
  setsid "$HERE/serve.sh" "$mode" > "$LOG/$label.server.log" 2>&1 &
  server=$!
  for _ in $(seq 720); do  # up to 2 h for load + graph capture
    [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 "$BASE_URL/health") == 200 ]] && break
    kill -0 "$server" 2>/dev/null || break
    sleep 10
  done
  if [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 "$BASE_URL/health") != 200 ]]; then
    echo "$label: server did not come up; see $LOG/$label.server.log"
  else
    echo "$label: healthy $(date +%T)"
    if [[ ${TRACE:-0} == 1 ]]; then
      ANALYZE=1 "$HERE/trace_shahnameh.sh" "$label" "$SIZE" > "$LOG/$label.trace.log" 2>&1
      grep -E '^request:' "$LOG/$label.trace.log"
    fi
    WARMUP=$([[ ${TRACE:-0} == 1 ]] && echo 0 || echo 1) "$HERE/bench_shahnameh.sh" "${mode}_$TAG" "$N" "$SIZE" \
      > "$LOG/$label.bench.log" 2>&1
    grep -E '^(run|median)' "$LOG/$label.bench.log"
  fi
  kill -- -"$server" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$server" 2>/dev/null || break; sleep 2; done
  kill -9 -- -"$server" 2>/dev/null
  server=""
  # Wait until the GPUs are released (the next server's memory check fails otherwise).
  for _ in $(seq 60); do
    used=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ {if ($NF / 1e9 > 8) n++} END {print n + 0}')
    [[ $used == 0 ]] && break
    sleep 5
  done
done
echo "=== done: $LOG"
summary=(python3 -I "$HERE/bench_summary.py" "$PROF_DIR/bench/shahnameh_$SIZE.jsonl")
for m in $(printf '%s\n' "${MODES[@]}" | awk '!seen[$0]++'); do summary+=(--label "${m}_$TAG"); done
"${summary[@]}"
