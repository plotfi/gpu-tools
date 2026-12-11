#!/usr/bin/env bash
# A/B of SGLANG_USE_TLX_SPLITK_LOOP with rocprofv3 instead of the torch profiler: do the multi-second collective stalls
# follow the TLX loop under another tracer?
#
# The server runs under rocprofv3 --selected-regions (rp_nopreload.sh: no LD_PRELOAD, else rocprofiler-sdk's libLLVM
# breaks libtriton). Every Python process loads rocprof/rpctl/sitecustomize.py, whose thread resumes / pauses
# collection when $CTL holds 1 / 0 and on "x" calls exit(0) so each process writes its trace (SIGTERM loses it).
# (rocprofv3 --attach does not work with this torch: libtorch links rocprofiler-sdk, so the attach thread never starts.)
#
# Per config: start the server, warm up, REQS traced Shahnameh requests (prefix cache flushed; collection on only
# during the request, monotonic ns bounds in $LOG/$run.windows), UNTRACED requests with collection paused, then "x".
#   ./tlx_ports/rp_region_ab.sh [configs...]      default: tlx triton      env: REQS=2 UNTRACED=1 TRACE="..."
set -uo pipefail
KIT=/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-tracing-kit
source "$KIT/env.sh"
source "$BUNDLE/sglang-utlx39-venv/bin/activate"
HERE="$(cd "$(dirname "$0")" && pwd)"
TAG=${TAG:-$(date +%m%d-%H%M)}
LOG="$PROF_DIR/rp_region_$TAG"
mkdir -p "$LOG"
CONFIGS=("$@")
[[ ${#CONFIGS[@]} -gt 0 ]] || CONFIGS=(tlx triton)
PROMPT="$KIT/prompts/shahnameh_full.json"
REQS=${REQS:-2}
UNTRACED=${UNTRACED:-1}
read -r -a TRACE <<< "${TRACE:---kernel-trace --hip-runtime-trace --kfd-trace --memory-copy-trace}"
CTL="$LOG/.ctl"
export RPCTL_FILE="$CTL" PYTHONPATH="$HERE/rocprof/rpctl${PYTHONPATH:+:$PYTHONPATH}"
export RPCTL_ROCTX="$BUNDLE/sglang-utlx39-venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk-roctx.so.1"
mono() { python3 -c 'import time; print(time.monotonic_ns())'; }

request() {  # request OUT_JSON -> prints "Xs completion N"
  local t0 t1
  t0=$(date +%s.%N)
  c "$BASE_URL/v1/chat/completions" -H 'Content-Type: application/json' -d @"$PROMPT" -o "$1"
  t1=$(date +%s.%N)
  python3 - "$1" "$t0" "$t1" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1])); u = r.get("usage", {})
print(f"{float(sys.argv[3]) - float(sys.argv[2]):.1f} s, completion {u.get('completion_tokens')}")
EOF
}

i=0
for cfg in "${CONFIGS[@]}"; do
  i=$((i + 1))
  case $cfg in
    tlx) loop=1 ;;
    triton) loop=0 ;;
    *) echo "unknown config $cfg"; continue ;;
  esac
  run="${i}_$cfg"
  out="$LOG/$run"
  echo 0 > "$CTL"
  echo "=== $run (SGLANG_USE_TLX_SPLITK_LOOP=$loop) $(date +%T)"
  # start_server.sh's `cd $BUNDLE && exec serve...` runs under rocprofv3; all children inherit the tool env.
  (cd "$BUNDLE" && SGLANG_USE_TLX_SPLITK_LOOP=$loop nohup setsid "$HERE/rp_nopreload.sh" --selected-regions \
    "${TRACE[@]}" -f csv -d "$out" -o "%pid%" -- "$KIT/start_server.sh" > "$out.server.log" 2>&1 < /dev/null &)
  sleep 30
  until [[ $(c -o /dev/null -w '%{http_code}' --max-time 5 "$BASE_URL/health") == 200 ]]; do
    pgrep -u "$USER" -x sglang > /dev/null || { echo "server died, see $out.server.log"; continue 2; }
    sleep 10
  done
  echo "server up $(date +%T); warm-up: $(request "$out.warmup.json")"
  KEY=$(cat "$KEY_FILE")
  for r in $(seq "$REQS"); do
    c -X POST "$BASE_URL/flush_cache" -H "Authorization: Bearer $KEY" > /dev/null
    echo 1 > "$CTL"; sleep 1
    t0=$(mono)
    res=$(request "$out.req$r.json")
    t1=$(mono)
    sleep 1; echo 0 > "$CTL"
    echo "req$r $t0 $t1" >> "$out.windows"
    echo "req$r traced: $res"
  done
  for r in $(seq "$UNTRACED"); do
    c -X POST "$BASE_URL/flush_cache" -H "Authorization: Bearer $KEY" > /dev/null
    echo "untraced$r (tool loaded, paused): $(request "$out.untraced$r.json")"
  done
  # Freeze everything but the schedulers (else the server's parent-death handling kills the schedulers mid-write),
  # then let the schedulers exit(0) and write their traces.
  scheds=$(pgrep -u "$USER" '^sglang::schedul' | tr '\n' ' ')
  for p in $(pgrep -u "$USER" -x sglang) $(pgrep -u "$USER" '^sglang::' | grep -vxF -f <(tr ' ' '\n' <<< "$scheds" | grep .)); do
    kill -STOP "$p" 2> /dev/null
  done
  echo x > "$CTL"
  echo "writing traces $(date +%T) (schedulers: $scheds)"
  for _ in $(seq 120); do
    alive=0; for p in $scheds; do [[ -r /proc/$p/stat && $(awk '{print $3}' /proc/$p/stat) != Z ]] && alive=1; done
    [[ $alive == 0 ]] && break; sleep 5
  done
  for p in $(pgrep -u "$USER" -x sglang) $(pgrep -u "$USER" '^sglang::'); do kill -9 "$p" 2> /dev/null; done
  "$KIT/stop_server.sh" -y > /dev/null 2>&1
  echo "  $(ls "$out"/*kernel_trace.csv 2> /dev/null | wc -l) kernel traces, $(du -sh "$out" | cut -f1) $(date +%T)"
  sleep 20
done
echo "=== done: $LOG"
