#!/usr/bin/env bash
# End-to-end A/B of the fused split-K projections on Muse Spark Open (serve-sglang-utlx39.sh: TP8/EP8, DFlash2 with
# 8 draft tokens, the cookbook's MI355X low-latency shape). For each config: start the server, check greedy output,
# benchmark concurrency 1 / 2 / 4 (verify batches of 8 / 16 / 32 rows), stop the server.
#   ./tlx_ports/e2e_ab.sh [out_dir] [configs...]     configs: baseline triton tlx (default: all three)
set -uo pipefail

BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/muse-e2e-ab/run-$(date +%m%d-%H%M)}"
shift || true
CONFIGS=("${@:-baseline triton tlx}")
read -r -a CONFIGS <<< "${CONFIGS[*]}"
PORT=30000
mkdir -p "$OUT"
source "$BUNDLE/sglang-utlx39-venv/bin/activate"
export HF_HUB_OFFLINE=1

config_env() {
  case "$1" in
    baseline) echo "SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK=0 SGLANG_USE_TLX_SPLITK_LOOP=0" ;;
    triton) echo "SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK=1 SGLANG_USE_TLX_SPLITK_LOOP=0" ;;
    tlx) echo "SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK=1 SGLANG_USE_TLX_SPLITK_LOOP=1" ;;
  esac
}

wait_healthy() {
  for _ in $(seq 1 720); do  # up to 60 min
    curl -sf "localhost:$PORT/health" > /dev/null && return 0
    kill -0 "$SERVER" 2> /dev/null || return 1
    sleep 5
  done
  return 1
}

for cfg in "${CONFIGS[@]}"; do
  echo "=== $cfg: $(config_env "$cfg")"
  # shellcheck disable=SC2046
  env $(config_env "$cfg") setsid "$BUNDLE/serve-sglang-utlx39.sh" --watchdog-timeout 3600 > "$OUT/$cfg.server.log" 2>&1 &
  SERVER=$!
  if ! wait_healthy; then
    echo "$cfg: server did not become healthy; see $OUT/$cfg.server.log"
    kill -- -"$SERVER" 2> /dev/null; sleep 30; continue
  fi
  echo "$cfg: healthy at $(date +%T)"
  curl -s "localhost:$PORT/generate" -H 'Content-Type: application/json' -d '{"text": "Explain how a transformer decoder layer works, step by step.", "sampling_params": {"temperature": 0, "max_new_tokens": 256}}' > "$OUT/$cfg.greedy.json"
  for c in 1 2 4; do
    python -P -m sglang.benchmark.serving --backend sglang --port "$PORT" --dataset-name random-ids \
      --random-input-len 2048 --random-output-len 512 --random-range-ratio 1.0 --num-prompts $((8 * c)) \
      --max-concurrency "$c" --seed 1 --warmup-requests 2 --disable-tqdm \
      --output-file "$OUT/$cfg.c$c.jsonl" > "$OUT/$cfg.c$c.log" 2>&1
    echo "$cfg c=$c: $(grep -E 'Output token throughput|Median TPOT|Median ITL|Accept length' "$OUT/$cfg.c$c.log" | tr -s ' ' | paste -sd ';')"
  done
  if [[ "$cfg" == tlx ]]; then  # confirm the fused kernels run: a short torch-profiler window on every rank
    python -P -m sglang.benchmark.serving --backend sglang --port "$PORT" --dataset-name random-ids \
      --random-input-len 2048 --random-output-len 512 --num-prompts 8 --max-concurrency 1 --seed 2 --disable-tqdm \
      > /dev/null 2>&1 &
    BENCH=$!
    sleep 20
    curl -s "localhost:$PORT/start_profile" -H 'Content-Type: application/json' \
      -d "{\"output_dir\":\"$OUT/prof\",\"num_steps\":3,\"activities\":[\"GPU\"],\"record_shapes\":false}"
    wait "$BENCH"
    for _ in $(seq 1 120); do
      files=("$OUT"/prof/*.trace.json.gz)
      [[ -e "${files[0]}" && ${#files[@]} -ge 8 ]] && gzip -t "${files[@]}" 2> /dev/null && break
      sleep 5
    done
  fi
  kill -- -"$SERVER" 2> /dev/null
  for _ in $(seq 1 60); do curl -sf "localhost:$PORT/health" > /dev/null || break; sleep 2; done
  sleep 30  # let the ranks release the GPUs
done
echo "=== done: $OUT"
