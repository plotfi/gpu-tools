#!/usr/bin/env bash
# Kernel inventory of a finished trace: one table per rank, the merge over all 8 ranks, and the collective stalls.
#
#   ./analyze.sh TRACE_DIR [--top N]
#
# Backends come from where each kernel is defined: kernels from SGLang's vendored fbtriton TLX ops
# (sglang/kernels/tlx_ops) are "tlx", or "tlx-comm" for its all-reduce / collectives; "triton?" is FlyDSL attention
# (muse_extend_fly, muse_verify_fly). Writes TRACE_DIR/per_rank/{inventory,kernels}-TP<r>.*, merged.txt,
# kernels-all-ranks.csv and stalls-TP0.txt. Rerunning overwrites per_rank/. If the server ran with
# SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE=1, $PROF_DIR/graph_capture_profile fills in graph-replayed launch sites.
set -euo pipefail
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"

OUT="${1:?usage: $0 TRACE_DIR [--top N]}"
TOP=60
[[ ${2:-} == --top ]] && TOP="${3:?}"
ls "$OUT"/*-TP-0-*.trace.json.gz > /dev/null || { echo "error: no rank traces in $OUT" >&2; exit 1; }

args=(--top "$TOP" --source-root "$BUNDLE/sglang-muse-utlx39/python" --source-root "$BUNDLE/aiter-utlx39")
if [[ -d $PROF_DIR/graph_capture_profile ]]; then
  args+=(--attribute-from "$PROF_DIR/graph_capture_profile")
fi

mkdir -p "$OUT/per_rank"
for r in 0 1 2 3 4 5 6 7; do
  "$PY" -P "$HERE/profiling/kernel_inventory.py" "$OUT" --rank "$r" "${args[@]}" \
    --csv "$OUT/per_rank/kernels-TP$r.csv" > "$OUT/per_rank/inventory-TP$r.txt" 2>/dev/null &
done
wait
"$PY" -P "$HERE/profiling/merge_ranks.py" "$OUT/per_rank" --top "$TOP" | tee "$OUT/per_rank/merged.txt"
# All-reduce time includes waiting for the slowest rank; this shows how much of "comm" is a few stalled calls.
echo
"$PY" -I "$HERE/profiling/collective_stalls.py" "$OUT" --rank 0 --stall-ms 20 | tee "$OUT/per_rank/stalls-TP0.txt" | head -25
