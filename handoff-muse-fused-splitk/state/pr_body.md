## Motivation

On gfx950 (MI355X), ROCm Muse Spark runs two small-M projections as two launches each: `_dense_partial` writes FP32 split-K partials `[8, M, N]`, then a consumer epilogue sums them and does the row math. In a TP8 / DFlash2 decode profile `_dense_partial` is ~6% of GPU time and `_qkv_epilogue` / `_joint_epilogue` another ~3.2%; the epilogues are short, latency-bound launches.

- QKV + gate projection (1-32 rows, N 2304 at TP8) -> `_qkv_epilogue` (QK norm, RoPE, FP8 KV-cache write)
- joint `[pooler; router_hi; router_lo]` projection (8 and 16 rows, N 4608) -> `_joint_epilogue` (top-8 routing, RMSNorm / MXFP4 of the expert input)

Split-K itself is needed (N 2304 at BN 64 is 36 tiles for 256 CUs); the second launch and its partial round trip are not.

## Modifications

Each pair is now one launch. Every program computes one split-K partial and takes a per-tile ticket; the program that completes a tile sums the partials and runs that tile's epilogue. For the router/pooler, whose epilogue needs whole rows, the last tiles to finish run the row programs (routing 4 rows per program, one per wave; one pooled row per program); at most 20 programs wait, each after finishing its own tile.

- **Bitwise equal to the two-launch path.** The reference epilogues' FP32 summation orders (which follow from their one-wave layouts on gfx950: split sums, the QK-norm and RMSNorm sums of squares) are reproduced explicitly as chains of size-2 reductions, so they do not depend on the fused kernel's layouts.
- **Handoff without L2 maintenance.** Partials are stored write-through, each thread waits for its stores (`s_waitcnt vmcnt(0)`) before the barrier and a device-scope ticket atomic, and the finishing program reads with `.cv`. (An agent-scope `buffer_wbl2` per thread made the kernel 5x slower.)
- **Main loop is an A/B switch.** `SGLANG_USE_TLX_SPLITK_LOOP=1` (default) uses a TLX direct-to-LDS loop (`tlx.buffer_load_to_local`, async commit/wait groups, modeled on the vendored `tlx.ops` mm `_row_major_direct_kernel`); `=0` uses the Triton `tl.dot` loop. Same bits either way. Without TLX it falls back to Triton.
- `SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK=0` restores the two-launch path. The fused path is gated to gfx950 with >= 32 CUs.

Files: `kernels/ops/gemm/splitk_tile.py` (shared Triton loop, handoff, counters, switches), `kernels/ops/gemm/tlx_splitk.py` (TLX loop), `kernels/ops/attention/qkv_proj_qk_norm_rope_cache_fused.py`, `kernels/ops/moe/joint_router_pooler_topk_fused.py`, hooks in `qk_norm_rope_cache.py` / `router_pooler_topk.py`, two entries in `environ.py`.

## Accuracy Tests

`test/registered/kernels/ops/gemm/test_muse_spark_fused_splitk.py` (gfx950): Q, K, V, gate, both FP8 caches, routing scores/ids, expert input and its MXFP4 data/scales are **bitwise equal** to the two-launch path, for both main loops, at 1-32 rows (QKV, 16/2 and 32/4 heads, with and without the SWA slot mapping) and 1-16 rows (router/pooler, with and without MXFP4). Partials are pre-filled with NaN so an early cross-program read would poison the output. 84 passed on MI355X.

End-to-end greedy output check: pending (see below).

## Speed Tests and Profiling

Kernel A/B, MI355X, HIP graph replay, rotating 8 weight copies so the weight stream comes from HBM rather than the MALL (`python test/manual/kernels/bench_muse_spark_fused_splitk.py`):

| site | rows | two-launch | fused, Triton loop | fused, TLX loop | TLX / Triton |
|---|---|---|---|---|---|
| QKV | 1 | 12.18 us | 10.49 us | 11.03 us | 1.05 |
| QKV | 8 | 12.71 us | 10.87 us | 11.19 us | 1.03 |
| QKV | 16 | 13.18 us | 11.66 us | 11.86 us | 1.02 |
| QKV | 32 | 20.41 us | 12.94 us | 13.85 us | 1.07 |
| router/pooler | 8 | 21.22 us | 19.86 us | 21.90 us | 1.10 |
| router/pooler | 16 | 21.83 us | 21.03 us | 22.87 us | 1.09 |

The TLX loop trails the Triton loop: these GEMMs only stream weights (each byte used by <= 32 rows), and staging them through LDS costs a round trip that buys nothing. With the TLX default the router/pooler front is ~0.7-1 us slower than the two-launch path; QKV more than makes up for it per layer. The default is TLX because the intent is to make TLX the main kernel language for this model; the A/B switch and benchmark track the gap.

End-to-end (Muse Spark Open, TP8/EP8, DFlash2 with 8 draft tokens -- the cookbook's MI355X low-latency shape -- random-ids 2048 in / 512 out, concurrency 1/2/4): running, results to follow in a comment.

## Checklist

- [x] Format: `ruff format` / `ruff check` (v0.15.1) clean on the changed files. isort 7.0.0 was not run through pre-commit (it misclassifies `aiter` without it installed); import groups follow the existing files.
- [x] Unit tests: `test/registered/kernels/ops/gemm/test_muse_spark_fused_splitk.py`.
- [ ] Documentation: no user-facing change beyond the two env vars (documented in `environ.py`).
- [ ] Accuracy and speed benchmarks: kernel-level above; end-to-end pending.
- [x] Code style guidance.
