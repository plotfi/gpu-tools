# Port everything to Triton / TLX: tracker (started 2026-12-11 01:00)

Goal: every kernel in the Muse Spark MI355X server is Triton or TLX, so the step can later be fused into one or a
few large TLX kernels. Work branch: `plotfi/muse-tlx-port-all` (local, not pushed), on top of the PR head
`0927955e11`. Reference trace: `muse-prof/shahnameh_full_run_full_90_TLX_2_explicit_full_rebase_plus_comments_perf_fix_extended`
(rank 0, one 183K-token prompt + 2000 output tokens, 714 verify steps). Analysis scripts: `/tmp/tlxan/`.

Validation method: fresh servers with `--random-seed 1234` give bitwise-identical greedy output (24/24 prompts,
`muse-prof/determinism_1211`); a second pass on the same server differs (prefix cache). So bitwise-neutral changes
are checked with `scripts/accept/ab_seeded.sh` (fresh server per config, same seed, greedy texts must match).

## Daytime session (2026-12-11 ~10:00-14:00): the last CK / aiter kernels, copies, pull bandwidth

Trigger: the user's full-flag profile `muse-prof/shahnameh_full_run_full_90_TLX_2_explicit_full_rebase_plus_comments_perf_fix_extended_overnight`
(no stalls: median step 14.87 ms vs 15.54 the night before; prefill 4.83 vs 4.98 s; vs the no-TLX baseline 1.18x per
decode step, 1.39x prefill, ~1.24x end to end). Commits on `plotfi/muse-tlx-port-all`, each A/B'd on fresh seeded
servers against the commit before (greedy 24/24 identical every time, `muse-prof/step1_1211`, `step2_1211`):

| Commit | Change | Measured |
|---|---|---|
| `130c41eb3b` | FP8 prefill GEMM below 1024 rows on tlx mm_fp8 (measured tile table; no CK left) | kernel 0.86x of CK summed over 44 row counts; prefill within noise |
| `a4a45b7f2f` | DFlash draft candidate gather on the TLX column gather (last aiter collective in decode) | 15.051 -> 14.986 ms/step median |
| `9387573c96` | Ulysses attention output written straight into the TLX all-to-all workspace | prefill 4.673 -> 4.661 s |
| `afd69f6307` | Q FP8 absmax without the zero fill (and without the single-address atomic) | prefill 4.661 -> 4.622 s |
| `3bafed5f60` | prefill router writes top-k into the TLX gather workspace | 4.622 -> 4.621 s (noise) |
| `d241ed46c9` | TLX pull: one peer per program from 1 MiB (228 -> 375-385 GB/s; beats RCCL / aiter) | 4.621 -> 4.563 s |
| `d62f7c5983` | 16-32 MB prefill gathers on the TLX pull (no aiter gather left in MoE / attention) | 4.563 -> 4.547 s |
| `a5cbe71ab8` | prefill DFlash fc slices on the TLX column gather (one peer per program; workspace sized for a chunk) | 4.545 -> 4.552 s (noise); 32 MB gather 561 vs 858 us |
| `24c0ae1019` | DFlash draft sampler TP greedy argmax: pack + one TLX gather + select (last aiter collective in decode) | pooled 15.183 -> 15.156 ms/step |

Full-flag profile after these (`muse-prof/qprof_c8_1211`): no CK, no RCCL, no aiter BF16 all-gather; the greedy sampler's aiter FP32 gather was then removed by `24c0ae1019`. Left on hipBLASLt: the last chunk's BF16 pooler / unpooler at 444 rows (~7 ms per prompt; FP8 only from 2048 rows there), the DFlash fc (decode, hipBLASLt wins; prefill 11 x 862 us), the draft KV projection in prefill (11 x 262 us), one split-K reduce in the draft graph.

Findings: the pull's 260 GB/s ceiling was the all-peers-per-lane access pattern, not the memory type (a coarse-grained
hipMalloc IPC buffer pulls at the same 228 GB/s, `tlx_ports/ag/bench_pull_coarse.py`); one peer per wave, as aiter's
allgather_vec splits its waves, gives 375-385 GB/s. Not done: the decode logits staging copy (verify defers that
gather while other gathers reuse the workspace); TP-sharded experts (the post-expert norm is per expert output, so it
would need a cross-rank reduction inside every expert). Expert-load imbalance (2.6 ms of every 14.9 ms decode step
spent waiting in the MoE all-reduce): about half is systematic per (layer, rank) in this trace (slowest-rank expert
GEMMs 7.13 ms/step vs 5.87 with per-layer average loads vs 4.41 mean), so a load-aware static expert placement is
the next large lever.

## Morning summary (2026-12-11 ~04:45)

19 checkpoint commits on `plotfi/muse-tlx-port-all` (local, not pushed), each behind its own env flag (or a pure copy
removal), each validated on fresh seeded servers (greedy texts + verify counts) and the kernels against references.
Headline vs the PR head: prefill -4.3%, decode -2.0% (greedy) / -4.6% (sampled) per verify step, +5.4% sampled tok/s.
What is left non-TLX/Triton in a decode step (<2% of GPU time): the [1024, 40960] DFlash fc (hipBLASLt wins), one
in-graph hipBLASLt split-K GEMM in the draft graph, the greedy draft-argmax fp32 aiter all-gather (9 us/step), ATen
glue in shared infra (CUDA-graph replay prep, overlap scheduler, sampler, the decoder-entry casts, logit scale) and
~20 small D2H result copies per step (scheduler). In prefill: the 32 MB attention-input gathers (aiter; push is
slower there), the CK FP8 GEMM tail below 1024 rows, and small staging copies. No RCCL anywhere.

## Headline (2026-12-11 04:00, `muse-prof/headline_1211`)

PR #55498 head `0927955e11` (+ the local spec-accept / TLX RMSNorm work, worktree `sglang-prhead-0927955`) against
the overnight branch with every flag on, fresh seeded servers, all-TLX base flags on both:

| Metric | PR head | Overnight | Change |
|---|---|---|---|
| Prefill, 183K tokens (reps 2-3) | 4.899 s | 4.689 s | -4.3% |
| Greedy, ms per verify step | 15.317 | 15.016 | -2.0% |
| Sampled (T=1, top-k 64), ms per verify step | 15.955 | 15.215 | -4.6% |
| Sampled tokens / s (concurrency 1) | 222.6 | 234.7 | +5.4% |
| Acceptance greedy / sampled | 3.811 / 3.552 | 3.747 / 3.572 | within noise |

Overnight flags: `SGLANG_USE_TLX_FP8_PREFILL_GEMM=1 SGLANG_ROCM_MUSE_EXTEND_TLX_SWA=1 SGLANG_ROCM_MUSE_TRITON_LMHEAD=1
SGLANG_USE_TRITON_SILU_AND_MUL=1 SGLANG_USE_TRITON_ADD_RMSNORM=1 SGLANG_USE_TLX_FUSED_O_PROJ=1
SGLANG_USE_TLX_DECODE_GATHERS=1 SGLANG_ROCM_MUSE_PEER_EMBEDDING=1 SGLANG_USE_TLX_SP_PUSH_ALL_GATHER=1`.

## Status

| Target | Rank-0 time / request | Plan | Status |
|---|---|---|---|
| DFLASH aux captures (ATen convert + cat) | ~25 ms | packer + BF16 stream output from the TLX boundary norm | **Done**, `6af00f65d2`; seeded greedy identical 24/24 vs no-aux (`muse-prof/seeded_1211`) |
| CK FP8 prefill GEMM | 490 ms (3 kernels) | vendor `tlx.ops.mm_fp8` (fbtriton #5472) | **Done**, `407fa65280`: vendored, `tl.dot_scaled` for `tlx.dot_scaled` (uTLX), numerics = CK to 1e-5; 2048-row shards 0.62-0.86x CK, 444-row tail 0.92-1.13x so TLX only from 1024 rows; flag `SGLANG_USE_TLX_FP8_PREFILL_GEMM` |
| hipBLASLt GEMMs | 156 ms decode (8/step) + 21 ms prefill | LM head (graph, 714x 84 us) and DFlash candidate head (714x 82 us) -> split-K Triton GEMV with gfx950 configs (0.83x / 0.82x at 8 rows, parity at 32-64); `_score_edges` einsum (2x/step) -> fused kernel with the Inductor kernels; draft fc [8,40960]x1024 stays (split-K 1.18x slower); [8,8192]x1280 kv proj 0.65x on split-K but ~3 us/step | **LM heads done**, `6ade2f8ba1` (`SGLANG_ROCM_MUSE_TRITON_LMHEAD`; profile: both heads on `_lmhead_partial` + `_lmhead_sum`); **einsum + Inductor done**, `2507c295d1` (bitwise vs the compiled `_score_edges`); draft fc and kv-proj GEMMs remain (~6 hipBLASLt launches/step) |
| aiter all-gather bf16, prefill | 260-290 ms (765 calls, ~1 per MoE layer per chunk, median 300 us) | the MXFP4 MoE input rows (8 MB/rank) above the 4 MB TLX pull threshold. Raising the pull threshold to 16 MB made prefill slower (4.719 -> 4.844 s): the pull tops out at ~260 GB/s inbound at any wave count. New TLX push all-gather (`tlx_push_all_gather`, writes into peers' uncached slots + fused copy-out): bitwise, 8 MB in 187 us (push alone 160 us, 391 GB/s) vs pull 257 us and RCCL 185 us | Wired (`SGLANG_USE_TLX_SP_PUSH_ALL_GATHER`), under prefill A/B (`muse-prof/seeded10_1211`) |
| aiter all-gather fp32, decode | 67 ms (2/step) | 808 KB/rank logits gather + Triton softcap: eager one is `LogitsProcessor.finish_deferred_gather` (sampled verify batches). A fused TLX pull+softcap (`tlx_ports/logits/`) is bitwise but 31 us vs 28 us for TLX pull + the existing softcap kernel at 8 rows (the pull is link-bound at ~22 us; the 256 barrier-limited single-wave programs make the tanh nearly serial); RCCL + softcap 44 us | **Done**, `6156150fe8` (`SGLANG_USE_TLX_DECODE_GATHERS`, own workspace, `_gather_vocab_shards` hook; profile shows it on `_pull_kernel`) |
| aiter all-gather bf16, decode | 14 ms + 6.8 ms permute copy | draft fc slices, 16 KB/rank (`dflash._project_target_hidden_tp`) | **Done**, `6156150fe8`: new TLX `all_gather_columns` pulls each peer's block into its column block (4.6 us vs 13.6 us RCCL + permute); same flag; seeded greedy 24/24 identical, 15.094 -> 15.029 ms/step |
| sgl-kernel `act_and_mul` | 16 ms (5/step) | Triton backend of SiluAndMul | **Done**, `947923e58e` (`SGLANG_USE_TRITON_SILU_AND_MUL`; BF16 bitwise vs sgl-kernel, 2.3 vs 2.7 us) |
| aiter `add_rmsnorm_quant` | 7 ms (2/step) | Triton residual-add RMSNorm | **Done**, `3ecbc958ca` (`SGLANG_USE_TRITON_ADD_RMSNORM`; residual bitwise, out 99.997-100%) |
| HIP runtime copyBuffer / fillBuffer | 117 + 7 ms | decode, per step: 3 input copies inside aiter's registered all-gather (gone with a TLX all-gather fed in place), 3 separate D2H result copies (`copy_to_cpu`, pack into one), 3 graph memcpy nodes, ~7 replay-prep copies/fills (`load_batch`, `fill_from`, `_init_replay_attn_metadata*`: one Triton pack kernel with the ATen replay prep), 2 in the DFlash worker step + 1 in `prepare_for_verify`. Prefill: TLX reduce-scatter staging copy 34 ms, `_pad_rows` 7.6 ms, sp_gather 7.3 ms | Attributed |
| RCCL | 20 ms (11 prefill all-reduces of [16384, 8192]) | the target's vocab-parallel embedding in the eager extend path | **Done**: `4f1118f67c` (reduce-scatter to the SP shard), `5cf95f634a` peer-mapped embedding tables (Triton peer loads, no collective; 138 vs 666 us per chunk; also replaces the decode embedding all-reduce: 15.160 -> 15.045 ms/step), `46b2bb4d56` the `VocabParallelEmbedding.peer_lookup` hook (draft-input embedding too). **No RCCL kernel left in the profile.** |
| Gluon SWA extend | 116 ms | `muse_extend_tlx` already supports `window`; route SWA layers | **Done**, `17f5ead310` (`SGLANG_ROCM_MUSE_EXTEND_TLX_SWA`): 0.77-0.81x Gluon, relL2 vs FP32 2.7e-2 vs 2.8e-2 |

| Fusion F1: o_proj + all-reduce + attention boundary | ~27 us/layer today (3 launches) | vendored `tlx.ops.mm_all_reduce_norm_residual_norm` (#5620) | Vendored `5ec601a2e0`: bitwise vs the chain on 8 ranks, 12.5 vs 14.4 us at 8 rows. **Wired** `845b546e35` (`SGLANG_USE_TLX_FUSED_O_PROJ`, FP8 copy for the joint router): 15.29 -> 15.07 ms per verify step, accept 3.81 vs 3.77 (noise), 18/24 greedy identical (different all-reduce order; rest diverge after a long prefix) (`muse-prof/seeded3_1211`) |

Prefill timing (183K tokens, TP8, 6 reps, flush between): 4.884 s current all-TLX -> 4.731 s with mm_fp8 + TLX SWA extend
+ Triton LM heads (`muse-prof/seeded2_1211`).

## Decode-step breakdown after the overnight commits (rank 0, `muse-prof/qprof_all_1211`, 30 sampled steps)

Durations capped at 5x each kernel's median (the profiler window's first collective absorbs ~2.8 s of rank skew), and
the short eager prefill's aiter `cross_device_reduce_2stage` (launch skew, see below) left out:

| Backend | Share of GPU time |
|---|---|
| TLX | 78% |
| Triton | 20% |
| ATen (replay prep, overlap scheduler, sampler glue) | 0.9% |
| HIP runtime copies / fills | 0.6% |
| hipBLASLt (DFlash context fc, 2 in-graph GEMMs) | 0.3% |
| aiter (fp32 greedy-argmax all-gather in the draft graph, 1/step 9 us) | <0.1% |
| RCCL | 0 |

Also done since: `ac9a7eaf7f` (Triton RMSNorm without residual, last aiter norm), `252284a32f` (DFlash KV projection on
the tuned Triton row-major GEMM), `01639df065` (DFlash fc writes into the gather workspace, one copy/step fewer),
`4f50ed05b3` (slot-indexed draft sampling params in one Triton launch instead of ~7 ATen in the draft graph,
`SGLANG_USE_TRITON_DRAFT_PARAMS`). Left on hipBLASLt by measurement: the [1024, 40960] context fc (row-major
Triton 28 us, TLX mm 75 us, hipBLASLt 20 us eager at 1-32 rows).

## Remaining ATen (rank 0, ~142 ms / request before the aux fusion)

Graph-replayed (no Python stack; attribute with a `SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE=1` start):
- index x2/step (7.1 ms), between the draft's grouped conv and later elementwise ops
- chain index -> compare_scalar(int) -> clamp -> masked_fill -> index, logical_or, int64 += (target graph, before
  SWA verify), uniform (draft sampling), FP32 mul after a hipBLASLt GEMM, BF16->FP32 convert between RMSNorms,
  direct copy after the fp32 all-gather (the logits permute) - each ~3 ms
Eager, per step:
- CUDA-graph replay prep (~25 ms): `aiter_backend._apply_cuda_graph_metadata` copy, 2 arange, int64 +=, SWA loc
  index (`translate_loc_from_full_to_swa`); `decode_cuda_graph_runner.load_batch` fill; 2 fill_ in
  `full_cuda_graph_backend.replay` -> one fused Triton replay-prep kernel
- DFLASH worker glue (~12 ms): fill_ + add in `forward_batch_generation`, add + int64->int32 in `_accept_block`
  -> fold into the Triton prepare_block / TLX selector kernels
- overlap scheduler (~12 ms): index / index_put in `_resolve_spec_extras`, `_stash`, `resolve_seq_lens_cpu`,
  `publish` -> one gather/scatter kernel
- copy after the draft fc all-gather (`dflash._project_target_hidden_tp`, 6.8 ms)
- SP-prefill aux cat (11 ms / request; the packer is only used unsharded)

## Inductor kernels (Triton generated by torch.compile, 10 ms)

`triton_poi_fused_cat_expand_index_mul_slice_unsqueeze_0`, `triton_poi_fused_index_1`,
`triton_poi_fused_add_permute_unsqueeze_view_2`: DFlash2 `CandidateSelector._score_edges` (`models/dflash.py`): id
cat + two codebook-row gathers + the unary-logit add around an einsum that runs on hipBLASLt (MT16x16x128, 2/step).
Plan: one hand-written Triton/TLX kernel (gathers, rank-r contraction, add), removing 3 Inductor + 2 hipBLASLt launches.

## Small items noted

- Short eager prefills are CPU-bound (a ~15-token prompt: 168 ms host time, its 62 o_proj all-reduces 1.5 ms each =
  launch skew between ranks, aiter `cross_device_reduce_2stage`); prefill CUDA graphs are disabled in this config.

- sgl-kernel `silu_and_mul` in the draft MLP (`SiluAndMul.forward_cuda`): add a Triton backend (parity, DSL only).
- draft `kv_proj_only` [8,8192]x1280 (`F.linear`): split-K GEMV 0.65x, ~3 us/step.
- RCCL all-reduce [16384, 8192] per prefill chunk (11/request, 1.6 ms each): `tensor_model_parallel_all_reduce`.
