# Muse Spark on MI355X: fusion opportunities and the road to a TLX megakernel (2026-12-11)

Data: rank 0 of `muse-prof/shahnameh_full_run_full_90_TLX_2_explicit_full_rebase_plus_comments_perf_fix_extended`
(all-TLX config, one 183K-token prompt, 2000 output tokens, 714 verify steps of 8 tokens), plus kernel microbenchmarks
from tonight. "Launch floor" below means the fixed cost of one kernel boundary: trivial 8-element kernels take
4.4-4.6 us each in graph replay, so a boundary costs about 4 us beyond the kernel's real work.

## 1. Where a decode step goes

| | per verify step |
|---|---|
| launches | 1,073 |
| compute (all kernels except collectives) | 11.70 ms |
| collectives, calls capped at 1 ms | 4.29 ms (TLX one-stage all-reduce 9 us p50, but 45 us mean wait after the MoE) |
| launches under 10 us | 664, together 3.71 ms |

62 decoder layers make ~900 of the launches; the rest (~170) run between forwards: the DFlash draft model, two LM-head
GEMVs, candidate top-k and selection, spec accept, CUDA-graph replay preparation and scheduler bookkeeping.

### One decoder layer today (full-attention layer; sliding layers swap the paged decode for `_swa_verify_partials`)

| # | kernel | DSL | p50 us | fusion target |
|---|---|---|---|---|
| 1 | `_qkv_fused_kernel` (split-K QKV + gate, QK norm, RoPE, FP8 KV write) | Triton + TLX loop | 12.1 | already fused |
| 2-3 | `_pa_decode_partition` + `_pa_decode_reduce` (or `_swa_verify_partials`) | TLX / Triton | 27.8 + 4.6 (7.2) | merge into one persistent attention launch |
| 4 | `_rms_norm_gate_fwd` / `_reduce_norm_gate` | Triton | 4.8 | into the attention merge (prototype `tlx_ports/attention/vfuse/`, bitwise merge) |
| 5 | `_register_kernel_impl` (o_proj) | TLX | 11.3 | `tlx.ops.mm_all_reduce_norm_residual_norm` |
| 6 | `_one_stage_kernel` (all-reduce) | TLX | 9.0 | same launch |
| 7 | `_fused_norm_residual_triton_kernel` (attention boundary) | Triton | 7.4 | same launch |
| 8 | `_joint_fused_kernel` (router + pooler + top-k, split-K) | Triton + TLX loop | 21.4 | #5620 puts the MoE routing in the same launch as 5-7 |
| 9 | `_align_kernel` | TLX | 4.6 | into the routing (`tlx.ops.moe_router_topk_align`) |
| 10-11 | `_moe_gemm_kernel` x2 (gate/up, down) | TLX | 32.2 avg | one MoE launch (`tlx.ops.tpmoe_mxfp4` design) |
| 12 | `_finalize_kernel` | TLX | 5.1 | same launch |
| 13 | `_one_stage_kernel` (all-reduce, waits 45 us on the slowest expert-parallel rank) | TLX | 9.0 + wait | same launch; expert-TP removes the wait |
| 14 | `_register_kernel_impl` (unpooler) + `_tlx_kernel` (FFN boundary) | TLX | 11.3 + 4.8 | `tpmoe_mxfp4` #5561 includes the FFN boundary |

## 2. Fusion opportunities, ranked by expected decode gain

Gains are per verify step at concurrency 1 (11.7 ms compute + 4.3 ms collectives). The building blocks column lists
code that already exists for gfx950.

| # | Fusion | Launches removed / step | Expected gain | Building blocks | Risk / notes |
|---|---|---|---|---|---|
| F1 | o_proj GEMM + all-reduce + attention boundary norm (+ MoE router), one persistent launch per layer | ~3 x 62 = 186 | ~0.7-0.9 ms (launch floor) plus one fewer HBM round trip of the hidden state | `tlx.ops.mm_all_reduce_norm_residual_norm` (fbtriton #5620, gfx950, "with the MoE routing in the same launch") | needs vendoring + the Muse residual-gate/boundary semantics; numerics within tolerance, not bitwise |
| F2 | Whole MoE block per layer: routing, align, gate/up, down, finalize, all-reduce, unpooler, FFN boundary | ~6 x 62 = 372 | launch floor ~1.5 ms; plus removing the expert-parallel skew wait (~0.8 ms measured) if experts move to tensor parallel | `tlx.ops.tpmoe_mxfp4` (#5560/#5561, gfx950, one persistent launch, FFN boundary included), `moe_finalize_sharded`, `moe_mxfp4_mids_all_gather` | `tpmoe_mxfp4` takes MXFP4 experts; the BF16 checkpoint needs a BF16 (or online-MXFP4) variant. Expert-TP changes the weight layout and the exchange pattern (all-gather of mids + finalize all-reduce instead of EP) |
| F3 | Attention: paged decode partition + reduce + output norm-gate in one launch; sliding verify + merge + norm-gate in one | ~2 x 62 = 124 | ~0.5 ms | `tlx.ops.paged_attn` decode (vendored), the norm-gate merge prototype; the partition kernel already writes split partials | needs a "return partials" or fused-epilogue option upstream (the vendored decode must stay identical to #51303) |
| F4 | LM head + candidate top-k: the target head GEMV, the draft candidate GEMV and their top-k as two fused GEMV+top-k launches | ~6 | ~0.1-0.2 ms (the GEMVs are bandwidth-bound at ~5 TB/s on hipBLASLt; a TLX GEMV with direct-to-LDS loads could reach 6-7 TB/s) | split-K Triton head `lmhead_splitk_fp32` (parity with hipBLASLt, gfx1250-gated today), `chunk_topk_tlx` | moves 118 ms/request off hipBLASLt |
| F5 | DFlash2 candidate selector: `_score_edges` (3 Inductor kernels + 2 hipBLASLt einsum GEMMs) + `_follow_maps` | ~5 | ~0.03 ms | none; small gathers + rank-r contraction, one Triton/TLX kernel | bitwise vs the compiled reference is achievable (fixed summation order) |
| F6 | CUDA-graph replay preparation: ~8 ATen launches (copy, arange x2, int64 +=, SWA location index, 3 fills) | ~8 | ~0.035 ms + host time | one Triton kernel | touches `aiter_backend._apply_cuda_graph_metadata`, the buffer registry and `full_cuda_graph_backend.replay` |
| F7 | DFlash worker + overlap-scheduler glue (fill/add/convert, index/index_put) | ~8 | ~0.035 ms | fold into `prepare_dflash_draft_block` (Triton) and the TLX selector | scheduler code, careful with overlap semantics |
| F8 | Spec accept: 3 TLX kernels (top-k, merge, epilogue) into one | 2 | ~0.01 ms | `selector_accept_tlx`, `topk_probs_tlx` | |
| F9 | DFLASH aux captures from the boundary kernel (done tonight, `6af00f65d2`) | 5.5 | ~0.03 ms | | |

Prefill (183K-token prompt in 12 chunks of 16K, sequence-parallel over 8 ranks):

| # | Fusion | Time today (rank 0 / request) | Expected gain | Building blocks |
|---|---|---|---|---|
| P1 | QKV FP8 GEMM + Ulysses all-to-all in one launch | CK QKV 270 ms + SP exchange | large: the exchange overlaps the GEMM | `tlx.ops.qkv_gemm_all_to_all` (fbtriton #5507, gfx950) |
| P2 | FP8 dense GEMMs on TLX (CK replacement) | 490 ms | ~130 ms (measured kernels: 0.62-0.86x CK at the 2048-row shards) | `tlx.ops.mm_fp8`, vendored tonight |
| P3 | SP all-gathers (16-32 MB per rank, 260 ms) fused into the consuming GEMM (each rank's GEMM pulls its peers' rows through IPC) | 260 ms | most of it, if the GEMM hides the pull | the TLX pull collectives (`tlx_collectives_pull`), `qkv_gemm_all_to_all` pattern |
| P4 | Sliding-window extend on TLX instead of Gluon | 116 ms | ~25 ms (0.77-0.81x) | `muse_extend_tlx` window path (done tonight, flag) |
| P5 | Row FP8 quantization into every producer (most are fused already) | `_quantize_rows` 12 ms | small | `fused_norm_residual fp8_out` |

## 3. How feasible is one big TLX megakernel?

**Coverage is not the problem.** Every kernel inside the 62-layer loop is already TLX or Triton (prefill: plus CK,
being replaced, and Gluon, replaced behind a flag tonight). The non-TLX launches left are between forwards: hipBLASLt
heads, aiter all-gathers, ATen glue, runtime copies.

**There is a working precedent, on NVIDIA.** fbtriton #5616 (`tlx.ops.muse_decode_layer`, sm100) runs one whole Muse
Spark decode layer of one TP4 rank as one persistent launch: qkv GEMM, head norm / RoPE / KV write, split-KV paged
attention and merge, output norm x gate, o_proj + all-reduce, boundary norms, pooler, router + top-8, NVFP4 experts,
finalize + all-reduce, unpooler, boundary norms. Measured on 4 x B200: 1.06-1.18x per layer over the best multi-kernel
TLX chain, and 1.5-13% lower decode TPOT in serving (concurrency 8 to 2). Its design choices are the template:
- stage handoff through per-tile flag words carrying a launch tag (no grid barriers; a consumer waits only for the
  tiles it reads); the tag comes from a device-side launch counter, so graph replays need no host action;
- cross-GPU exchanges as one-shot pushes into symmetric-memory planes with Lamport arrival words, two planes
  alternating by layer parity;
- expert tensor parallelism, so no rank waits for a busy expert-parallel peer;
- deadlines on every cross-CTA/cross-rank wait, with an error word, so a missing producer cannot hang the GPU;
- a frozen per-width stage plan (T = 1/2/4/8 rows).

**What it takes on MI355X with uTLX** (blocking items first):
1. **No warp specialization in uTLX on gfx950.** The sm100 kernel warp-specializes the expert phase (TMA producer,
   MMA warp, 8 compute warps). On gfx950 the equivalent is a stage plan of homogeneous CTAs with software pipelining
   inside each task (as `tpmoe_mxfp4` and `mm_all_reduce_norm_residual_norm` already do on gfx950). Feasible, but the
   per-stage efficiency must be shown stage by stage.
2. **Cross-CTA flag waits need volatile spin loops that survive compilation.** That works on uTLX 3.9.0.post8 or
   later (triton-ext #201) and is already gated in `tlx_runtime.volatile_spin_loops_kept()`.
3. **One register / LDS / occupancy configuration for every stage.** The heaviest stages today use 128-168 VGPRs at
   2-3 waves per SIMD and up to 160 KB of LDS; a megakernel has to pick one, so lighter stages lose occupancy.
4. **Expert parallelism.** The post-MoE all-reduce waits 45 us per layer on the slowest rank. A megakernel cannot
   remove that; moving experts to tensor parallel (as #5616 and `tpmoe_mxfp4` do) can, at the price of a new weight
   layout and an all-gather of the intermediates.
5. **The server stalls are orthogonal.** A rank whose GPU starves mid-graph (host blocked in graph submission) also
   stalls a megakernel; fewer launches per step reduce the exposure but do not remove the cause.

**Recommended path**, each step independently shippable and A/B-able:
1. Per-layer chain fusions with existing gfx950 `tlx.ops` (F1, F2 with a BF16 expert variant or MXFP4 experts, F3):
   from ~15 launches per layer to ~4. Expected 2-3 ms per step (15-20%), the bulk of the megakernel's benefit.
2. Between-forward fusions (F4-F8) and the remaining ATen/hipBLASLt ports: ~0.3-0.5 ms per step, and they remove
   every non-TLX kernel from the step.
3. One persistent launch per layer on gfx950, porting #5616's flag-word stage plan onto the gfx950 building blocks.
   Adds ~4 us x (4 - 1) x 62 = ~0.7 ms per step on top of step 1, plus overlap between stages.
4. A whole-forward kernel (all 62 layers) adds only ~62 launch boundaries (~0.25 ms) beyond step 3, at a large cost in
   compile time, code size and debuggability; not worth it before steps 1-3 are measured.

Prefill gains little from a megakernel (long, compute-bound kernels); its wins are the GEMM + communication fusions
P1-P3.

## 4. Status after the overnight run (2026-12-11, branch `plotfi/muse-tlx-port-all`)

| Item | Status | Measured |
|---|---|---|
| F1 (o_proj + all-reduce + boundary) | **done**, `845b546e35` (`SGLANG_USE_TLX_FUSED_O_PROJ`) | 15.29 -> 15.07 ms per verify step; one `_kernel` launch replaces aiter register + one-stage AR + Triton boundary per layer |
| F4 (LM heads on Triton) | GEMVs done, `6ade2f8ba1`; top-k fusion open | 0.83x / 0.82x hipBLASLt at 8 rows |
| F5 (`_score_edges`) | **done**, `2507c295d1` | bitwise, 5 launches -> 1 |
| F9 (aux captures) | **done**, `6af00f65d2` | |
| P2 (FP8 GEMMs on TLX) | **done** from 1024 rows, `407fa65280` | 0.62-0.86x CK |
| P3 (prefill SP all-gathers) | partly: TLX push all-gather for the 8 MB MoE rows at parity with aiter (`17c19851e8`); the 32 MB attention gathers stay on aiter | pull tops out at ~260 GB/s, push ~390 GB/s |
| P4 (SWA extend) | **done**, `17f5ead310` | 0.77-0.81x Gluon |
| Embedding collectives | **gone**: peer-mapped tables (`5cf95f634a`, `46b2bb4d56`), each rank reads its rows from the owner | no RCCL kernel left; decode embedding all-reduce removed (-0.8% per step) |
| Decode-step gathers | **done**, `6156150fe8`: TLX logits gather + new TLX `all_gather_columns` | no aiter all-gather left in a decode step |

New gfx950 building blocks for the megakernel from tonight: the peer-embedding read (no collective: static tables in
symmetric memory make an exchange a plain load), the column all-gather (a pulled gather straight into its consumer's
layout), and the push all-gather (posted writes into uncached slots, fused copy-out) - the push pattern is the one
#5616 uses for its cross-GPU planes, now measured on MI355X at ~390 GB/s per rank.

