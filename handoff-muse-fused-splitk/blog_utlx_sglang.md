# Bringing TLX kernels to SGLang on stock ROCm Triton with uTLX (draft, 2026-12-11)

Working draft and source report for a blog post. Facts and numbers are from the two SGLang PRs and tonight's work;
each section says where its numbers come from. Edit freely; the "Report" sections at the end are the raw material.

## TL;DR

- TLX (Triton Low-level eXtensions, from facebookexperimental/triton, "fbtriton") lets a Triton kernel take control
  of the things plain Triton hides: register layouts, LDS buffers and their layouts, direct global-to-LDS copies,
  async copy groups, matrix-core instructions, wave-level votes and scheduling hints. fbtriton's `tlx.ops` library
  ships hand-tuned gfx950 (MI355X) kernels written this way.
- uTLX packages TLX as a plugin for **stock** Triton: `pip install` the wheel that matches the installed triton-rocm,
  and `triton.language.extra.tlx` is importable. No compiler fork, no separate toolchain, no rebuild of PyTorch.
- With it, SGLang now runs Muse Spark Open (816B, TP8/EP8, DFlash2 speculative decoding, 8 x MI355X) with **TLX doing
  two thirds of the compute** and FlyDSL gone entirely: 7.8 of 11.7 s of compute per rank on one 183K-token request
  (22 TLX kernels), against 58.5% FlyDSL and 0% TLX before. Decode compute per verify step fell from 14.3 to
  11.7 ms (-18%), prefill compute from 4.06 to 3.35 s (-17%), with unchanged speculative acceptance.
- Every TLX path sits behind its own A/B switch, falls back cleanly when TLX is absent, and the vendored kernels stay
  byte-identical to upstream so re-syncing is a copy.

## Why uTLX

A serving stack cannot ask its users to swap their Triton for a fork. SGLang's ROCm images ship PyTorch's
`triton-rocm`; anything that needs a different compiler is a non-starter for production. uTLX solves that:

- **It is a plugin, not a fork.** The wheel (e.g. `triton-utlx-rocm 3.9.0.post8` for `triton-rocm 3.9.0`) installs a
  `.pth` hook that registers `triton.language.extra.tlx` when the interpreter starts. Kernels written for fbtriton's
  TLX import the same module and, for the large majority of ops, compile unchanged.
- **The kernels are upstream's.** SGLang vendors `tlx.ops` files verbatim (one header line naming the upstream path and
  commit), so improvements flow in by copying a file, and every local edit is listed in one table
  (`python/sglang/kernels/README.md`).
- **It is optional.** No TLX installed means every TLX path quietly keeps the previous kernel. The import guard only
  catches a missing `triton.language.extra.tlx`, so a broken SGLang import path still fails loudly.
- **It is fixable from outside the compiler.** The gaps we hit were either worked around in a small runtime module
  or fixed in triton-ext and released as a new uTLX wheel within days (see "What uTLX needed").

## How the integration is structured in SGLang

- **Vendored kernels live with their operator group:** `ops/<group>/tlx_<name>.py` (e.g. `ops/gemm/tlx_mm.py`,
  `ops/moe/tlx_moe.py`, `ops/attention/tlx_paged_attn_decode.py`, `ops/communication/tlx_allreduce.py`), each with a
  provenance row (upstream path, commit, local edits) and a pre-commit exclude, so formatting never drifts.
- **SGLang wrappers** sit next to them as `ops/<group>/tlx.py`: they check the contract on the host
  (`mm_supported`, `mm_fp8_supported`, ...) and call the vendored kernel.
- **Registration:** every TLX entry point is a `KernelSpec` with `KernelBackend.TLX` in its group's registry, so the
  kernel inventory knows which ops have a TLX implementation (a namespace test enforces that any target named
  `tlx` is registered as the TLX backend).
- **Runtime shims** (`kernels/jit/utils/tlx_runtime.py`) make fbtriton-written kernels run on stock Triton:
  `add_missing_triton_knobs` (fbtriton-only instrumentation knobs), `add_missing_hip_options` (fbtriton's
  `llvm_cl_opts` and the uTLX codegen flags that triton-rocm 3.9 no longer forwards), `inline_intra_wave_pipeline_stages`
  (uTLX rejects the intra-wave scope of `tlx.warp_pipeline_stage`, a pure scheduling hint), `tlx_missing` (the
  narrow import guard) and `volatile_spin_loops_kept` (a compile-only probe, see below).
- **A/B switches everywhere:** each TLX path has an env var (`SGLANG_USE_TLX_GEMM`, `MUSE_MOE_BACKEND=tlx`,
  `SGLANG_USE_TLX_ALLREDUCE`, `SGLANG_ROCM_MUSE_VERIFY_TLX`, ...), off by default upstream, so every comparison against
  Triton / FlyDSL / aiter / CK is one flag away.

## What moved to TLX

| Work | Before | TLX kernel | Where |
|---|---|---|---|
| Dense BF16 linears | hipBLASLt / Triton split-K | vendored `tlx.ops.mm` | #50354 |
| Routed MoE experts (decode + prefill) | FlyDSL gate_up / down / finalize | vendored `tlx.ops.moe` (align, both grouped GEMMs, post-expert norm, combine) | #50354 |
| Residual-stream boundary norms | fused Triton | vendored `tlx.ops.norm_residual_norm` | #50354 |
| Unpooler GEMM + FFN boundary | split-K + Triton epilogue | TLX `mm` + `norm_residual_norm` | #50354 |
| FP32 MoE router (prefill) | split-K GEMV / torch.mm | vendored `tlx.ops.router_gemm` | #50354 |
| QKV + QK-norm/RoPE/KV-write and router/pooler split-K projections | two launches each | one launch each, TLX direct-to-LDS main loop (A/B with Triton `tl.dot`, bitwise equal) | #55498 |
| Small all-reduces (<= 128 KiB) | aiter `ar_ll` / 2-stage | vendored `tlx.ops` one-stage all-reduce | #55498 |
| Full-attention verify | FlyDSL | vendored `tlx.ops` paged decode | #55498 |
| Full-attention prefill | FlyDSL / Gluon | `muse_extend_tlx` (TLX port, FP8 MFMA, lazy rescale on a wave-local vote) | #55498 |
| Sequence-parallel prefill collectives | RCCL / aiter | vendored `tlx.ops` all-gather / all-to-all / reduce-scatter | #55498 |
| Spec-accept top-k / selection, RMSNorm | ATen | TLX kernels | local work |
| FP8 prefill dense GEMMs | CK (aiter `gemm_a8w8`) | vendored `tlx.ops.mm_fp8` | tonight |
| Sliding-window prefill attention | Gluon | `muse_extend_tlx` window path | tonight |
| DFLASH aux captures | ATen convert + cat | written by the TLX boundary kernel | tonight |

## Results

### Where the GPU time goes (rank 0, one 183K-token prompt + 2000 output tokens, compute only)

| DSL | before (no TLX) | after (all TLX) |
|---|---|---|
| TLX | 0% | 66.8% (22 kernels) |
| FlyDSL | 58.5% (5 kernels) | 0% |
| Triton (incl. kernels with a TLX main loop) | 30.6% | 23.8% |
| CK, hipBLASLt, ATen, HIP C++, runtime, Gluon | 10.9% | 9.4% |
| total compute | 13.67 s | 11.67 s |

### Per-kernel comparisons (MI355X)

| Kernel | Against | Result |
|---|---|---|
| MoE experts, decode | FlyDSL | 2.3x faster on lightly loaded ranks (gate_up p5 24 vs 56 us), 7% at the heaviest |
| MoE experts, prefill | FlyDSL | 1,454 vs 2,287 ms per request (0.64x) |
| One-stage all-reduce | aiter | 5.2 vs 7.9 us latency after the MoE, 6.5 vs 7.6 after the dense GEMM |
| Paged decode verify | FlyDSL | parity per step (601 vs 610 us) |
| Full-attention prefill | FlyDSL | 1.05-1.12x of FlyDSL's time (was 1.25-1.45x before the uTLX fixes) |
| Sliding-window prefill | Gluon | 0.77-0.81x, and closer to FP32 |
| FP8 prefill GEMMs | CK | 0.62-0.86x at the 2048-row shards (QKV 244 vs 359 us) |
| Unpooler + FFN boundary | split-K + Triton | 15.5-15.9 vs 16.7-17.7 us |
| FP32 router | split-K / torch.mm | 2.3 vs 6.1 us (1 row) to 125 vs 337 us (8192 rows) |
| Fused split-K projections | two launches | one launch, bitwise equal |

### End to end

- Decode compute per verify step: 14.3 -> 11.7 ms; prefill compute 4.06 -> 3.35 s per 183K-token prompt.
- Unprofiled, same prompts on both servers: 14.9 vs 17.0 ms minimum per verify step (-12%).
- Speculative acceptance is unchanged (paired 95% CI: greedy +0.005 +- 0.11, sampled -0.06 +- 0.10).
- Validation: fresh servers with a fixed seed are bitwise reproducible, so bitwise-neutral changes are verified by
  identical greedy output across configurations.

## What uTLX needed (and got)

| Gap | Symptom | Resolution |
|---|---|---|
| fbtriton-only knobs and `llvm_cl_opts` | `KeyError` / silently dropped codegen flags on stock Triton | `tlx_runtime` shims (#50354) |
| intra-wave `warp_pipeline_stage` scope | rejected by uTLX | shim inlines the stage (a scheduling hint) |
| wave-local `warp_any` | program-wide vote cost an LDS reduction + barrier per tile; extend kernel at 2 waves | triton-ext #200 (`tlx.wave_vote`), uTLX post7/post8 |
| swizzled `local_alloc` layouts | layout silently ignored | triton-ext #199 |
| volatile tensor loads | stock `ConvertToBufferOps` erased spin loops (collective barriers hung or raced) | triton-ext #201 (post8); SGLang gates the collectives on a compile-only probe, since source builds carry no telling version |
| `tlx.dot_scaled` | missing in uTLX | the vendored FP8 GEMM uses `tl.dot_scaled` on pinned layouts (same f8f6f4 MFMA) |
| `tlx.amd_packed_dot2` (BF16 GEMV) | missing | BF16 single rows stay on the existing GEMV |

## Lessons

- **Keep vendored files byte-identical.** Re-syncing a 27K-line GEMM is then a copy and a diff of one table row.
- **Bitwise equality is a design goal, not luck.** The fused split-K kernels reproduce the reference epilogues' FP32
  summation orders explicitly, so the fused and unfused paths agree bit for bit.
- **Measure per step, not per request.** Speculative decoding makes the number of steps per request vary by +-20%
  with sampling alone; single-request profiles can suggest regressions that are not there.
- **Separate kernel effects from system effects.** The multi-second collective stalls we saw are a property of
  server instances (graph submission on a rank starving its GPU), present with and without TLX.

## What is next

Per-layer fusion with existing gfx950 `tlx.ops` building blocks (`mm_all_reduce_norm_residual_norm`,
`tpmoe_mxfp4`, `qkv_gemm_all_to_all`) and, after that, one persistent TLX launch per decoder layer, following
fbtriton's sm100 `muse_decode_layer` (1.06-1.18x per layer on B200). See `fusion_opportunities.md`.

---

## Report: PR #50354 (merged 2026-11-20, commit 2ff46c5979d1)

"[Feat] [AMD] tlx: Add the vendored gfx950 TLX GEMM and Muse MoE kernels on stock Triton via uTLX". Ten commits:
runtime helper; vendored `mm` and `moe` (fbtriton 2e8256a9b, byte-identical); `SGLANG_USE_TLX_GEMM` for bias-free
BF16/FP16 linears; `MUSE_MOE_BACKEND=tlx`; stock-Triton fixes (`add_missing_hip_options`,
`inline_intra_wave_pipeline_stages`); vendored `norm_residual_norm`, `qk_norm_rope_kv_cache`, `norm`, `router_gemm`
(fbtriton 87abb3f5a); `SGLANG_USE_TLX_BOUNDARY_NORM`; a TLX-import-order fix; the TLX unpooler + FFN boundary; and
`SGLANG_USE_TLX_ROUTER_GEMM`. Measured slower and therefore left alone: the TLX QKV + QK-norm/RoPE/KV-write
(0.63-0.88x) and the pooler GEMM (0.53-0.95x). Profile: TLX kernels 43% of decode/verify GPU time, 27% of prefill.

## Report: PR #55498 (open, branch plotfi/muse-fused-splitk-tlx)

Fused split-K QKV and router/pooler projections (one launch each, bitwise equal, scalar spin-waits safe on any
Triton, write-through handoff without L2 maintenance) with a TLX direct-to-LDS main loop behind
`SGLANG_USE_TLX_SPLITK_LOOP`; the TLX one-stage all-reduce (zero-copy input via `one_stage(inp=)`, no buffer
registration, graph-safe); TLX full-layer verify (vendored paged decode, byte-identical to #51303's copy) and prefill
(`muse_extend_tlx`); TLX sequence-parallel collectives (fbtriton #5744) gated on gfx950 + a compile-only probe that the
barrier loops survive. Review items 1-6 addressed (import guards, #52743 layout, `KernelBackend.TLX` registrations,
`ops/communication/tlx.py`, narrow import guards, perf notes moved to plotfi/gpu-tools#3, shared paged decode copy,
the volatile-loop gate). Plus `0927955e11`: the extend kernel's denominator from one MFMA row (bitwise, 2-4% faster).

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

## Report: overnight branch plotfi/muse-tlx-port-all (local, 2026-12-11)

Each commit is a checkpoint behind its own env flag (A/B against the previous path), validated on fresh seeded servers
(greedy texts and verify counts compared) and, for the kernels, against references on 1 or 8 GPUs.

| Commit | What | Replaces | Result |
|---|---|---|---|
| `6af00f65d2` | DFLASH aux captures written by the TLX boundary norm kernel (BF16 side output) | ATen converts + cat | greedy 24/24 identical; converts 6 -> ~1.5 per step |
| `407fa65280` | vendored `tlx.ops.mm_fp8` for the FP8 prefill projections (>= 1024 rows) | CK `gemm_a8w8` | 0.62-0.86x CK at 2048 rows |
| `17f5ead310` | TLX `muse_extend_tlx` for the sliding-window layers | Gluon SWA extend | 0.77-0.81x Gluon |
| `6ade2f8ba1` | split-K Triton GEMV for the LM head and DFlash candidate head on gfx950 | hipBLASLt | 0.83x / 0.82x at 8 rows |
| `2507c295d1` | one Triton kernel for DFlash2 `_score_edges` | 3 Inductor kernels + 2 hipBLASLt GEMMs | bitwise vs the compiled reference |
| `947923e58e` | Triton SiluAndMul | sgl-kernel `act_and_mul` | BF16 bitwise, 2.3 vs 2.7 us |
| `3ecbc958ca` | Triton residual-add RMSNorm | aiter `add_rmsnorm_quant` | residual bitwise |
| `5ec601a2e0` | vendored `tlx.ops.mm_all_reduce_norm_residual_norm` | (building block) | bitwise vs the 3-launch chain on 8 ranks; 12.5 vs 14.4 us |
| `845b546e35` | decode o_proj + TP all-reduce + attention boundary in one TLX launch | aiter register + one-stage AR + Triton boundary | 15.29 -> 15.07 ms per verify step |
| `4f1118f67c` | text prefill embedding reduce-scattered to the SP shard (no full all-reduce) | RCCL all-reduce | bitwise; prefill 4.725 -> 4.711 s |
| `6156150fe8` | TLX logits gather and new TLX `all_gather_columns` for the DFlash fc slices | aiter all-gathers + permute copy | bitwise; 4.6 vs 13.6 us (fc); 15.094 -> 15.029 ms/step |
| `5cf95f634a`, `46b2bb4d56` | peer-mapped embedding tables, rows read from the owner rank (Triton, no collective), also for every caller of the module | RCCL reduce-scatter (prefill), decode embedding all-reduces | bitwise; 138 vs 666 us per 16K chunk; 15.160 -> 15.045 ms/step; **no RCCL kernel left** |
| `17c19851e8` | TLX push all-gather (posted writes into peers' uncached slots, fused copy-out) for the 8 MB MoE-input gathers | aiter custom all-gather | bitwise; 391 GB/s vs the pull's 260; prefill at parity with aiter |
| `badffe3940` | TLX experts write prefill sums straight into the reduce-scatter's symmetric workspace | 744 staging copies (34 ms / prompt) | bitwise; prefill 4.719 -> 4.680 s |
| `ac9a7eaf7f` | Triton RMSNorm without residual | aiter `rmsnorm2d_fwd` (the last aiter kernel of a decode step) | greedy texts identical |
| `252284a32f` | tuned Triton row-major GEMM for the DFlash2 KV projection | hipBLASLt | 15.6 vs 17.0 us at 8 rows; step time neutral |
| `01639df065` | the DFlash context fc writes straight into the gather workspace | one runtime copy per step | bitwise |
| `4f50ed05b3` | slot-indexed draft sampling parameters in one Triton launch | ~7 ATen launches in the draft graph | bitwise |

Two negative results worth telling. A fused TLX gather + softcap for the verify logits was bitwise but slower (31 vs
28 us) than the TLX pull followed by the existing softcap kernel: the pull is link-bound, and a pulled collective's
grid is limited to its 256 barrier slots, so the fused kernel's tanh ran on one wave per CU. And the reduce-scatter
embedding alone did not remove RCCL (the 256 MB partial exceeds the TLX workspace); removing the collective
altogether (each rank reads static peer weights) did, and is 5x faster. Third: the TLX pull all-gather is capped at
~260 GB/s inbound per rank whatever its wave count, while a TLX push reaches ~390 GB/s; but routing the 32 MB
attention gathers through the push (in pieces) was 50 ms per prompt slower than aiter in the server, so only the 8 MB
gathers moved. Fourth: the [1024, 40960] DFlash context fc stays on hipBLASLt (20 us) - the Triton row-major kernel
needs 28 us and the vendored TLX mm 75 us at that very-long-K, few-row shape.

Status in `port_all_tracker.md`.
