# How close is Muse Spark decode to one TLX megakernel? (2026-12-10)

Short answer: the target model's layer loop is already 100% TLX and Triton, so language coverage is not the problem.
What is missing is everything that turns 1,121 kernels into one:

- in-kernel synchronization that is cheaper than a kernel boundary on MI355X;
- one register, LDS and warp configuration shared by every stage;
- warp specialization in uTLX on gfx950;
- the per-step work that runs outside the layer loop today.

A whole-forward megakernel is months away. Fusing each layer from 14-16 kernels down to about 5 recovers most of the
launch overhead with tools that exist today, so do that first.

Data: rank 1 of the 12/09 full-TLX run (`shahnameh_full_run_bad_new_12_8_2_flydsl_parity`, the 21:13 trace, no
stalls), decode window only: 10.66 s, 683 steps, 15.6 ms per step. Probes ran on an idle MI355X with uTLX
3.9.0.post8. Scripts: `/tmp/mega_*.py` and `utlx-attn-parity/aten_port/probe_*.py`.

## 1. What a decode step runs

| DSL | launches / step | distinct kernels | GPU us / step | share of GPU time |
|---|---|---|---|---|
| TLX | 756 | 17 | 13,219 | 84.9% |
| Triton | 234 | 36 | 1,446 | 9.3% |
| ATen | 79 | 66 | 430 | 2.8% |
| HIP runtime copies | 28 | 2 | 127 | 0.8% |
| hipBLASLt | 8 | 13 | 234 | 1.5% |
| aiter HIP | 5 | 3 | 60 | 0.4% |
| sgl-kernel HIP | 5 | 2 | 23 | 0.1% |
| FlyDSL | 5 | 1 | 24 | 0.2% |
| CK, Gluon | 0 | | 0 | 0% |
| **Total** | **1,121** | **141** | **15,563** | |

CK and Gluon run only in prefill. Porting them to TLX does not move a decode megakernel at all.

### One layer: 14 kernels, all TLX or Triton

Sliding-window layer. A full-attention layer adds `_pa_decode_partition_kernel` and `_pa_decode_reduce_kernel`
(15-16 kernels):

| # | kernel | DSL | us |
|---|---|---|---|
| 1 | `_qkv_fused_kernel` (split-K QKV) | TLX | 12.0 |
| 2 | `_swa_verify_partials` | Triton | 6.9 |
| 3 | `_reduce_norm_gate` | Triton | 4.6 |
| 4 | `_register_kernel_impl` | TLX | 4.9 |
| 5 | `_one_stage_kernel` (all-reduce) | TLX | 8.1 |
| 6 | `_fused_norm_residual_triton_kernel` | Triton | 7.6 |
| 7 | `_joint_fused_kernel` (split-K) | TLX | 21.6 |
| 8 | `_align_kernel` (MoE routing) | TLX | 4.7 |
| 9-10 | `_moe_gemm_kernel` x2 | TLX | 24.2, 16.8 |
| 11 | `_finalize_kernel` (MoE) | TLX | 4.8 |
| 12 | `_one_stage_kernel` (all-reduce) | TLX | 76.7 (waiting on rank skew) |
| 13 | `_register_kernel_impl` | TLX | 13.4 |
| 14 | `_tlx_kernel` (norm) | TLX | 4.7 |

62 layers come to about 900 of the 1,121 launches. The other ~245 launches per step run between forwards:

- the DFlash draft model;
- two hipBLASLt LM-head GEMMs, 90 us each;
- sampling and accept (now mostly TLX behind `SGLANG_USE_TLX_SPEC_ACCEPT`);
- eager attention-metadata prep, about 22 ATen ops;
- staging copies.

All 130 non-TLX/Triton launches per step are in this between-forwards part.

## 2. What a megakernel could buy

- **Per-launch floor.** Trivial kernels (8-element fills and copies) take 4.4 us each in graph replay (p5 of all decode
  kernels). Their real work is under 1 us, so about 4 us of every kernel boundary is fixed cost: dispatch, wave launch,
  drain and the cache write-back and invalidate between dependent kernels. 708 kernels per step are under 10 us; they
  total 3.9 ms of the 15.6 ms step.
- **Upper bound.** About 4 us x 1,121 launches = 4.5 ms per step, or 29%, if synchronization inside the megakernel
  were free. It is not (section 3).
- **Waiting on other ranks.** All-reduce takes 3.85 ms per step (25%), mostly waiting for the slowest rank. A
  megakernel does not remove that wait. It can only fill it with independent work, such as prefetching the next
  layer's weights.
- **Prefill gains nothing.** Its kernels are long and compute-bound. A megakernel is a decode-only project.

## 3. Blockers, with evidence

### B1. In-kernel synchronization costs more than a kernel boundary on MI355X

MI355X has 8 XCDs, each with its own L2, and the L2s are not coherent with each other. A device-scope release writes
back L2, and that is what the kernel boundary already pays once. Grid barriers measured inside one persistent kernel,
with 8 waves per program and per-barrier cost taken from 101 barriers minus 1:

| barrier design | 256 programs (1/CU) | 512 programs |
|---|---|---|
| one counter, every wave spins | 30.4 us | 56.2 us |
| per-XCD counters, then a global counter | 10.5 us | 17.5 us |
| the same, one leader wave per program + workgroup barrier | 10.8 us | 24.2 us |
| per-program flags (parallel releases), group leaders poll | **8.8 us** | 15.6 us |
| *kernel boundary in a graph, for comparison* | *~4.4 us* | |

My best of three designs is 2x a kernel boundary. A megakernel that keeps today's phase structure with a global
barrier at each phase would be slower than the graph. The gains have to come from:

- **Point-to-point dependencies.** A consumer tile waits only on the producer tiles it reads, through per-tile
  counters.
- **XCD-local placement.** gfx950 assigns programs to XCDs round-robin, so producer and consumer can share an L2.
- **Cheaper releases.** Stores that bypass L2, so the release needs no write-back.
- **Overlap across layers,** so the remaining waits are hidden.

All four are unproven here. Their floor on this GPU is the first thing to measure.

### B2. One resource envelope for every stage

A kernel has one warp count, one register allocation (the maximum over everything inlined) and one LDS size. Today's
decode kernels span (from the Triton cache):

| | range |
|---|---|
| warps per program | 1, 2, 4, 8 |
| architectural VGPRs | 19-256 |
| AGPRs | 0-128 (the prefill attention kernel disables them) |
| LDS | 0-146 KiB of 160 KiB per CU |
| `waves_per_eu` | 0, 2, 3 |

A megakernel would pick one point, such as 8 waves, 1 program per CU, 256 + 256 registers and 160 KiB LDS. Every stage
must then be retuned for it. TLX kernels with pinned layouts encode their warp count (the RMSNorm TLX kernel assumes 8
waves, for example), so those layouts must be rewritten.

### B3. uTLX gaps

- **Warp specialization does not compile on gfx950.** A minimal `tlx.async_tasks` kernel aborts in stock Triton's
  `TritonAMDGPUCanonicalizePointers` pass. A megakernel needs it to run a weight-prefetch or communication task next to
  compute, or stages with different warp counts in one program.
- **No sleep or backoff primitive** for spin waits (`s_sleep`).
- **No XCD-scope ordering.** Triton atomics take `cta`, `gpu` or `sys` scope only.
- **Unverified on AMD:** LDS aliasing across stages (`storage_alias_spec` is in the API).
- Already fixed: volatile spin loads survive buffer-op conversion (triton-ext #201).

### B4. Compiler scale

One `tt.func` would hold about 20 distinct stage bodies, and each must take its shapes at run time or the kernel must
carry every specialization decode uses. The MoE GEMM alone has 10 cached variants. Expect long compiles and a large
binary. CDNA's instruction cache is shared by a pair of CUs, so switching stages several times per layer will miss in
it. Triton `noinline` device functions would bound code size, but AMD calls spill registers across the ABI boundary.

### B5. Control flow is mostly static (good news)

Decode already runs as fixed-grid graphs captured per batch size. The task list for a captured batch size can
therefore be built once, as graphs are. The data-dependent parts are:

- MoE routing counts (`_align_kernel`);
- attention split counts;
- sequence lengths.

The kernels already read all three from device memory.

### B6. Work outside the forward

Every step has a CPU round trip: the accept results are copied to the host for the scheduler (`copy_to_cpu`). A
megakernel of the verify forward, plus one of the draft forward, still leaves one or two launches and that round trip
per step. Going below that means moving the scheduler's per-step decisions (batch membership, page allocation) onto
the device.

### B7. Collectives are ready (good news)

Every decode all-reduce is the TLX one-stage kernel: device-initiated, IPC pointers, flag barriers. It can be inlined
as a device function. The remaining aiter all-gathers (3 per step) map onto the new `tlx.ops` all-gather.

## 4. Roadmap

| stage | what | launches / step | prerequisites | effort |
|---|---|---|---|---|
| 0 | Port the last 130 non-TLX decode launches: ATen and copies (TODO item 18), the hipBLASLt LM head onto TLX mm, aiter all-gather onto the `tlx.ops` all-gather, sgl-kernel `act_and_mul` and FlyDSL `_reduce` into TLX | ~990 | none | 1-2 weeks |
| 1 | Fuse each layer to ~5 kernels: attention partials + reduce + norm-gate; out-proj + all-reduce + norm (vendor fbtriton `fused/mm_all_reduce_norm_residual_norm`); routing + MoE GEMMs + finalize + all-reduce (`fused/moe_finalize_sharded`) | ~450 | Triton-only kernels in the fused stages move to TLX where they share a kernel | 3-6 weeks |
| 2 | One persistent kernel per layer, point-to-point counters between its stages, XCD-aware placement | ~130 | B1 floor measured and below ~2 us per dependency; B2 envelope chosen | 1-2 months |
| 3 | Whole-forward megakernel: a device task interpreter over a per-batch-size task list, overlapping layers | 2-3 | B3 (warp specialization on gfx950, sleep primitive), B4 | 2-4 months |
| 4 | Whole step: draft + verify + accept + on-device scheduling | 1 | B6 | open-ended |

**Expected gain.** Stage 1 removes about 670 launches per step. At about 3 us each, that is roughly 2 ms per step,
about 13%, with existing tools and no new synchronization. Stages 2-3 can reach toward the 29% bound only if B1
works out. Today's measurements say a naive persistent kernel would be slower than the graph.

**Converting the 36 Triton kernels to TLX is not a megakernel prerequisite.** Triton and TLX compile to the same IR,
so a megakernel can inline both. Convert them only where a fused stage needs TLX-only features.
