# Why the FlyDSL attention kernels beat the TLX replacements (MI355X, 2026-12-09)

Scripts and dumps: `muse-sglang-mi355x/tlx_ports/attention/gap/`. The main ones:
- `var_tlx.py`: `muse_extend_tlx.py` with ablation switches.
- `ab.py`: A/B timing.
- `prof_direct.py` + `fly_noimport.py`: the hardware-counter runs.
- `fly.s` / `tlx.s`: the prefill ISA.
- `isa_loops.py`: per-loop instruction mix.

## Prefill (`muse_extend_tlx` vs `muse_extend_fly`): 1.25-1.45x slower per 16K chunk

### Hardware counters (prefix 64K + 16K chunk, 2 KV heads, one GPU)

| counter | FlyDSL | TLX | TLX / FlyDSL |
|---|---|---|---|
| busy cycles | 2.21e8 | 2.86e8 | 1.30 |
| VALU instructions | 8.69e8 | 1.28e9 | **1.47** |
| VALU active cycles | 1.37e9 | 1.74e9 | 1.27 |
| transcendental (exp) instructions | 3.03e8 | 3.07e8 | 1.01 |
| MFMA instructions / MFMA busy | 4.72e7 / 3.02e9 | same | 1.00 |
| LDS bank-conflict cycles | 1.51e8 | 6.05e8 | **4.00** |
| LDS active / LDS wait | 4.5e8 / 3.7e7 | 9.1e8 / 1.46e8 | 2.0 / 3.9 |
| VMEM instructions | 2.85e7 | 3.91e7 | 1.37 |
| SALU instructions | 1.87e8 | 1.06e8 | 0.57 |

Same matrix-core work. TLX loses on VALU instruction count, LDS bank conflicts and occupancy.

### Interior loop, per 128-key tile per wave (ISA)

| | FlyDSL | TLX |
|---|---|---|
| instructions | ~265 | ~342 |
| VALU-type | ~168 | ~258 |
| rescale (`v_pk_mul` on acc + l, alpha exp) | 0 (out-of-line, rare) | 24 + 1 |
| `v_accvgpr` copies | 0 | ~35 |
| page-id loads per tile | 2 (uniform) | 4 (per lane) + 64-bit address math, masks |
| registers | 156 VGPR | 128 VGPR + 110 AGPR = 238, 10 SGPR spills |
| waves / SIMD | 3 | 2 |

Rescale count: TLX scales acc and l (48 floats) by alpha on every tile.

`v_accvgpr` copies: MFMA operands/results live in AGPRs. Q^T is copied between AGPRs every iteration, and index vectors are spilled to AGPRs.

### Causes, with measurements

1. **Grid order.** FlyDSL launches the longest causal blocks first; TLX launches the shortest first, so the long blocks form the tail.
   - Reversing `qb` (`rev`) is 10-14% faster at prefix 0-16K and neutral at long prefixes.
   - Free fix in `muse_extend_tlx.py`.
2. **Rescale on every tile.**
   - FlyDSL: rescales only when a score exceeds the running max. The vote is a ballot, so the branch is wave-uniform, and `llvm.expect` moves the rescale block out of line.
   - TLX/uTLX: can express this only as a whole-program `if`, which needs a cross-warp reduction plus a barrier. Measured, that is 4-18% slower than always rescaling.
   - Ceiling: the no-rescale ceiling (timing only, wrong numerics) is 8-9%.
3. **Register pressure, so 2 waves/SIMD instead of 3.** TLX genuinely needs about 240 live registers.
   - `llvm_fn_attrs="amdgpu-agpr-alloc=0"` gives 244-255 VGPRs, about 0-3% faster.
   - Forcing 3 waves (`waves_per_eu=3`, 168 regs) spills 221 registers and runs 3.3x slower.
   - `mfma_vgpr_form=True` changes nothing.
   - Where the extra registers go:
     - LLVM hoists all K/V LDS reads early; FlyDSL fences its phases with `sched_barrier`.
     - The 16-register carried `l` accumulator.
     - Duplicated Q^T.
     - Per-lane page/pointer vectors.
   - Taking the row sum from a fresh MFMA (`l_fresh`) is worth 1-2%.
4. **LDS bank conflicts: 4x the cycles, and the LDS waits are about 4x too.**
   - TLX's K/V tiles are unswizzled (`swizzled_shared vec=1`). FlyDSL XOR-swizzles 16-byte chunks by row so its b128 K reads and its `ds_read_b64_tr_b8` V reads are conflict-free.
   - The swizzle cannot be expressed in uTLX:
     - **`tlx.local_alloc` silently ignores a `swizzled_shared_layout_encoding`**; only padded and `shared_linear` layouts are pinned.
     - The swizzle is linear over GF(2): chunk bit 0 ^= r1, chunk bit 1 ^= r2 ^ r3. A `shared_linear` layout builds fine, but the LDS DMA then needs a per-lane XOR'd pointer layout. Upstream rejects that: "generic linear layout ... register, lane, and block bases must move in at most one dimension".
     - Padded layouts don't help. [1024:+16] is unchanged. [256:+16] drops to dword DMA and is 15-20% slower.
5. **Scheduling.**
   - FlyDSL builds each phase explicitly:
     - `sched_barrier`s.
     - All 32 `pk_fma` exponent arguments formed before the exps.
     - Explicit `vmcnt`, plus a bare `s_barrier` instead of a fence.
     - Per-LDS-stage alias scopes, so a read waits only for its own stage's DMA.
     - 2x unroll with static stage offsets.
   - In uTLX, `amd_sched_barrier` and `amd_iglp_opt` emit nothing, and the register-class hints are dropped. Not separately quantified.
6. **Minor.**
   - Per-lane page-id gathers (VMEM 1.37x), 64-bit address multiplies and masks in `_pages`: about 20 VALU per tile.
   - FlyDSL uses scalar per-page buffer descriptors instead (that is where its extra SALU comes from).

**What uTLX can close today:** `rev` plus `l_fresh` gives 1.26-1.32x across prefixes, down from 1.30-1.45x. The rest is items 2-5.

**What fbtriton TLX has natively:** items 2, 3 and 5 map onto fbtriton TLX features that the uTLX plugin in this venv only stubs:
- `warp_predicate(..., wave_uniform=True)` and `warp_any`: a real ballot, and the wave skips the body.
- `amd_sched_barrier` and `amd_iglp_opt`: variants 2/3 interleave the exp unit and the MFMAs for attention.
- `amd_register_resident`.

fbtriton is not built in this workspace (no `libtriton`). Whether fbtriton supports swizzled direct-to-LDS copies (item 4) is not verified.

## Verify (`muse_verify_tlx` vs `muse_verify_fly`)

### Per-kernel GPU time (L2 flushed before each call, torch profiler)

| requests x context | FlyDSL `muse_verify_fly` | TLX partition | reduce kernels (each) |
|---|---|---|---|
| 1 x 190K | 39.4 us | **28.9 us** | ~4.7-4.9 us |
| 4 x 131K | **58.7 us** | 62.2 us | ~4.7-4.9 us |
| 8 x 32K | 33.4 us | 32.1 us | ~4.7-4.9 us |
| 8 x 131K | 111.3 us | **102.7 us** | ~4.7-4.9 us |

In the server the TLX kernels are already faster: 28.3 + 4.8 us against 37.8 us. The only in-server loss is the separate `_rms_norm_gate_fwd` launch (6.3 us), which FlyDSL's reduce fuses. Fix: the TLX decode's `out_gate` fused norm-gate.

The graph-replay bench (`bench_verify.py`, L2 flushed once per 20-call graph, so later calls run warm) still shows TLX 1.07-1.20x slower at 2-8 requests and 32K+.

### Structural differences

| | TLX direct-KV plan | FlyDSL |
|---|---|---|
| softmax form | row-major, 256 keys split over 4 warps | transposed, one wave per KV head |
| per-tile synchronization | 20 `s_barrier` + LDS round-trips: cross-warp row max/sum, K^T and P layout conversions | no barrier in the loop; reductions in-lane plus 2 permlane swaps |
| registers | 245 VGPR, 26 SGPR spills, 2 waves | 258 VGPR, 1 workgroup / CU (162 KB LDS) |
| rescale | every tile | lazy, threshold 2^8 |
| K path | via layout conversions | straight from HBM into MFMA operand registers; NS register slots keep loads in flight |
| grid | power-of-two splits, ~512 programs | non-power-of-two `work_splits`, exactly one workgroup per CU |

The grid sizing is why TLX quantizes badly at 4 x 131K: 512 programs.

The verify counters were not collected; the evidence here is the ISA plus timing.

## Tooling gotcha

- **Symptom:** rocprofv3 segfaults (`llvm::SmallPtrSetImpl::makeIterator`) as soon as the process loads libtriton. That includes any `sglang.kernels.ops.attention` import, because aiter imports triton.
- **Workaround:**
  - FlyDSL: load the module by file path with stub `aiter` packages (`fly_noimport.py`).
  - TLX: launch the cached HSACO via `hipModuleLaunchKernel` (`prof_direct.py`).
