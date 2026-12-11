# Why the TLX split-K loop was slower than Triton, and the fix

Muse Spark (MI355X, gfx950), sglang PR #55498, branch `plotfi/muse-fused-splitk-tlx`.
Status (2026-12-08): committed and pushed to PR #55498 as 99d7b40290 (84 bitwise tests pass).
The patch is at `state/lagged_refill.patch`.

## Background

PR #55498 fuses two split-K GEMMs with their epilogues, so each runs in one launch with results bitwise equal to the
original two-launch path:

| Fused kernel | Replaces | File |
|---|---|---|
| `_qkv_fused_kernel` | `_dense_partial` + `_qkv_epilogue` (QK-norm, RoPE, FP8 KV-cache write) | `kernels/ops/attention/qkv_proj_qk_norm_rope_cache_fused.py` |
| `_joint_fused_kernel` | `_dense_partial` + `_joint_epilogue` / `_joint_finish` (top-8 routing, pooler RMSNorm, MXFP4) | `kernels/ops/moe/joint_router_pooler_topk_fused.py` |

The originals (`_dense_partial` in `kernels/ops/gemm/bf16_splitk_gemm.py`, and the epilogues) are plain Triton,
written in sglang by the Muse Spark ROCm day-0 PR (#47371). They are not aiter or FlyDSL.

`SGLANG_USE_TLX_SPLITK_LOOP` selects the GEMM main loop of both fused kernels; it defaults to on. The two loops give
identical bits:
- **TLX:** `tlx_splitk_partial` in `kernels/ops/gemm/tlx_splitk.py`.
- **Triton:** `triton_splitk_partial` in `kernels/ops/gemm/splitk_tile.py`.

They are independent implementations; only the epilogue code is shared.
- **Triton loop:** plain `tl.load` + `tl.dot`. The AMD backend picks pipelining, LDS layout, unrolling and scheduling.
- **TLX loop:** a hand-written pipeline ported from the tlx.ops matmul kernel (`_row_major_direct_kernel`):
  - `NB` LDS buffers filled by direct-to-LDS `tlx.buffer_load_to_local`;
  - async commit and wait groups;
  - launched with `num_stages=1`, because the pipeline is explicit.

  Every choice is spelled out in the source, so it is only faster where those choices beat the compiler's.

## Summary

The old TLX loop spent more time synchronizing and doing bookkeeping than multiplying. That structure came from the
tlx.ops matmul kernel, where the overhead is spread across large tiles. Here each program does very little work, so
the overhead dominated.

## How little work each program does

Each program computes one split-K partial: `BM` rows (16 for M ≤ 16) × 64 columns over a K slice of
8192 / 8 = 1024. All configs use 4 warps (wavefronts), and the MFMA is `16x16x32` bf16.

| Kernel | Loop | BK | K tiles | MFMAs per warp per K tile | MFMAs per warp in total |
|---|---|---|---|---|---|
| joint | TLX | 64 | 16 | 2 | 32 |
| joint | Triton | 128 | 8 | 4 | 32 |
| QKV (M ≤ 16) | TLX | 128 | 8 | 4 | 32 |

## Why the old TLX loop was slow

Old loop (from commit fbe820a797):

```python
for stage in tl.range(0, NB, loop_unroll_factor=NB):          # prologue: fill all NB buffers
    buffer_load_to_local(a_local[stage], ...); buffer_load_to_local(b_local[stage], ...); commit()
wait_group(NB - 2); a, b = local_load(a_local[0]), local_load(b_local[0])
for kt in tl.range(0, KT - NB):                                # runtime loop
    nxt = (kt + 1) % NB; refill = kt % NB; refill_k = (kt + NB) * BK
    acc = tl.dot(a, b, acc)
    buffer_load_to_local(a_local[refill], ...)                 # overwrite the buffer just read
    buffer_load_to_local(b_local[refill], ...); commit()
    wait_group(NB - 2)
    a, b = local_load(a_local[nxt]), local_load(b_local[nxt])
acc = tl.dot(a, b, acc); wait_group(0)
for tail in tl.range(0, NB - 1, ...): ...                      # drain the last NB - 1 tiles
```

Every K tile paid three costs on top of its 2–4 MFMAs.

**1. Two workgroup barriers (`s_barrier`).** Each one makes all 4 warps stop and line up:
- **Read-after-write:** one after `async_load_wait_group`, so the next tile has landed in LDS before any warp reads
  it.
- **Write-after-read:** one before the refill, because the refill overwrites the buffer that was just read. No warp
  may still be reading it when the new data lands.

With only 2 MFMAs between barriers in joint, warps spent much of their time waiting at barriers. In the AMDGCN
(assembly), even the unrolled version of this structure had 29 barriers for 32 MFMAs, about one in front of every
MFMA.

**2. About 25 scalar instructions of loop bookkeeping per iteration.** These were the `kt % NB` buffer indices, refill
offsets and loop control, all computed at runtime because it was a real loop. That is more instructions than the
MFMAs themselves.

**3. No scheduling across iterations.** A rolled loop with barriers inside gives the compiler little room to overlap
global loads, LDS reads and MFMAs from neighbouring tiles.

## Why Triton did not have this problem

The AMD backend saw that K is only 8 tiles and fully unrolled the loop:
- 32 MFMAs in straight-line code;
- about 9 barriers in total;
- compile-time-constant indices;
- freedom to interleave loads, LDS reads and MFMAs.

Both loops use the same direct-to-LDS loads (`buffer_load ... lds`) and move identical amounts of memory, so the
difference was purely loop structure.

## Ruled out along the way

| Hypothesis | Evidence | Verdict |
|---|---|---|
| LDS bank conflicts | rocprofv3 counters: TLX had 442k (QKV ≤16), 590k (joint) and 296k (QKV m32) conflicts, Triton about 0. The cause is the reuse of the tlx.ops mm swizzle bases (`_wg_swizzled_offset_bases`), which are not conflict-free for these narrow tiles; a model predicted 295k against 296k measured. Fixing the A tile cut QKV ≤16 from 442k to 147k, and LDS-active cycles matched Triton. | No wall-time change. Not the cause. |
| Fixing the B tile's layout too | Conflicts went down, but the weight loads became uncoalesced | 18–37% slower. Reverted. |
| Memory traffic | DRAM, L2 and atomic counters identical for TLX and Triton | Not the cause |
| Tile size | BK 128 or 256 for joint: 1.11–1.22× Triton. The shipped configs were already the best. | Not the cause |
| Unrolling alone (`tl.static_range`) | QKV ≤16 reached parity at BK 64; joint unchanged, still a barrier before every MFMA | Necessary, not sufficient |

## The fix

`tlx_splitk_partial` in `kernels/ops/gemm/tlx_splitk.py` (+16/−22 lines). The math is unchanged: the same tiles are
multiplied in the same order, so the results stay bitwise equal to the Triton loop.

```python
for stage in tl.static_range(0, NB - 1):                       # prologue: NB - 1 tiles, not NB
    buffer_load_to_local(a_local[stage], ...); buffer_load_to_local(b_local[stage], ...); commit()
wait_group(NB - 2); a, b = local_load(a_local[0]), local_load(b_local[0])
for kt in tl.static_range(0, KT):                              # fully unrolled
    if kt + NB - 1 < KT:                                       # refill the buffer of tile kt - 1
        t = kt + NB - 1
        buffer_load_to_local(a_local[t % NB], ...); buffer_load_to_local(b_local[t % NB], ...); commit()
    acc = tl.dot(a, b, acc)
    if kt + 1 < KT:
        wait_group(min(NB - 2, KT - 2 - kt))                   # just until tile kt + 1 has landed
        a, b = local_load(a_local[(kt + 1) % NB]), local_load(b_local[(kt + 1) % NB])
```

The fix makes three changes.

**1. Full unroll** (`tl.range` becomes `tl.static_range`). Buffer indices and offsets become compile-time constants,
the per-iteration scalar work disappears, and the compiler can schedule across what used to be iteration boundaries.
The old prologue, main loop and tail become a single loop.

**2. Lagged refill.** Iteration `kt` refills the buffer of tile `kt − 1` (tile `t = kt + NB − 1` goes into buffer
`t % NB`), not the buffer it is about to read.
- Tile `kt − 1` was read into registers before the previous iteration's wait barrier.
- So that barrier already guarantees that no warp still needs the buffer.
- The write-after-read barrier is no longer needed: one barrier per K tile instead of two.

The prologue preloads `NB − 1` tiles to make room for this.

**3. Exact wait depth.** The wait is `async_load_wait_group(min(NB − 2, KT − 2 − kt))`. In the last iterations fewer
loads are in flight, so it waits only for the next tile. This replaces the old tail's blanket `wait_group(0)`.

Compiled result: the joint kernel has 37 barriers in total, where the old structure had one in front of every MFMA.

## Results

All 84 bitwise tests pass (`test_muse_spark_fused_splitk.py`), and every config in the launch sweep is bitwise equal
to the Triton loop.

Microbenchmark: TLX ÷ Triton time, shipped launch configs, graph replay, weights not cached.

| Kernel | Before | After |
|---|---|---|
| QKV m=8 | 1.035× | **0.983×** (TLX faster) |
| QKV m=16 | 1.037× | **0.997×** |
| QKV m=32 | 1.056× | 1.037× |
| joint m=8 | 1.087× | 1.052× |
| joint m=16 | 1.051× | 1.022× |

With BK 64 instead of the shipped 128, QKV m ≤ 16 reaches 0.978×.

End-to-end server profile. The same 2000-token request on TP8, average µs per launch over all ranks:

| Kernel | Old TLX (12/04) | Triton (12/04) | New TLX (12/08) |
|---|---|---|---|
| `_joint_fused_kernel` | 22.2–22.3 | 20.2–20.3 | **21.5** |
| `_qkv_fused_kernel` | 12.0–12.1 | 11.8–11.9 | **11.85** |

Today's profile is `muse-prof/shahnameh_full_run_bad_new_12_8`. Its compiled kernels in
`~/.cache/sglang/triton` show `num_stages=1`, a padded shared layout and 37 barriers in joint, which confirms it ran
the new TLX loop.

## What is left

- **Joint gap:** joint still trails Triton by about 2–5% (0.5–1 µs per launch), cause unknown. Leads:
  - the remaining joint LDS conflicts, unchanged by the A-tile fix;
  - the A loads compiling to `buffer_load_dword`;
  - the BK 64 vs Triton's BK 128 instruction schedule.
- **Collective stalls:** independent of this fix. The multi-second stalls seen under profiling hit both loops and
  vary per server instance (README §6b).

## Before committing

- Turn the `EXPERIMENT (lagged refill)` comment into a normal comment.
- Update the module docstring: "this loop trails the Triton one" is no longer true for QKV.
- Relax `tl.static_assert(KT >= NB and NB >= 3)` to `KT >= NB - 1` if wanted. The new prologue only needs `NB − 1`
  tiles.
- Re-run the 84 tests and `test/manual/kernels/bench_muse_spark_fused_splitk.py`, then commit only `tlx_splitk.py`.
  Leave out the shadow-debug code and `python/pyproject.toml`.

## Reproduce

- Microbenchmark: `python test/manual/kernels/bench_muse_spark_fused_splitk.py`.
- Launch-config sweep with bitwise check: `tlx_ports/lds_layout_experiment/tlx_launch_sweep.py BENCH_PY`.
- Instruction mix of the MFMA loops in an AMDGCN dump: `tlx_ports/lds_layout_experiment/loop_mix.py NAME=FILE.amdgcn`.
- Server A/B: `SGLANG_USE_TLX_SPLITK_LOOP=0|1 ./serve-sglang-utlx39.sh ...`, then trace with
  `muse-tracing-kit/trace_shahnameh.sh RUN`.
