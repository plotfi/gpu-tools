# Context for picking this up elsewhere (as of 2026-12-09)

This file is for whoever continues the work: a person, or a coding agent in a fresh session. `README.md` covers
running things; this covers why, what has been learned, and what is open.

## 1. Goal and current state

- **Goal:** serve **Muse Spark Open 816B-A42B** in upstream SGLang on 8x **MI355X** (gfx950), TP8/EP8 with DFlash2 speculative decoding, with as much of the GPU time as possible on **TLX** kernels.
- **Where the kernels come from:** the TLX kernels are fbtriton's `tlx.ops`, vendored into SGLang as `sglang.kernels.tlx_ops` (sgl-project/sglang PR #50354, merged).
- **How they run:** on PyPI's stock **triton-rocm 3.9** through **uTLX**, a triton-ext plugin (`triton-utlx-rocm`).
- **The point:** TLX without Meta's Triton fork. The pitch so far is portability and coverage, not an end-to-end speedup (see §5).

**Reference environment:** `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x`, on host devgpu056.atn3. `setup/pins.env` and `setup/locks/` capture it exactly. On 2026-12-09 a sources-only rebuild matched it file for file, including aiter's patches and the composable_kernel pins; with `APPLY_UNCOMMITTED=1` the SGLang tree matches too.

| Component | State |
|---|---|
| SGLang | Branch `plotfi/muse-fused-splitk-tlx` at `89b9a080` = main `9caefef` + 6 commits; pushed to github.com/plotfi/sglang; **draft PR sgl-project/sglang#55498** |
| uTLX | `triton-utlx-rocm 3.9.0.post8` (PyPI, installed 2026-12-09). It has the wave-local votes (`tlx.warp_any`, used by `muse_extend_tlx`) and the volatile-load fix every TLX collective needs (triton-ext #201). |
| torch / Triton | torch 2.15.0+rocm7.14, triton-rocm 3.9.0, pip ROCm 7.14 SDK (`ROCM_HOME` from `rocm-sdk path --root`, not /opt/rocm 7.0.2) |
| aiter | `285579b6` (sglang main's pin) + `aiter-patches/patches-285579b6` (page-scatter VM fault fix, unified-attention 3D SWA decode, Muse BF16 tuned GEMM table) |
| fbtriton | main `3b41e4f` |

The 6 SGLang commits on top of main:
1. `fbe820a` Fuse the split-K QKV and router/pooler GEMMs with their epilogues (`SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK`, default on).
2. `99d7b40` Unroll the TLX split-K loop with one barrier per K tile (`SGLANG_USE_TLX_SPLITK_LOOP`, default on).
3. `78417a7` TLX one-stage all-reduce in place of aiter's custom all-reduce (`SGLANG_USE_TLX_ALLREDUCE`, default off; `SGLANG_TLX_ALLREDUCE_MAX_BYTES` 128 KiB).
4. `743219e` TLX attention for full layers in place of FlyDSL (`SGLANG_ROCM_MUSE_EXTEND_TLX`, `SGLANG_ROCM_MUSE_VERIFY_TLX`, default off).
5. `3f84f1c` TLX performance notes: `python/sglang/kernels/tlx_ops/perf_notes/` (`README.md`, `wins_and_losses.md`, `TODO.md`, one note per kernel pair). **Read these first for kernel-level numbers.**
6. `89b9a08` TLX collectives for sequence-parallel prefill (`SGLANG_USE_TLX_SP_COLLECTIVES`, default off).

**Flags from before this branch:**
- `MUSE_MOE_BACKEND=tlx|flydsl` and `SGLANG_USE_TLX_GEMM`: `serve-sglang-utlx39.sh` defaults them to tlx and 1.
- `SGLANG_USE_TLX_BOUNDARY_NORM` and `SGLANG_USE_TLX_ROUTER_GEMM`: default off.
- `serve.sh baseline|tlx` sets all nine flags explicitly.

## 2. Results so far

**Coverage:**
- The 12/09 full-TLX server profile puts 74.5% of GPU time on TLX kernels with the stalls removed, and 83.7% with them in. The "Triton family" (TLX, Triton and Gluon) is 83% without stalls.
- An earlier profile (12/04, before the TLX attention and collectives) had TLX at 36–39% of GPU time.

**Kernel A/B** (TLX time ÷ alternative; under 1.00 means TLX is faster). Sources: `perf_notes/wins_and_losses.md`, `perf_notes/README.md`.

| TLX kernel vs alternative | Microbenchmark | In the server |
|---|---|---|
| One-stage all-reduce vs aiter | 0.62 at 64 KiB, 0.91 at 128 KiB | Kernel faster; step time unchanged (each call waits on rank skew, ~165 µs) |
| Verify attention vs FlyDSL `muse_verify_fly` | 0.80–1.02 at 1 request; 1.03–1.21 at 2+ requests and 32K+ context | 0.92 per full-layer call (39.4 vs 42.6 µs) |
| Prefill attention (`muse_extend_tlx`, FP8) vs FlyDSL | 1.05–1.10 with post7+/post8 (1.10–1.29 on post6) | about 1.10 per 16K chunk |
| Prefill attention vs Gluon `muse_extend_gluon` | 0.71–0.84 | – |
| QKV split-K main loop vs Triton loop | 0.98–1.00 | parity |
| Joint (router/pooler) split-K main loop vs Triton loop | 1.02–1.05 | 1.06 (about 1 µs, unexplained) |
| SP collectives vs RCCL | 0.48–0.88 at TP8 | TTFT unchanged (waits on skew) |

- **Not A/B'd yet:** TLX mm GEMM, MoE, boundary norm, router GEMM. They are about 18% of GPU time without stalls.
- **TLX MoE at decode size** (8 tokens) reads expert weights at 4.7–5.2 TB/s, 85–95% of practical HBM bandwidth.
- **MoE expert-load imbalance** costs about 17% of a decode layer-step: the busiest rank reads 6–7 experts against an average of 4.

**Shahnameh traces** (`muse-prof/shahnameh_full_<run>`; spans and stalls are rank 0, from `profiling/collective_stalls.py`):

| Run (12/09) | Mode | Trace span | Collective time in calls over 20 ms | Span without those calls |
|---|---|---|---|---|
| `run_baseline_no_tlx` | baseline | 34.3 s | 15.7 s (21 calls) | ~18.6 s |
| `run_full_90_TLX` | full TLX | 21.5 s | 1.75 s (4 calls) | ~19.8 s |
| `run_full_90_TLX_2_explicit` | full TLX | 33.8 s | 16.1 s (18 calls; the worst a 7.0 s `_pull_kernel`) | ~17.8 s |

- **No end-to-end speedup is established in either direction.** Sampling isn't greedy, so reasoning length (350–2000 tokens) and the number of speculative steps vary run to run. The stalls (§3) dominate the variance.
- **A clean comparison needs** `ab_shahnameh.sh`, unprofiled, with several servers per mode and medians of TTFT and decode tok/s.
- **Earlier random-ids 2048/512 run** (12/04, before attention/collectives), tok/s at c=1/2/4: baseline 236.5/258.9/456.6, Triton loop 226.6/336.4/553.0, TLX loop 143.4/349.1/556.1. TLX c=1 had a lower acceptance length (3.18 vs 4.20), unexplained.

## 3. The main open problem: collective stalls

- **Pattern:** with or without TLX, a handful of collective calls per request take 0.1–7 s, on all ranks at once, and inflate "comm" time.
- **Where it has been seen:** aiter `cross_device_reduce_2stage` / `ar_ll_gfx9`, NCCL, TLX `_one_stage_kernel` / `_pull_kernel`, and once each a compute kernel (`_moe_gemm_kernel` 1.1 s, `_qkv_fused_kernel` 0.2 s).
- **Normal calls are fine:** median and p99 latency are normal (e.g. `cross_device_reduce` p50 9 µs, p99 18 µs).
- **Stall shapes:**
  - one rank late, because its host sat in a single `hipGraphLaunch` with its GPU idle;
  - all ranks enter together and leave seconds apart;
  - the collective runs alone on the GPU, spinning.
- **Not caused by** (established in the other session's handoff, §7):
  - the profiler alone: rocprofv3 sees it too;
  - TLX specifically: Triton-loop servers stall too;
  - the AR protocol, page faults, JIT compiles, scratch reallocation, a slow rank's compute.
- **Correlates:** the stalled server instances logged amdgpu `Freeing queue vital buffer ..., queue evicted` during requests, but most individual stalls have no such event nearby.
- **Suspect: `dynolog`**, root's telemetry daemon (`/usr/local/bin/dynolog --flagfile=/etc/dyno.gflags`, `--enable_rdc=true`). It holds a KFD context and about 4 GB on every GPU; RDC may sample device counters. Not proven.
- **Next steps:**
  - Ask the host owner to stop dynolog for one A/B pair, or check RDC's sampling config. **Don't stop or work around it yourself.**
  - Run longer unprofiled A/Bs and look at tail latency.
  - `AMD_LOG_LEVEL=3` to see what `hipGraphLaunch` waits on.
- **Shared host:** other users' jobs sometimes take 30–99 GB of one GPU (memory-imbalance or OOM at server start). Check with `rocm-smi --showpids`.

## 4. Open items (details in `perf_notes/TODO.md` on the SGLang branch)

1. **Prefill attention gap 1.05–1.10:** 36 VGPRs spill at 3 waves, LDS bank conflicts, page ids loaded per lane. Fix: one scalar load per page with `tlx.assume_uniform`, plus a direct-to-LDS copy. Lazy rescale may fire more often on real activations than in the benchmark.
2. **Verify attention:**
   - fuse the norm-gate via the decode kernel's `out_gate`, saving one 6.2 µs launch, ~12K per rank per request;
   - use non-power-of-two split counts;
   - write a Muse-specific verify kernel (one wave per KV head, lazy rescale on `warp_any`).
3. **Sliding-window layers** are still on Gluon/Triton. `muse_extend_tlx` supports windows, but `aiter_backend.py` routes only full layers to it.
4. **The joint split-K loop's ~1 µs gap.** Separately, LDS bank conflicts in the TLX loop are real (from the borrowed `_wg_swizzled_offset_bases` layout) but are not the cause of the gap. The loop is HBM-bound.
5. **A zero-copy two-stage TLX all-reduce** needs aiter-style graph-buffer registration.
6. **MoE load imbalance:** replicate hot experts, or shard experts across ranks. This is a design change.
7. **A/B the remaining TLX kernels** (mm GEMM, MoE, boundary norm, router GEMM) against their alternatives.
8. **PR #55498** is still a draft. Undecided: flip `SGLANG_USE_TLX_SPLITK_LOOP`'s default to False? Ask the user before pushing.
9. **uTLX feature gaps** (`perf_notes/utlx_from_fbtriton.md`): lazy rescale, LDS swizzle and sched barriers have native fbtriton TLX support but are stubs or missing in uTLX. Older gap list (G3/G4/G6/G8/G12+, `tlx.dot_scaled` first): `/home/plotfi/tmp-utlx-tests.ofHRpp/utlx-gaps-handoff/HANDOFF.md`.

## 5. What not to claim

- **No end-to-end speedup is established.** Kernel wins (all-reduce, verify) don't show up in step time: collectives wait on rank skew, and stalls swamp the run-to-run comparison.
- **No head-to-head TLX MoE vs FlyDSL MoE** has been measured.
- **Not "all kernels".** RCCL, CK FP8 prefill GEMMs, hipBLASLt, ATen and part of attention remain non-TLX.

## 6. Where things are (devgpu056.atn3)

| What | Path |
|---|---|
| Reference root | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2` (`$B` = `.../sglang-muse-setup/muse-sglang-mi355x`) |
| Traces, server logs | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-prof/` |
| Handoff of the fused split-K / stall / attention session | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/handoff-muse-fused-splitk/README.md` (+ `scripts/`: rocprofv3 drivers and stall analyzers; `state/`) |
| Older session context (12/04: tracing kit, run1/run2 stall analysis) | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-session-context/` |
| uTLX attention-parity build scripts and local wheels | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/utlx-attn-parity/` (`build_utlx_rocm.sh VERSION`) |
| Kernel experiments, microbenchmarks, rocprof data | `$B/tlx_ports/` (30 MB scratch, not copied here) |
| fbtriton collectives worktree (draft PR facebookexperimental/triton#5744) | `$B/fbtriton-collectives` |
| uTLX gap commits G2–G11 and their handoff | `/home/plotfi/tmp-utlx-tests.ofHRpp/utlx-gaps-handoff/` |
| FlyDSL-era setup scripts (source of `setup/bundle/install.sh`, `serve.sh`, READMEs, aiter patches) | `~/fbsource/fbcode/scripts/plotfi/sglang-muse-setup/muse-sglang-mi355x/` |

**Claude Code sessions** on that host can be resumed with `claude --resume <id>` from the directory each was started in:
- `e7fda3be-0ae0-48ca-b3fe-e99a60fa12ee`: the SGLang branch, stalls and attention. Started in `$B`.
- `ee16b640-5061-41d4-93b9-52647ff19880`: uTLX gaps, the tracing kit, this directory. Started in `/home/plotfi/tmp-utlx-tests.ofHRpp`.

**Other repos and PRs:**
- triton-ext PR #200 (`plotfi/utlx-attn-parity`, wave votes etc.) and #201 (`plotfi/utlx-volatile-loads`).
- fbtriton draft PR #5744 (tlx.ops collectives).

## 7. Gotchas

- **curl to 127.0.0.1** needs `--noproxy '*'`; the shell's HTTP_PROXY sends it to fwdproxy, which answers 403. Python clients need `ProxyHandler({})`.
- **Profiler endpoints need the admin key.** `/start_profile` and `/stop_profile` are `admin_force`, so they need `--admin-api-key`. A stale exported `SGLANG_ADMIN_API_KEY` causes 401s.
- **`--watchdog-timeout 3600`:** trace export takes minutes. Leave `with_stack` off (memory).
- **Unset `PYTORCH_CUDA_ALLOC_CONF`;** expandable segments break aiter's IPC all-reduce.
- **Import torch before uTLX** (LLVM option clash). In standalone scripts, import FlyDSL modules before uTLX (otherwise FlyDSL's MLIR GPU-launch translation asserts).
- **`--disable-cuda-graph` is gone** in this SGLang; use `--disable-decode-cuda-graph --disable-prefill-cuda-graph`.
- **Workers rename themselves** `sglang::scheduler_TP<n>_EP<n>`, so look for both those and `sglang serve`.
- **`python/pyproject.toml` in the SGLang tree** is overwritten with `pyproject_other.toml` by setup. Never commit it, and never commit the shadow-debug files (`_splitk_shadow_debug.py` and its hooks; `SGLANG_DEBUG_SPLITK_SHADOW=1` turns them on).
- **rocprofv3 on this stack:**
  - Plain `rocprofv3 -- python` segfaults once Triton loads (LLVM symbol clash); drop LD_PRELOAD and use `ROCP_TOOL_LIBRARIES` (`handoff-muse-fused-splitk/scripts/rp_nopreload.sh`).
  - `--attach` doesn't work.
  - Use roctx regions.
- **Host environment:** `/tmp` gets wiped. The global gitconfig sets `submodule.recurse=true` (the setup scripts override it). `diff` is aliased to `diff -wbBdu`.
- **In the triton-ext checkout, push with an explicit refspec** (`git push origin HEAD:refs/heads/<branch>`) and create branches with `--no-track`: a tracking branch once pushed straight to `main`.
- **A missing x509 cert** (`/var/facebook/credentials/$USER/x509/`) breaks git over fwdproxy and the `meta` CLI. Fix with `fixmyserver`.

## 8. Rules the user has set

- **Only stop servers you started.** Never kill the user's sglang server or other users' jobs. Never "test" a stop script by running it. Don't launch the full 8-GPU server unless asked.
- **Commit or push only when asked.** Don't rewrite pushed commits.
- **Don't run performance tests unless asked** (fbtriton CLAUDE.md).
- **No external paste or hosting sites.** Don't bypass the package registry. Don't explore or use credentials.
- **Don't stop, disable or work around host daemons** (BpfJailer, dynolog).
- **Never echo the admin API key.**
- **SGLang conventions:** env vars go in `Envs` (`srt/environ.py`); ruff 0.15.1.
- **triton-ext:** `pre-commit run --all-files`, `git commit -s` with an `Assisted-by:` trailer, titles like `[uTLX][AMD] ...`.
