# Handoff: Muse Spark fused split-K kernels (TLX vs Triton loop), collective-stall investigation, attention next steps

Written 2026-12-04 ~22:25 (PST). Machine: devgpu056.atn3 (8x MI355X, gfx950). Shared machine: user `helloguo` also runs
ROCm tests here (a `hip_d2h_fault_t` page-fault test ran on GPU 0000:18:00.0 at 19:11). Do not read their files.

## 1. How to restart this session

**Resume the same Claude Code conversation (keeps everything):**

```bash
cd /home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
claude --resume e7fda3be-0ae0-48ca-b3fe-e99a60fa12ee
```

(or `claude --resume` and pick it from the list; `claude --continue` resumes the most recent conversation in that
directory). Full transcript:
`/home/plotfi/.claude/projects/-home-plotfi-tmp-utlx-tests-ofHRpp-part2-sglang-muse-setup-muse-sglang-mi355x/e7fda3be-0ae0-48ca-b3fe-e99a60fa12ee.jsonl`

**Fresh session:** start Claude Code in the same directory and say:
"Read /home/plotfi/tmp-utlx-tests.ofHRpp_part2/handoff-muse-fused-splitk/README.md and continue from section 8."

## 2. Paths

| What | Path |
|---|---|
| Bundle root | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x` (below: `$B`) |
| sglang worktree (PR branch) | `$B/sglang-muse-utlx39`, branch `plotfi/muse-fused-splitk-tlx`, commit `fbe820a797` |
| venv | `$B/sglang-utlx39-venv` (torch 2.15 rocm7.14, triton-utlx 3.9). `source $B/sglang-utlx39-venv/bin/activate` |
| Serve script | `$B/serve-sglang-utlx39.sh` (TP8/EP8, DFlash2 8 draft tokens) |
| Tracing kit | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-tracing-kit` (`start_server.sh`, `trace_shahnameh.sh RUN`, `stop_server.sh -y`, `analyze.sh DIR`; admin key in `.admin_key`) |
| Profiles | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/muse-prof/shahnameh_full_<run>/` (8 rank traces + `per_rank/`) |
| Scratch kernels / probes | `$B/tlx_ports/` |
| fbtriton source (tlx.ops) | `$B/fbtriton/third_party/tlx/ops/kernels/` |
| This handoff | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2/handoff-muse-fused-splitk/` (`scripts/`, `state/`) |

Note: `/tmp` on this host has been wiped before; the analysis scripts that lived there are copied into `scripts/`.

## 3. The PR

- Draft PR: https://github.com/sgl-project/sglang/pull/55498 — "[Perf] [AMD] muse-spark: Fuse the split-K QKV and
  router/pooler GEMMs with their epilogues". Pushed from remote `plotfi` (https://github.com/plotfi/sglang).
  Body: `state/pr_body.md`. Commit file list: `state/pr-commit-stat.txt`.
- Keep it **draft** until the TLX-loop stall question (section 6) is settled. Pending decision for the user: flip
  `SGLANG_USE_TLX_SPLITK_LOOP` default to `False` (ship fused kernels on the Triton loop, keep the flag for A/B).
  Not done yet — ask before pushing.

Files in the commit (paths under `sglang-muse-utlx39/`):
- `python/sglang/srt/environ.py`: `SGLANG_USE_TLX_SPLITK_LOOP = EnvBool(True)` (~line 1087, next to
  `SGLANG_USE_TLX_ROUTER_GEMM`), `SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK = EnvBool(True)` (~line 2446).
- `python/sglang/kernels/ops/gemm/splitk_tile.py`: `triton_splitk_partial` (the Triton loop, line 24), `wait_stores`
  (inline asm `s_waitcnt vmcnt(0)`), `tlx_available`, `use_tlx_loop` (line 76), `lds_bases`, `fused_splitk_supported`
  (gfx950, >=32 CUs), `fused_splitk_enabled`, `tile_counters` (per device+stream, zeroed int32, reset by last user).
- `python/sglang/kernels/ops/gemm/tlx_splitk.py`: `tlx_splitk_partial` (the TLX loop, line 34): NB padded swizzled LDS
  buffers, `buffer_load_to_local`, async commit/wait groups, `local_load`, `tl.dot`; launch with `num_stages=1`.
- `python/sglang/kernels/ops/attention/qkv_proj_qk_norm_rope_cache_fused.py`: `_qkv_fused_kernel` (QKV+gate split-K
  + QK-norm/RoPE/FP8 cache epilogue), m <= 32. Loop branch at :168-189, configs :35-36, host :268-280, :317.
- `python/sglang/kernels/ops/moe/joint_router_pooler_topk_fused.py`: `_joint_fused_kernel` (router+pooler split-K +
  top-8 routing, 4096-wide norm, optional MXFP4), m in {8, 16}. Loop branch :187-208, configs :45-46, host :304-315,
  :342.
- Hooks: `kernels/ops/attention/qk_norm_rope_cache.py` (in `qkv_proj_qk_norm_rope_cache`) and
  `kernels/ops/moe/router_pooler_topk.py` (split-K `else:` branch of `joint_router_pooler_topk`).
- Test: `test/registered/kernels/ops/gemm/test_muse_spark_fused_splitk.py` (84 bitwise tests, both loops; NaN-poisoned
  partials). Bench: `test/manual/kernels/bench_muse_spark_fused_splitk.py` (cold L2, 8 weight copies, graph replay).

Design essentials: last-of-8 split programs (atomic ticket, `.wt` stores + `s_waitcnt vmcnt(0)` + barrier +
relaxed gpu-scope atomic; reader uses `.cv`) runs the epilogue — no spinning except the joint kernel's level-2 (<=20
programs). Bitwise equality with the two-launch path comes from reproducing gfx950 reduction orders as explicit chains
of size-2 `tl.sum`s (QKV split sum pairs04 tree; norm 16 lanes x4 then xor 8/4/2/1; joint pooler pairs01 tree; router
pairs04; joint 4096 norm via layout clone). Router argmax as `tl.max` + `tl.min(where(==best, n, 256))`.

## 4. Uncommitted state in the worktree (do NOT commit)

- `python/sglang/kernels/ops/gemm/_splitk_shadow_debug.py` (untracked) + hooks in `qk_norm_rope_cache.py` and
  `router_pooler_topk.py`. Gated by `SGLANG_DEBUG_SPLITK_SHADOW=1` (off by default): runs the two-launch reference next
  to each fused call (skipped during graph capture) and logs `SPLITK SHADOW MISMATCH`. Copies: `state/`.
  Remove before any commit: `git checkout -- python/sglang/kernels/ops/attention/qk_norm_rope_cache.py
  python/sglang/kernels/ops/moe/router_pooler_topk.py && rm python/sglang/kernels/ops/gemm/_splitk_shadow_debug.py`
  (re-apply with `git apply state/uncommitted-shadow-debug.patch`).
- `python/pyproject.toml` is modified by the environment setup, not by this work. Leave it out of commits.
- (The lagged-refill TLX loop fix from section 6b is committed and pushed: 99d7b40290 on PR #55498. See
  `tlx_loop_fix.md`.)

## 5. Results so far

Kernel A/B (MI355X, graph replay, cold weights), us:

| site | rows | two-launch | fused Triton | fused TLX |
|---|---|---|---|---|
| QKV | 8 | 12.71 | 10.87 | 11.19 |
| QKV | 32 | 20.41 | 12.94 | 13.85 |
| joint | 8 | 21.22 | 19.86 | 21.90 |
| joint | 16 | 21.83 | 21.03 | 22.87 |

End-to-end random-ids 2048/512 (`/tmp/muse-e2e-ab/run-1204-1808`, may be wiped), tok/s: baseline 236.5/258.9/456.6,
triton 226.6/336.4/553.0, tlx 143.4/349.1/556.1 at c=1/2/4. TLX c=1 had lower accept length (3.18 vs 4.20) and
different outputs; unexplained.

Shahnameh profiles (183,774 prompt tokens, 2,000 completion, `max_tokens` 2000; sampling is NOT deterministic run to
run — reasoning length varies 349..2000 even on bitwise-equal paths, so step counts are not an accuracy signal):

| run (muse-prof/shahnameh_full_*) | loop | span | span/step | collective time in calls >1 ms (rank 0) | worst call |
|---|---|---|---|---|---|
| run1 | original two-launch | 17.6 s | 407 us | 1.4 s | 4 ms |
| run2 | TLX | 31.0 s | 623 us | 14.1 s | 3,506 ms |
| run_control | Triton | 16.8 s | 369 us | 1.2 s | 29 ms |
| run_bad_question | TLX | 27.9 s | 630 us | 11.5 s | 1,553 ms |
| ab1204-2155_1_tlx | TLX | 31.2 s | 698 us | 14.7 s | 1,452 ms |
| ab1204-2155_2_triton | Triton | 17.0 s | 362 us | 1.0 s | 13 ms |
| ab1204-2155_3_tlx | TLX | 32.9 s | 750 us | 16.9 s | 3,282 ms |
| ab1204-2155_4_triton | Triton | 23.2 s | 472 us | 5.1 s (311 calls 5-100 ms, none >100 ms) | 47 ms |

Collective calls by duration (rank 0): Triton runs never exceed 100 ms (run 4 had a milder burst of 311 calls at
5-100 ms); every TLX run has calls of 100 ms - 3.5 s (ab#1: 18 such calls, 12 s). Untraced ab#4 (Triton):
17.2/16.4/15.6 s. The A/B finished 22:40; GPUs released.

Unprofiled request times from the A/B (`muse-prof/ab_stalls_1204-2155/*.untraced.txt`): TLX run 1 16.5/16.7/16.4 s, run 3
16.5/16.6/17.3 s; Triton run 2 16.5/16.3/20.0 s (one 3.5 s outlier on the Triton loop).

GPU-time share, Triton-loop control run (133.1 s summed): TLX 39.3%, Triton 17.2% (fused kernels 8.7% of that),
TLX+Triton 56.5% (79% of non-comm), comm 28.3%, "triton?" 7.8% = actually FlyDSL attention (`muse_extend_fly`,
`muse_verify_fly`), CK/aten/hipBLASLt/other 7.4%.

## 6. Collective-stall investigation (main open question)

Finding: with the torch profiler on, every TLX-loop run shows multi-second stalls in collectives (aiter
`cross_device_reduce_2stage`, `ar_ll_gfx9`, and NCCL), every non-TLX run is clean. Without the profiler, no TLX
penalty seen yet (n=3 each).

Established:
- Median/p99 collective latency is unchanged; the extra time is a few calls of 50 ms .. 3.5 s.
- Fused kernels themselves never slow (p99 14-24 us), no scratch, no spills (checked compiled builds: TLX QKV LDS
  63,296 B at m<=16 and 75,968 B at m=32; Triton <= 50,624 B; VGPR 40-66).
- Stall shapes: (a) all 8 ranks in the same collective, one rank late because its host sat in a single
  `hipGraphLaunch` call (845 ms, TP6, run_bad_question) with its GPU idle; (b) run2's 4 s stall: ranks 1/4/5 stayed
  inside `ar_ll` 3.6-4.0 s after ranks 0/2/3/6/7 left it.
- Ruled out: aiter AR protocol (NCCL stalls too), queue evictions (dmesg bursts only at server restarts), page faults
  (only helloguo's 19:11 test), scratch reallocation, JIT compile, a slow rank's compute.
- Unknown: why `hipGraphLaunch` blocks / why TLX-loop builds trigger it under the profiler.

Scripts (in `scripts/`): `stall_stats.py DIR` (rank-0 stall summary), `stuck_ranks.py RUNSUFFIX` (per big stall,
which collective each rank was in; edit the glob prefix), `stall_window_ranks.py` (idle rank + its CPU frames in the
biggest stall), `ab_stalls.sh` (alternating A/B driver; copy lives in `$B/tlx_ports/`).

### 6b. rocprofv3 experiments (2026-12-08) — the stall is NOT TLX-specific and NOT kineto-specific

Server traced with rocprofv3 (kernel + HIP runtime trace), no torch profiler, collection only during each request
(`$PROF_DIR/rp_region_1208-rp2/{1_tlx,2_triton,3_tlx,4_triton}`, `rp_region_1208-rp3/1_tlx`; 2 traced requests each):

| server | loop | traced req (s) | worst collective per req | stalls > 100 ms |
|---|---|---|---|---|
| rp2/1 | TLX | 21.6 / 23.1 | 2.67 s / 2.70 s | 2 / 7 |
| rp2/2 | Triton | 17.0 / 22.0 | 0.12 s / 0.82 s | 1 / 14 |
| rp2/3 | TLX | 24.3 / 29.5 | 2.74 s / 3.0 s | 9 / 13 |
| rp2/4 | Triton | 16.9 / 16.7 | 9 ms / 67 ms | 0 / 0 |
| rp3/1 | TLX | 16.2 / 16.7 | 10 ms / 55 ms | 0 / 0 |

Same server with collection paused: 16.1-20.2 s. So: stalls come and go per server instance, on both loops; TLX had
more / longer ones in this small sample (2 of 3 TLX servers vs 1 of 2 Triton), the earlier "TLX 4/4 vs Triton 0/4"
correlation is much weaker than it looked.

What a stall is (all 8 ranks traced): the aiter all-reduce (`cross_device_reduce_2stage` after the tlx.ops mm GEMM
`_register_kernel_impl`, or `ar_ll_gfx9` after MoE `_finalize_kernel`) runs alone on the GPU (no kernel on any other
queue), spinning. Either (a) one rank enters late because its GPU sat idle mid-graph (e.g. TP1 idle 291 ms between
`_reduce_norm_gate` and the next GEMM: the next packet was not submitted = host-side stall), or (b) all enter together
and leave 0.4-2.7 s apart.

Correlate: the stalled server instances, and only those, logged amdgpu `Freeing queue vital buffer ..., queue evicted`
during requests (bursts of 6 at 16 ms spacing; dmesg raw time lines up with the monotonic rocprof clock) — but most
individual stalls have no such event within +-0.5 s, so it is a common-cause symptom, not the per-stall trigger.
Candidate external cause: `dynolog` (root, PID 376367) holds a KFD context on all 8 GPUs with `--enable_rdc=true`
(AMD RDC telemetry, may sample device counters). Not proven.

Kernel counters (rocprofv3 --pmc, `scripts/rocprof/pmc_driver.py` + `pmc_summary.py`; data
`$B/tlx_ports/rocprof/pmc*`): TLX and Triton fused kernels have identical DRAM / L2 / atomic traffic. TLX loop has LDS
bank conflicts (~442k / dispatch QKV, ~590k joint, vs 0 Triton; ~40% of LDS-active cycles) from the borrowed
`_wg_swizzled_offset_bases` layout, and the joint TLX kernel issues 4x the SALU and 1.6x the VMEM-read instructions.

LDS layout experiment (2026-12-08, uncommitted, worktree reverted): the source is `tlx_splitk.py:29-31`, which reuses
fbtriton's tlx.ops mm `_wg_swizzled_offset_bases` (`fbtriton/third_party/tlx/ops/kernels/mm/gfx950.py:2492`, vendored
identically at `sglang/kernels/tlx_ops/kernels/mm/gfx950.py:2473`). Its bit order (contiguous bits, then row bits
>= 4, then row bits 0-3) only separates 16 consecutive MFMA rows into different 512-element pad intervals when
`log2(K_tile) + log2(rows) - 4 >= 9` (true for the mm kernel's 128x64 / 64x128 tiles); for the split-K A tile
[16, 128] it puts rows 0-3 in the same banks. Model: `scripts/rocprof/lds_conflict_model.py` (64 banks, 8-lane
ds_read_b128 phases; reproduces QKV m=32's 296k exactly). Tried bases "16 B K vector, rows 0-2, rest of K, rest of
rows" (`$B/tlx_ports/lds_layout_experiment/`):
- on A and B: 84 bitwise tests pass, but 18-37% slower (B rows interleaved per 8 lanes = uncoalesced weight loads).
- A only: QKV<=16 conflicts 442k -> 147k and LDS-active cycles 740k -> 445k (= Triton), but no measurable wall-time
  change (11.0-11.4 us both); QKV m=32 (296k) and joint (590k) unchanged.
Conclusion: bank conflicts are real but NOT the cause of the ~1 us TLX gap (the loop is HBM-bound); joint's
conflicts do not depend on the operand layout at all.

The actual gap (AMDGCN, `state/loop_mix.py`): Triton fully unrolls the K loop (32 MFMAs straight-line, 9
s_barrier for 8 K tiles, both builds use buffer_load...lds). The TLX loop was rolled (2 MFMAs per iteration plus
~25 SALU of `% NB` index math) and had TWO workgroup barriers per K tile: RAW after async_load_wait_group, and WAR
before refilling the buffer that was local_loaded one step earlier. BK 128/256 are worse (`state/tlx_launch_sweep.py`).
Fix, `state/lagged_refill.patch` (committed 2026-12-08 as 99d7b40290, write-up in `tlx_loop_fix.md`): static_range
(fully unrolled) and refill the buffer of tile kt-1 (read before the previous RAW barrier, so no WAR barrier;
one tile less prefetch at the same NB). 84 bitwise tests pass. Shipped configs, TLX/Triton: QKV m8 1.035 -> 0.983,
m16 1.037 -> 0.997, m32 1.056 -> 1.037, joint m8 1.087 -> 1.052, joint m16 1.051 -> 1.022 (BK=64 NB=3 QKV: 0.978).
Remaining joint gap ~0.5-1 us: not yet explained.

rocprofv3 gotchas on this stack (venv rocprofv3 1.3.2, matches torch's HIP 7.14):
- Plain `rocprofv3 -- python ...` segfaults in `llvm::SmallPtrSetImpl` once Triton loads: its LD_PRELOADed
  rocprofiler-sdk pulls ROCm's `libLLVM.so.23` into global scope and libtriton's LLVM symbols bind to it. Use
  `scripts/rp_nopreload.sh` (drops LD_PRELOAD, registers the tool via ROCP_TOOL_LIBRARIES).
- `--attach` does not work: libtorch links rocprofiler-sdk, so rocprofiler-register never starts the attach thread.
- `hipProfilerStart` does not open `--selected-regions`; roctx does. `scripts/rocprof/rpctl/sitecustomize.py` (on
  PYTHONPATH) resumes / pauses on a control file and on "x" exits via `ctypes.PyDLL(None).exit(0)` (must hold the GIL,
  else processes abort mid-write). SIGTERM loses the trace. `rp_region_ab.sh` SIGSTOPs the non-scheduler processes
  first (else sglang's parent-death handling kills the schedulers mid-write).
- Analysis: `rp_stalls.py RUN` (per rank/request), `rp_why_late.py RUN` (late rank, idle gap, overlapping HIP calls),
  `rp_concurrent.py`, `rp_stall_detail.py`, `rp_stalls_vs_dmesg.py MIN_MS RUN...`. ~6 GB of CSV per server.

## 7. Attention: replacing the FlyDSL kernels with TLX/Triton (user's next ask)

The kernels running on gfx950 are `kernels/ops/attention/muse_verify_flydsl.py` (`muse_verify_fly`, full-layer verify,
2.7%) and `muse_extend_flydsl.py` (`muse_extend_fly`, full-layer prefill, 5.2%). The profiler's attribution to
`*_gfx1250.py` is a name-match error. Existing fallbacks: `SGLANG_ROCM_MUSE_VERIFY_FLYDSL=0` -> Triton
`gqa_verify_splitkv_2kv`; `SGLANG_ROCM_MUSE_EXTEND_FLYDSL=0` -> Gluon `muse_extend_gluon` (already used for sliding
layers). Dispatch: `srt/layers/attention/aiter_backend.py` (~1055-1100, ~2035-2075, ~430-490).

fbtriton `tlx.ops` (not in the installed Triton; sglang vendors a subset under `sglang/kernels/tlx_ops/`):
- `paged_attn/gfx950_decode.py` (`tlx.ops.paged_attention_decode`): FP8 e4m3 KV w/ per-tensor scales (+ optional FP8
  Q), GQA, D64, page 16 or 64, query_length 1..8 (spec verify), sliding windows, SGLang NHD layout; phase 2 can fuse
  RMSNorm x sigmoid gate (`out_gate`). Candidate to replace `muse_verify_fly` + `_swa_verify_partials` +
  `_reduce_norm_gate` (~5.5%). Numerics differ from Muse's exact-BF16 verify: needs tolerance checks.
- `paged_attn/gfx950_prefill.py` (`paged_attention_prefill`): paged FP8 KV, cached prefix, causal, GQA, D64, window,
  SGLang layout — but BF16/FP16 Q only. Muse prefill is FP8 Q x FP8 K / FP8 P x V (2x MFMA rate). Gap: add FP8 Q/P to
  it, or port `muse_extend_gluon.py` to TLX.
- Also: `flash_attn/gfx950.py` (dense MHA, D64/128), `flash_attn_varlen/gfx950.py` (D128), MXFP8 variants.

Fusion view: no whole-model single kernel (two cross-GPU all-reduces per layer). Next fusions after attention is
TLX/Triton: verify reduce+norm-gate into the o_proj GEMM prologue; QKV->attention via the ticket handoff.

## 8. Next steps (in order)

1. DONE: A/B runs 1-4 collected (section 5). Profiled: TLX 4/4 with 100 ms - 3.5 s stalls, Triton 0/4 above 100 ms
   (one Triton run with a milder 5-100 ms burst). Unprofiled: no difference between loops (15.6-17.3 s, one 20.0 s
   Triton outlier).
2. Ask the user: flip `SGLANG_USE_TLX_SPLITK_LOOP` default to False on the PR branch? Then comment results on PR #55498.
   (2026-12-08 rocprofv3 runs, section 6b: the stall also hits the Triton loop and comes and goes per server instance,
   so it is weak evidence against TLX; the ~1 us kernel gap is the real TLX cost, and it is not the LDS bank
   conflicts, see 6b.)
2b. Stall root cause: find the process behind the `queue evicted` messages / test the dynolog RDC hypothesis (needs
   root or the machine owner: stop dynolog for one A/B pair, or check RDC's sampling config). TLX gap: ISA-level
   look at the joint kernel (conflict source, BK=64 instruction overhead).
3. Optional stall follow-ups: longer unprofiled A/B (20-30 requests per loop, tail latency); TLX loop on one kernel at
   a time (needs a temporary debug switch); `AMD_LOG_LEVEL=3` to see what `hipGraphLaunch` waits on; dump and diff the
   AMDGCN of the four builds (QKV/joint x Triton/TLX) for the user.
4. Attention: vendor `paged_attn` into `sglang/kernels/tlx_ops`, microbenchmark verify vs `muse_verify_fly` +
   `_reduce_norm_gate` at Muse shapes (1-4 requests, 2k-190k context, cold L2), numerics check, then env-flag A/B and
   profile. Then prefill (BF16 TLX vs FlyDSL vs Gluon, then FP8 Q/P).
5. Older backlog: fuse `_align`/`_finalize` into the MoE GEMM; norm-kernel check (TLX norm 4.9 us vs Triton
   `_fused_norm_residual` 8.9 us).

## 9. Working notes / gotchas

- Start a server for experiments: `SGLANG_USE_TLX_SPLITK_LOOP=0|1 $KIT/start_server.sh` (adds TLX boundary norm +
  router GEMM + admin key); profile with `$KIT/trace_shahnameh.sh RUN_NAME`; stop with `$KIT/stop_server.sh -y`.
- `--disable-cuda-graph` is gone in SGLang 1.0: use `--disable-decode-cuda-graph --disable-prefill-cuda-graph`.
- `/start_profile` needs the admin key (401 otherwise).
- Check GPUs are free before using them (`rocm-smi --showmemuse`); the user may have a server up.
- Tests: `pytest test/registered/kernels/ops/gemm/test_muse_spark_fused_splitk.py` (84 pass).
- sglang conventions: env vars in `Envs` (`environ.py`), `.get()` / `.override()`; ruff 0.15.1; don't run isort via
  uvx (misclassifies aiter). PR bodies/commits end with the attribution lines from the system reminder.

## 10. TLX all-reduce port (2026-12-08, committed and pushed as 78417a7db9 on PR #55498, flag off by default)

Goal: replace aiter / FlyDSL collectives with fbtriton tlx.ops ones (user: skip Triton collectives). Muse TP8 profile:
`ar_ll_gfx9` 14.1% (MoE output 8x4096 = 64 KiB; avg 50 us is mostly rank skew), `cross_device_reduce_2stage` 3.3%
(o_proj 8x8192 = 128 KiB), `allgather_vec` 2.2% and `reduce_scatter_split_first_dim` 0.2% (prefill / SP; no TLX kernel
exists). No FlyDSL collectives on the path; 1stage never ran. aiter TP8 dispatch: <= 64 KiB LL, < 80 KiB 1stage, else 2stage.

Done: vendored fbtriton `third_party/tlx/ops/kernels/allreduce/{__init__,_ipc,gfx950}.py` at cd42038814 into
`kernels/tlx_ops/kernels/allreduce/` (README table updated); wrapper `srt/distributed/device_communicators/tlx_all_reduce.py`
(one-stage kernel on the caller's tensor: it only reads its own input, so no copy and no graph-buffer registration);
`parallel_state.py` method "tlx" ahead of "ca"; env `SGLANG_USE_TLX_ALLREDUCE` (default False) and
`SGLANG_TLX_ALLREDUCE_MAX_BYTES` (128 KiB). Stress test passes at TP4 and TP8 (`tlx_ports/allreduce/stress_tlx_wrapper.py`).

TP8 bench (`tlx_ports/allreduce/bench_ar_vs_aiter.py`, graph replay, us/call slowest rank): 64 KiB aiter 8.2 vs TLX
one-stage 5.1; 128 KiB aiter 7.05 vs one-stage 6.45 vs two-stage on registered input 5.3 (with copy-in 7.5); >= 192 KiB
one-stage loses. A two-stage that copies its input into staging inside the kernel (`tlx_two_stage_staged_experiment.py`)
costs as much as copy-in (7.8 us at 128 KiB): rejected. Next: zero-copy two-stage needs aiter-style graph-buffer
registration (device pointer table filled after capture); TLX all-gather / reduce-scatter kernels for prefill.

Server run with SGLANG_USE_TLX_ALLREDUCE=1 (`muse-prof/shahnameh_full_tlx_allreduce_12_8`, log `server_tlx_ar_12_8b.log`):
ar_ll_gfx9 and cross_device_reduce_2stage replaced by `_one_stage_kernel` (8 2stage calls left, > 128 KiB); coherent
output. TP0 per-call durations: baseline ar_ll p10/p25/p50 8.0/20.2/48.0 us, 2stage 7.6/8.1/9.0; TLX one-stage (both
sites) 6.4/7.4/8.9 with p90 71 us. Sums per call are rank-skew dominated (27.7 vs 26.9 us), and span per all-reduce call
is unchanged (~165 us), so no measurable end-to-end gain from the kernel alone. Sampling is not greedy, so the two runs
decode different tokens. Gotcha: the shell env carries a stale SGLANG_ADMIN_API_KEY; run trace_shahnameh.sh with
`env -u SGLANG_ADMIN_API_KEY`.

Committed 78417a7db9 (vendored files, wrapper, parallel_state "tlx" method, two env vars, and
`test/manual/kernels/bench_tlx_allreduce.py` = the bench without the rejected staged experiment). PR title and
description updated. User's run `muse-prof/shahnameh_full_run_bad_new_12_8_2` (flag on): TLX 57.5% of GPU time incl.
the all-reduce (18.3%, mostly rank-skew wait); Triton family (TLX + Triton + Gluon) 75.8% of all, 79.2% excluding
collectives; rest = FlyDSL 7.7, RCCL 7.0, CK 2.8, ATen 2.5, aiter/sgl HIP 2.4, hipBLASLt 1.2, runtime 0.7.
Shared machine: a recurring `sigrid_remote_p` job (another namespace, not killable from here) takes 30-99 GB of one GPU
and makes TP8 server starts fail (memory imbalance check or OOM on HIP device 0 = rocm-smi GPU[3]).

## 11. FlyDSL attention -> TLX (2026-12-08, uncommitted in the worktree)

Vendored fbtriton `third_party/tlx/ops/kernels/paged_attn/{__init__,gfx950_decode,gfx950_prefill}.py` at 3f8e042fe9
into `kernels/tlx_ops/kernels/paged_attn/` (README table not yet updated).

Verify (full layers, `muse_verify_fly`): `kernels/ops/attention/muse_verify_tlx.py` + env `SGLANG_ROCM_MUSE_VERIFY_TLX`
(default False) + kernel name `full_tlx` in `aiter_backend.py` (checked before `full_fly`, no deferral so the model
runs its normal o-norm gate). The upstream auto plan for query_length 8 takes the LDS path and is 1.2-2.5x slower than
FlyDSL; the wrapper forces direct_kv, block_n 256, 4 warps, splits ~512 programs (swept at 1x190K/4x131K/8x32K).
Graph-replay bench (`tlx_ports/attention/bench_verify.py`, TP8 2 KV heads, L2 flushed): TLX/FlyDSL 0.80-1.20x
(1 request any context 0.80-1.02x; 2-8 requests at 32K+ 1.07-1.20x). Accuracy equal (both at the BF16 rounding of an
fp32 reference, incl. mixed lengths 8..190K). Not yet run in the server.

Prefill (`muse_extend_fly`, FP8 Q/P, 16384-token chunks): the vendored TLX `paged_attention_prefill` takes BF16 Q only
and is ~4.5x slower at every prefix (455 vs 2083 us at prefix 0, 9.5 vs 43.5 ms at 168K; `bench_extend.py`), more
accurate (rel-L2 2e-3 vs 2.4e-2). Replacing FlyDSL here needs a new FP8 (Q x K, P x V) TLX prefill kernel.

Prefill, continued: new `kernels/ops/attention/muse_extend_tlx.py` = TLX port of `muse_extend_gluon.py` (FP8 Q x K and
FP8 P x V on the 32x32x64 f8f6f4 MFMA via `tl.dot_scaled(..., None, "e4m3", ...)` on pinned
`amd_mfma_layout([32,32,64])` / k_width-32 operands; plain `tl.dot` with those pinned layouts fails to legalize) plus
the FlyDSL row sum on the matrix core (ones @ P, `sum_mfma=True`), which makes it agree with FlyDSL to ~1e-5 rel-L2.
Env `SGLANG_ROCM_MUSE_EXTEND_TLX` (default False), full layers only, ahead of FlyDSL in `aiter_backend.py`.
Per 16K chunk (MI355X, 2 KV heads): 1.21-1.33x FlyDSL (gluon 1.28-1.46x); knob sweep (tile 64/128/256, wpe 1-3,
warps 4/8) found nothing better than tile 128 / wpe 2 / 4 warps. Interior loop per 128-key tile: 8 MFMA, 65 exp,
~225 VALU (32 pk_fma, 32 fp8 pack, 31 max3, ~45 adds before sum_mfma, 16 pk_mul + 27 accvgpr moves for the rescale);
the compiler already emits buffer_load...lds, ds_read_b64_tr_b8, v_max3, v_pk_fma. Remaining gap: FlyDSL's lazy
rescale (needs a program-uniform branch = cross-warp reduce in Triton). Tests: `tlx_ports/attention/test_extend_tlx.py`
(mixed batches, 1-token chunks, window 2047). Gotcha: importing the uTLX plugin before FlyDSL breaks FlyDSL's later
MLIR GPU-launch translation (assert in SelectObjectAttr.cpp); import FlyDSL modules first in standalone scripts.
Server runs with SGLANG_USE_TLX_ALLREDUCE=1 SGLANG_ROCM_MUSE_VERIFY_TLX=1 [SGLANG_ROCM_MUSE_EXTEND_TLX=1]:
- `tlx_verify_12_8` (AR + verify): 129.1 s GPU, 167 us GPU per AR call; full-layer verify 39.4 us/call (TLX partition
  28.3 + reduce 4.8 + separate rms_norm_gate 6.3) vs FlyDSL 42.6 (37.8 + merged reduce_norm_gate share). Follow-up: use
  the TLX decode's out_gate fused norm-gate to drop the separate rms_norm_gate launch.
- `tlx_attn_12_8` (all three): request 51.3 s, 400.8 s GPU: _one_stage_kernel avg 347 us = ~300 calls/rank > 1 ms
  (56 > 100 ms), late rank varies (all 8 take turns), i.e. the 12/04-style collective stalls; the analyzer's stall
  table misses them because it does not list _one_stage_kernel as a collective. Same server, second request
  (`tlx_attn_12_8_b`): 17.6 s, 138.6 s GPU, 165 us per AR call (normal). TLX extend 5.6 ms/chunk in-server vs FlyDSL
  4.5 ms (+~1.7 s GPU per request); verify unchanged.
Gap analysis (2026-12-09): `tlx_vs_flydsl_attention_gap.md`, which covers:
- Prefill counters: TLX has 1.47x the VALU instructions, 4x the LDS bank-conflict cycles, and 2 vs 3 waves (238 vs 156 regs).
- A grid-order fix worth 10-14% at short prefixes.
- Lazy rescale, LDS swizzle and sched barriers can't be expressed in the uTLX plugin; fbtriton TLX has them natively.
- Verify: the TLX kernel is faster in the server; it only loses the separate norm-gate launch.

## 12. Per-kernel TLX disparity notes (2026-12-09, uncommitted)

`sglang-muse-utlx39/python/sglang/kernels/tlx_ops/perf_notes/`: README.md (parity table), splitk_loop_vs_triton.md,
allreduce_vs_aiter.md, paged_attn_verify_vs_flydsl.md, paged_attn_prefill_vs_flydsl.md, utlx_from_fbtriton.md (what
to port from fbtriton into uTLX, ranked). tlx_ops/README.md now lists paged_attn (3f8e042fe9, identical to upstream)
and perf_notes/. New experiment: pinning swizzled K/V layouts in uTLX local_alloc (tlx_ports/attention/gap/ab_swz.py)
compiles and is correct but 5-10% slower.

## 13. uTLX attention parity work (2026-12-09, local commit, not pushed)

- **triton-ext:** `sglang-muse-setup/muse-sglang-mi355x/triton-ext`, branch `plotfi/utlx-attn-parity`, commit c534852,
  on origin/main 782a4ba (fetched 12/09).
  - Adds `tlx.wave_vote`: a wave-local `warp_any` / `warp_all`, lowered by `utlx_lower_wave_vote` after AMD to-LLVM.
  - `warp_predicate` becomes a wave-skipping branch.
  - rocdl sched / iglp hints; `assume_uniform` as readfirstlane.
  - The cache key now includes `libutlx.so`'s digest.
  - Tests: `test/test_amd_wave_ops.py`; full suite 206 passed.
- **Build:** `utlx-attn-parity/build_utlx_rocm.sh VERSION`.
  - Builds against `~/.cache/utlx-build/triton-rocm-3.9.0`, with LLVM in `~/.cache/utlx-build/home/.triton/llvm`.
  - Wheel: `utlx-attn-parity/dist/triton_utlx_rocm-3.9.0.post7+attnparity-*.whl`.
  - Installed into sglang-utlx39-venv on 2026-12-09, replacing post6.
  - Post6 backup: `utlx-attn-parity/backup-post6/triton_utlx_rocm-3.9.0.post6-installed.tgz`; untar into site-packages after
    `pip uninstall triton-utlx-rocm`.
- **sglang `muse_extend_tlx.py` (uncommitted):** lazy rescale on `warp_any`, longest-first grid, `l_fresh`,
  `amdgpu-agpr-alloc=0,0`, 3 waves when the vote is wave-local.
  - New uTLX: 1.05-1.10x FlyDSL. Post6: 1.14-1.29x.
  - Experiments: `utlx-attn-parity/ext_var.py` + `ab2.py`.
- **Verify:** unchanged (1.03-1.21x in graph replay at 2+ requests and 32K+). The fix is a Muse-specific verify
  kernel.

## 14. Commits, pushes and PRs (2026-12-09 evening)

- **sglang PR #55498:** two new commits pushed. Title and description updated.
  - 743219e7e4: TLX attention (verify + prefill, flags off by default).
  - 3f84f1c878: `perf_notes`, including `wins_and_losses.md` and `TODO.md`.
- **triton-ext:**
  - **Accident:** the uTLX commit c534852 was pushed directly to triton-lang/triton-ext `main`. The checkout has
    `push.default=upstream` and the branch tracked `origin/main`; plotfi is a repo admin, so the ruleset was
    bypassed. It was a fast-forward and nothing was lost; CI on `main` passed.
  - **Review PR:** at the user's request, https://github.com/triton-lang/triton-ext/pull/200 (branch
    `plotfi/utlx-attn-parity`) reverts it (b52c4fc) and reapplies it unchanged (03bfdba). The net diff is empty;
    review 03bfdba.
  - **Rule:** in that checkout, always push with an explicit refspec (`git push origin HEAD:refs/heads/<branch>`),
    and create branches with `--no-track`.

## 15. TLX sequence-parallel collectives (2026-12-09 night)

- **fbtriton draft PR #5744** (fork branch `plotfi/tlx-ops-collectives`, worktree `$B/fbtriton-collectives`):
  - Ops: `tlx.ops` `all_gather`, `all_to_all`, `reduce_scatter`, pull-based, on the `all_reduce` workspace.
  - Tests: pass at world 2/4/8 under uTLX.
  - Speed at TP8 (TLX / RCCL): 0.48-0.88x, except large (16 MB/rank) all-gathers at 1.46x.
- **triton-ext PR #201** (branch `plotfi/utlx-volatile-loads`): stock `ConvertToBufferOps` erased the volatile
  spin-wait loops, so every fbtriton collective (`all_reduce` included) raced under uTLX. The PR hides volatile loads
  from that pass.
  - The venv now has `triton-utlx-rocm 3.9.0.post7+attnparity.volatile`.
- **sglang, committed and pushed as 89b9a080eb on PR #55498 (2026-12-10):**
  - Vendored `kernels/tlx_ops/kernels/collectives/`.
  - Flag `SGLANG_USE_TLX_SP_COLLECTIVES` in `sequence_parallel.py` covers the Ulysses all-to-alls, the expert
    reduce-scatter and small gathers.
  - Server A/B: TTFT unchanged (1.45/4.40 s vs 1.46/4.39 s at 62K/166K); the collectives mostly wait on rank skew.
    Details in `perf_notes/sp_collectives_vs_rccl.md`.
- **Scratch:** `utlx-attn-parity/{bench_coll.py,test_sp_paths.py,ttft_ab.py,comm_summary.py,diag_*.py}`, traces in
  `prof_base`, `prof_tlx*`.
