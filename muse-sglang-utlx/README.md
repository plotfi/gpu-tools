# muse-sglang-utlx: Muse Spark Open on 8x MI355X with SGLang, TLX kernels and uTLX

This directory reproduces the serving environment used for TLX kernel work on Muse Spark Open 816B-A42B. It also
runs the server in two configurations: a **baseline** with no TLX, and **full TLX**. It benchmarks and traces both
with the **Shahnameh** long-prompt workload (184k prompt tokens, 2000 output tokens).

- **Kernels:** fbtriton's TLX kernels, vendored in SGLang as `sglang.kernels.tlx_ops`.
- **Compiler:** PyTorch's stock `triton-rocm` 3.9, extended by the **uTLX** plugin (`pip install triton-utlx-rocm`). No Triton fork is needed.
- **Context:** `CONTEXT.md` has the background, results so far, open questions and rules for picking the work up.

## Layout

| Path | What it is |
|---|---|
| `setup/reproduce-env.sh NEW_ROOT` | Builds the whole environment in a new root, pinned to `setup/pins.env` |
| `setup/pins.env` | The pinned commits and the uTLX wheel (written by `snapshot.sh`) |
| `setup/snapshot.sh [BUNDLE]` | Refreshes `pins.env`, `locks/` and `patches/` from a live tree |
| `setup/locks/sglang-utlx39-venv.txt` | Exact versions of every index package in the server venv |
| `setup/patches/sglang/` | The SGLang branch's commits as `git am` patches, used when GitHub is unreachable; `sglang.tree` is their tree hash |
| `setup/patches/sglang-uncommitted.patch` | Debug-only edits that were uncommitted in the reference tree (applied with `APPLY_UNCOMMITTED=1`) |
| `setup/bundle/` | Files copied into the serving tree: `serve-sglang-utlx39.sh`, `install-sglang-utlx39.sh`, the aiter patches, the FlyDSL-era `install.sh` / `serve.sh` / READMEs from `fbcode/scripts/plotfi/sglang-muse-setup/muse-sglang-mi355x` |
| `setup/download-models.sh` | Downloads the weights into the HF cache |
| `serve.sh baseline\|tlx`, `serve-baseline.sh`, `serve-tlx.sh` | Start the server |
| `bench_shahnameh.sh`, `bench_shahnameh.py`, `bench_summary.py` | Untraced benchmark: TTFT, decode tok/s, total |
| `ab_shahnameh.sh` | Unattended baseline/TLX A/B: start, bench, (trace,) stop, repeat |
| `trace_shahnameh.sh` | Profile one request on all 8 ranks, then analyze |
| `analyze.sh` | Kernel inventory per rank and merged, with backend attribution and a collective-stall report |
| `stop_server.sh` | Stop your sglang processes (asks first) |
| `profiling/` | `kernel_inventory.py`, `merge_ranks.py`, `collective_stalls.py`, `kernel_union.py`, `tlx_candidates.py` |
| `prompts/` | `shahnameh_{full,medium,small}.json` and `make_payloads.py`, which builds them from the public-domain Atkinson (1832) translation |
| `env.sh` | Shared settings: `MUSE_ROOT`, `BUNDLE`, `PROF_DIR`, `PORT`, `KEY_FILE` |

## Requirements

- **GPUs:** 8x MI355X (gfx950), all free. The server uses about 287 GB per GPU at `--mem-fraction-static 0.88`.
- **Host ROCm** in `/opt/rocm` (only `amdsmi` is built from it). Python 3.12. `rsync`, `git`, `openssl`, `curl`.
- **Network:** PyPI, `download.pytorch.org` and GitHub, through `fwdproxy:8080` (the scripts set this). With `SRC_ROOT` pointing at an existing tree on the same host, the git trees come from local clones and GitHub isn't needed.
- **Weights** in `~/.cache/huggingface/hub`: `meta-models/Muse-Spark-Open-816B-A42B` (BF16, 1.6 TB) and `RadixArk/Muse-Spark-Open-DFlash2` (draft). Get them with `setup/download-models.sh` after `hf auth login`.
- **Disk:** about 26 GB: 22 GB venv (mostly the pip ROCm SDK) plus 3–4 GB of git trees. Traces take about 2 GB per traced request.

## 1. Build the environment

```bash
cd muse-sglang-utlx
setup/reproduce-env.sh /home/$USER/muse-utlx        # NEW_ROOT; log in NEW_ROOT/reproduce-env.log
export MUSE_ROOT=/home/$USER/muse-utlx              # the run scripts read this (default: the reference root)
setup/download-models.sh                            # only if the weights aren't cached yet
```

It builds `NEW_ROOT/sglang-muse-setup/muse-sglang-mi355x/` (the "bundle"):

| Piece | State |
|---|---|
| `sglang-muse-utlx39/` | SGLang on `plotfi/muse-fused-splitk-tlx`: sglang main `9caefef` plus the 6 Muse TLX commits (PR sgl-project/sglang#55498). Installed editable. |
| `aiter-utlx39/` | aiter `285579b6` plus `aiter-patches/patches-285579b6`; composable_kernel at its submodule pin |
| `aiter/`, `sglang/`, `sglang-muse/` | The FlyDSL-era trees the bundle scripts expect |
| `fbtriton/` | facebookexperimental/triton main `3b41e4f`: source of `tlx.ops`, and its tests |
| `sglang-utlx39-venv/` | torch 2.15.0+rocm7.14, triton-rocm 3.9.0, triton-utlx-rocm 3.9.0.post8, the pip ROCm 7.14 SDK, aiter (editable), sglang-kernel (built from the tree), sglang (editable) |

| Option (environment) | Default | Effect |
|---|---|---|
| `SRC_ROOT` | `/home/plotfi/tmp-utlx-tests.ofHRpp_part2` | Clone the git trees from this root. Set `SRC_ROOT=` to clone from GitHub. |
| `COPY_AITER_JIT` | 1 | Copy aiter's compiled JIT `.so` files from `SRC_ROOT`, saving about 30 min on the first server start |
| `APPLY_UNCOMMITTED` | 0 | 1 adds the debug-only split-K shadow check; with it, the SGLang tree matches the reference byte for byte |
| `WITH_TRITON_EXT` | 0 | 1 also clones triton-ext (uTLX source) at its pin |
| `ONLY_SOURCES` | 0 | 1 lays down the trees only, without the venv |
| `UTLX_PKG` | from `pins.env` | Try another uTLX wheel, e.g. a local build |
| `FORCE` | 0 | 1 resets trees that have local edits (otherwise it stops and lists them) |

- **Re-running is safe:** it reuses clones and the venv, and won't touch trees with local edits unless `FORCE=1`.
- **The source root is protected:** it refuses to use the reference root itself as `NEW_ROOT`.
- **Pins:** `setup/pins.env`. The venv lock is the same one the reference venv was built from on 2026-11-30; only the uTLX wheel changed since.

## 2. Serve

```bash
./serve-baseline.sh          # = ./serve.sh baseline
./serve-tlx.sh               # = ./serve.sh tlx
```

Both run `serve-sglang-utlx39.sh` (TP8/EP8, DFlash2 with 8 draft tokens, aiter attention, port 30000) with
`--mem-fraction-static 0.88 --watchdog-timeout 3600 --admin-api-key <generated>`. The profiler dir is set to
`$PROF_DIR`, and `PYTORCH_CUDA_ALLOC_CONF` is unset. The two modes set every TLX flag explicitly:

| Flag | baseline | tlx | What it switches |
|---|---|---|---|
| `MUSE_MOE_BACKEND` | `flydsl` | `tlx` | MoE experts (align, gate/up, down, finalize) |
| `SGLANG_USE_TLX_GEMM` | 0 | 1 | Plain BF16 linears (o_proj, draft model) on TLX mm |
| `SGLANG_USE_TLX_SPLITK_LOOP` | 0 | 1 | Main loop of the fused split-K QKV and router/pooler kernels: TLX or Triton |
| `SGLANG_USE_TLX_BOUNDARY_NORM` | 0 | 1 | MoE unpooler GEMM plus the fused norm/residual boundary (decode) |
| `SGLANG_USE_TLX_ROUTER_GEMM` | 0 | 1 | Router GEMM (prefill) |
| `SGLANG_USE_TLX_ALLREDUCE` | 0 | 1 | TLX one-stage all-reduce instead of aiter's custom all-reduce (up to 128 KiB) |
| `SGLANG_USE_TLX_SP_COLLECTIVES` | 0 | 1 | TLX all-gather / reduce-scatter / all-to-all for sequence-parallel prefill |
| `SGLANG_ROCM_MUSE_EXTEND_TLX` | 0 | 1 | Full-layer prefill attention on TLX instead of FlyDSL `muse_extend_fly` |
| `SGLANG_ROCM_MUSE_VERIFY_TLX` | 0 | 1 | Full-layer verify attention on TLX instead of FlyDSL `muse_verify_fly` |

- **Override one flag:** `./serve-tlx.sh SGLANG_USE_TLX_ALLREDUCE=0`.
- **Extra arguments** go to `sglang serve`: `./serve-tlx.sh --context-length 65536`.
- **Not touched:** `SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK` defaults on in both modes, so the baseline runs the fused split-K kernels on the Triton loop. To disable them, add `SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK=0`.
- **Admin key:** written to `$KEY_FILE` (default `$MUSE_ROOT/.admin_key`, mode 600), where the bench and trace scripts read it.
- **Server log:** `$PROF_DIR/logs/server-<mode>-<time>.log`.
- **Startup time:** model load plus graph capture takes about 5–10 minutes.

## 3. Benchmark (no profiler)

```bash
./bench_shahnameh.sh tlx 5             # LABEL N [full|medium|small]; 1 warm-up + 5 timed requests
./bench_summary.py $MUSE_ROOT/muse-prof/bench/shahnameh_full.jsonl
```

- **What a request does:** each request streams after a fresh `/flush_cache`, so it really prefills. TTFT measures the 184k-token prefill; decode tok/s measures speculative decoding.
- **Where results go:** each request appends one JSON line (label, times, tokens) to `$PROF_DIR/bench/shahnameh_<size>.jsonl`, so runs of different servers collect in one file.
- **Sampling isn't greedy:** reasoning length (350–2000 tokens) and acceptance vary run to run. Compare medians over several requests and servers.

**Unattended A/B.** This starts and stops its own servers, and refuses if one is already up:

```bash
./ab_shahnameh.sh                      # baseline tlx baseline tlx; N=3 SIZE=full TRACE=0
TRACE=1 ./ab_shahnameh.sh baseline tlx # also trace and analyze one request per server
```

## 4. Trace and analyze

```bash
./trace_shahnameh.sh tlx_run1          # RUN_NAME [full|medium|small] -> $PROF_DIR/shahnameh_full_tlx_run1/
./analyze.sh $MUSE_ROOT/muse-prof/shahnameh_full_tlx_run1     # rerun any time; rewrites per_rank/
```

`trace_shahnameh.sh` steps:
1. Waits for health.
2. Warms up untraced (TLX kernels JIT on the first use of each shape; `WARMUP=0` skips this).
3. Flushes the prefix cache.
4. Profiles exactly one request.
5. Waits for all 8 rank traces (about 250 MB each; export takes minutes).
6. Runs `analyze.sh` (`ANALYZE=0` skips it).

`analyze.sh` writes these to `per_rank/`:

| File | Contents |
|---|---|
| `merged.txt` | All 8 ranks: backend shares and the top kernels with their definition sites |
| `inventory-TP<r>.txt`, `kernels-TP<r>.csv` | The same per rank |
| `stalls-TP0.txt` | Collective time split into normal calls and stalls (calls over 20 ms) |

Backend labels:

| Label | Meaning |
|---|---|
| `tlx` | Defined under `sglang/kernels/tlx_ops` |
| `tlx-comm` | TLX all-reduce or collectives |
| `comm` | aiter / RCCL collectives |
| `triton` | Other Triton kernels |
| `triton?` | FlyDSL attention (`muse_extend_fly`, `muse_verify_fly`) |
| `ck`, `aten`, `hipblaslt`, `aiter`, `sgl-kernel` | As named |

**Read `stalls-TP0.txt` before blaming comm.** Every collective spins until the slowest rank arrives. On this host, a
few calls of 0.1–7 s, which hit all ranks at once, inflate "comm" in both modes (see `CONTEXT.md`).

## 5. Stop

Ctrl-C in the server terminal, or:

```bash
./stop_server.sh          # lists your sglang processes, asks, SIGTERM, SIGKILL after 30 s; -y skips the question
```

It stops every sglang server you own, so check what's running first.

## Updating the pins

After the reference tree moves (new SGLang commits, a new uTLX wheel), push the SGLang branch, then:

```bash
setup/snapshot.sh /path/to/sglang-muse-setup/muse-sglang-mi355x     # read-only on the tree
git diff --stat setup/ && git add setup/ && git commit
```

## Troubleshooting

- **`start_profile` returns 401/403:** wrong admin key. The key file from `serve.sh` wins over `SGLANG_ADMIN_API_KEY`; for a server started by hand, delete the key file or export the right key.
- **curl to 127.0.0.1 returns 403:** the shell's HTTP_PROXY is sending it to fwdproxy. The scripts use `--noproxy '*'`; add that to your own curl commands.
- **The server dies during trace export:** keep `--watchdog-timeout 3600` (`serve.sh` sets it). Leave `with_stack` off.
- **Startup fails on memory imbalance or OOM:** another job is on a GPU (`rocm-smi --showpids`). `serve.sh` warns about it at start.
- **aiter custom all-reduce fails with `hipIpcGetMemHandle`:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` is set. `serve.sh` unsets it.
- **The first start is slow:** aiter JIT-compiles its modules (`COPY_AITER_JIT=1` avoids it), and TLX/Triton kernels compile on first use (hence the warm-up).
- **`diff` ignores whitespace on the reference host:** it's aliased to `diff -wbBdu`. Make patches with `git diff` / `git format-patch`.
