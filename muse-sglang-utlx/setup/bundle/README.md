# SGLang for Muse Spark Open on MI355X (native, no Docker)

How to install and serve **Muse Spark Open 816B-A42B (BF16)** with SGLang on a single
8x MI355X (gfx950) host. The setup uses DFlash2 speculative decoding, FlyDSL MoE experts and
AITER attention, and runs from a plain Python venv against the host ROCm 7.0.2.

This is the exact configuration that served successfully on this host. All revisions are pinned;
see `versions/versions.txt`. `install.sh` was verified with a clean install into an empty `WORKDIR`, followed by
`test_muse_moe_flydsl.py`.

## Contents

| File | Purpose |
|---|---|
| `install.sh` | Builds everything into a venv (about 5 min with warm pip/git caches; longer on a fresh host) |
| `download_models.sh` | Downloads the base model (1644 GB) and DFlash2 draft (9.8 GB) into the HF cache |
| `serve.sh` | Starts the server on port 30000 (TP8/EP8, all 8 GPUs) |
| `test_muse_moe_flydsl.py` | One-GPU check that the FlyDSL MoE kernel matches the Triton backend |
| `aiter-patches/` | AITER patches for Muse Spark, copied from sglang `muse-spark` `3rdparty/amd/muse_spark/` |
| `versions/versions.txt` | Commits and package versions of the working setup |
| `versions/pip-freeze.txt` | Full `pip freeze` of the working venv |
| `versions/aiter-working-tree.diff` | The patched AITER tree as a diff against its pinned commit (reference) |

## Requirements

- 8x MI355X (gfx950), 288 GiB HBM each. BF16 weights take about 205 GB per GPU at TP8.
- ROCm 7.0.2 at `/opt/rocm`, and `python3.12`.
- Rust toolchain in `~/.cargo/bin` (sglang builds Rust extensions).
- About 1.7 TB free under `~/.cache/huggingface` for the weights.
- Network through `fwdproxy:8080`. The scripts set the proxy and Meta's CA bundle for cargo.
- Hugging Face access to `meta-models/Muse-Spark-Open-816B-A42B`: run `hf auth login` once, or export `HF_TOKEN`.

## 1. Install

```bash
./install.sh                        # builds into this folder
WORKDIR=/path/to/dir ./install.sh   # or somewhere else; pass the same WORKDIR to the other scripts
```

What it does, in order:

1. Creates the venv `sglang-rocm-venv` and installs ROCm torch `2.10.0+rocm7.0` from the PyTorch ROCm 7.0 index.
   `rocm-constraints.txt` pins it so later installs can't swap in the CUDA build.
2. Clones `sgl-project/sglang`. It pins `main` at `e838360ffd` for building `sglang-kernel`, and adds a
   worktree `sglang-muse/` at `muse-spark` `a55ab7d5ae`. The MI355 Muse implementation
   (`sglang.srt.rocm_muse_spark`, `MUSE_MOE_BACKEND=flydsl`) exists only on that branch.
3. Clones `ROCm/aiter` at **`4ad9983`**, the pin from the branch's `docker/muse_spark/muse-spark-rocm.Dockerfile`.
   It then applies `aiter-patches/` and installs AITER editable. This also installs `flydsl==0.3.2`.
4. Builds `sglang-kernel` (ROCm AOT kernels) from `sglang/`.
5. Installs `sglang-muse/python[srt_hip]` editable.
6. Replaces the PyPI `triton` that `xgrammar` pulls in with torch's `triton-rocm 3.6.0`.
7. Installs the `amdsmi` Python package from `/opt/rocm/share/amd_smi`.

It's safe to re-run: existing checkouts are reset to the pinned commits.

AITER kernels are JIT-compiled the first time they are used (cached under `aiter/aiter/jit/`), so
the first server start is slow. To compile everything up front instead, set `PREBUILD_KERNELS=1`
when running `install.sh`; that takes hours.

## 2. Download the models

```bash
./download_models.sh
```

This resumes if interrupted. It finishes by checking that all 65 base-model shards and the draft
`model.safetensors` are present. **Don't start the server until it passes.** A partial download
fails during model load.

## 3. (Optional) Smoke-test the MoE kernel

```bash
source sglang-rocm-venv/bin/activate
cd /tmp && HIP_VISIBLE_DEVICES=0 python /path/to/muse-sglang-mi355x/test_muse_moe_flydsl.py
```

Every line should end in `OK` (relative error below 2e-2; we measured at most 2e-3). This checks
the patched AITER, FlyDSL and Triton together without loading 1.6 TB of weights.

## 4. Serve

```bash
./serve.sh                              # all 8 GPUs, port 30000
./serve.sh --context-length 32768       # extra args are passed to `sglang serve`
```

The command it runs:

```bash
SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 MUSE_MOE_BACKEND=flydsl HF_HUB_OFFLINE=1 \
sglang serve --model-path meta-models/Muse-Spark-Open-816B-A42B \
  --tp-size 8 --ep-size 8 --dtype bfloat16 \
  --attention-backend aiter --page-size 16 --mem-fraction-static 0.92 \
  --host 0.0.0.0 --port 30000 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
  --speculative-draft-attention-backend triton --speculative-num-draft-tokens 8 \
  --reasoning-parser muse --tool-call-parser muse
```

Test it once the log reports the server is up:

```bash
curl -s localhost:30000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":256}'
```

## Patches

### Applied: AITER (`aiter-patches/`, from sglang `muse-spark` `3rdparty/amd/muse_spark/`)

| Patch | What it does |
|---|---|
| `01-aiter-fix-page-scatter-vm-fault.patch` | composable_kernel FMHA fix for a VM fault in paged KV scatter |
| `03-plan-b-aiter-unified-attention-3d.patch` | AITER Triton unified attention 3D path used by `SGLANG_USE_AITER_UNIFIED_ATTN=1`. Only the `aiter/**` half is applied; the sglang half is already on the branch |
| `04-aiter-muse-moe-flydsl.patch` | Adds `aiter/ops/flydsl/muse_moe_gemm.py` and `muse_moe_finalize.py`, the kernels behind `MUSE_MOE_BACKEND=flydsl` |
| `experimental/aiter-muse-flydsl-swa-decode.patch` | Not applied. Opt-in "Plan C" sliding-window decode kernel (`ENABLE_PLAN_C=1` for `apply_aiter_patches.sh`, then `SGLANG_MUSE_FLYDSL_DECODE=1`) |

`install.sh` also makes the Dockerfile's two-line `lru_cache` → `cache` edit in
`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py` before patching.

SGLang itself is used unpatched at `muse-spark` `a55ab7d5ae`. The only local change is copying
`pyproject_other.toml` over `pyproject.toml` to get the `srt_hip` extras.

### Not applied: related Muse Spark work in fbsource

No fbsource/fbcode patches are needed for this BF16 setup, and none were used. These diffs carry
Muse Spark + SGLang changes for **other** configurations, mostly built on the
`lmsysorg/sglang-rocm:muse-spark-open` image rather than this native install. They haven't been
tested with this bundle.

| Diff | What it is |
|---|---|
| D129691905 | MI350X reproduction bundle (SGLang + vLLM ROCm). Includes `patches/sglang_fp8/`, a patch to `sglang/srt/rocm_muse_spark/` for the AMD Quark PTPC-FP8 checkpoint |
| D125806780 | Mitra Muse Spark Open SGLang image with LoRA support (`muse_spark_lora.patch`), CUDA or ROCm base |
| D128551496 | Opt-in `MUSE_MOE_BACKEND=tlx` / `MUSE_DENSE_BACKEND=tlx` overlay for gfx950 (alternative to FlyDSL) |
| D118376197 | Docs: SGLang on AMD (ROCm) section in `fbcode/horizon/model/trouble_shooting/Muse_Spark.MD` |
| D129689202 | MI350X MAST launch specs (vLLM, SGLang) |

## Troubleshooting

These are the errors we hit along the way. `install.sh` already handles each of them.

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'aiter.ops.flydsl.muse_moe_gemm'` | AITER is not the `4ad9983` pin with `04-aiter-muse-moe-flydsl.patch` applied. The pin in main's `docker/rocm.Dockerfile` (`285579b`) doesn't work |
| `ValueError: key contains names that are not kernel arguments: ACTUAL_HEAD_DIM` (from `flash_attn_triton_amd/bwd.py`) | PyPI `triton` 3.9 (pulled in by `xgrammar`) overwrote torch's `triton-rocm`. Fix: `pip uninstall -y triton && pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/rocm7.0 triton-rocm==3.6.0` |
| `Failed to import amdsmi with ModuleNotFoundError` | Install `/opt/rocm/share/amd_smi` into the venv (build from a copy; `/opt/rocm` is read-only). Needed for XGMI detection and custom all-reduce |
| `Failed to execute general plugin: sgl_amd_mono` (`No module named 'sglang.srt.monokernels'`) | Harmless, and `install.sh` doesn't install this plugin. It shows up in venvs that also had sglang `main` installed. The plugin only covers DeepSeek V4, GLM and MiniMax models; `pip uninstall sgl-amd-mono` silences it |
| Model-load failures, missing `tokenizer.json`, or `.incomplete` blobs in the HF cache | Incomplete download. Re-run `./download_models.sh` |
| `sglang` sees 0 GPUs / CUDA errors | Wrong venv. A CUDA build of torch can't see AMD GPUs; `serve.sh` activates `sglang-rocm-venv` |
| `--tp-size 8` fails with too few devices | `HIP_VISIBLE_DEVICES` lists fewer than 8 GPUs. `serve.sh` defaults it to `0-7` |
