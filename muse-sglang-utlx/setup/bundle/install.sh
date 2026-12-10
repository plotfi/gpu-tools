#!/usr/bin/env bash
# Install SGLang for Muse Spark Open on MI355X (gfx950) natively, without Docker.
# Mirrors the gfx950 path of docker/muse_spark/muse-spark-rocm.Dockerfile on the muse-spark branch:
#   ROCm torch -> patched AITER (FlyDSL Muse MoE kernels) -> sglang-kernel (ROCm AOT) -> sglang[srt_hip]
#
# Everything lands in WORKDIR (default: next to this script):
#   sglang/            sgl-project/sglang at SGLANG_KERNEL_COMMIT, used to build sglang-kernel
#   sglang-muse/       git worktree of sglang at SGLANG_MUSE_COMMIT (muse-spark branch), installed editable
#   aiter/             ROCm/aiter at AITER_COMMIT plus ./aiter-patches, installed editable
#   sglang-rocm-venv/  the Python 3.12 venv
# Re-running is safe: existing checkouts are reused and reset to the pinned commits.
set -euxo pipefail

BUNDLE="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${WORKDIR:-$BUNDLE}"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

# Pinned to the revisions this setup was validated with (see versions/versions.txt).
SGLANG_MUSE_COMMIT=a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f    # origin/muse-spark "Support Muse Spark Open"
SGLANG_KERNEL_COMMIT=e838360ffd706c1a45a390e30d4c9f01c56bf81c  # main; sglang-kernel was built from here
# The muse-spark branch's aiter pin; its aiter patches, which add the FlyDSL Muse MoE kernels,
# only apply to this revision.
AITER_COMMIT=4ad99832823dde2315b361cbd3b54b1c5c12acd5

# Network goes through Meta's forward proxy; cargo (Rust extensions) also needs Meta's CA bundle.
export HTTPS_PROXY=${HTTPS_PROXY:-http://fwdproxy:8080} HTTP_PROXY=${HTTP_PROXY:-http://fwdproxy:8080}
export CARGO_HTTP_PROXY=http://fwdproxy:8080
export CARGO_HTTP_CAINFO=/etc/pki/tls/certs/fb_certs.pem
export PATH=$HOME/.cargo/bin:$PATH

# Match the host ROCm (/opt/rocm is 7.0.2) so hipcc and torch's HIP headers agree.
export ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm
export PATH=$ROCM_HOME/bin:$ROCM_HOME/llvm/bin:$PATH
export GPU_ARCHS=gfx950 PYTORCH_ROCM_ARCH=gfx950 AMDGPU_TARGET=gfx950
TORCH_INDEX=https://download.pytorch.org/whl/rocm7.0

python3.12 -m venv sglang-rocm-venv
source sglang-rocm-venv/bin/activate
pip install --upgrade pip setuptools setuptools_scm wheel ninja packaging

# 1. ROCm torch. The constraints keep later installs from swapping in the PyPI CUDA build.
pip install --index-url "$TORCH_INDEX" torch==2.10.0+rocm7.0 torchvision==0.25.0+rocm7.0 torchaudio==2.10.0+rocm7.0
pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio)==' > rocm-constraints.txt
python -c "import torch; assert torch.version.hip, 'torch is not a ROCm build'; print(torch.__version__, torch.cuda.device_count(), 'GPUs')"

# 2. SGLang sources. The MI355 Muse implementation (sglang.srt.rocm_muse_spark, MUSE_MOE_BACKEND=flydsl)
#    is only on the muse-spark branch.
[ -d sglang ] || git clone https://github.com/sgl-project/sglang.git
git -C sglang fetch origin main muse-spark
git -C sglang checkout -f "$SGLANG_KERNEL_COMMIT"
[ -d sglang-muse ] || git -C sglang worktree add --detach "$WORKDIR/sglang-muse" "$SGLANG_MUSE_COMMIT"
git -C sglang-muse checkout -f "$SGLANG_MUSE_COMMIT"

# 3. AITER at the muse-spark pin, with the Muse Spark patches from ./aiter-patches
#    (copied from sglang-muse/3rdparty/amd/muse_spark). Kernels are JIT-compiled on first use,
#    so the first server start is slow; PREBUILD_KERNELS=1 builds them now instead (takes hours).
[ -d aiter ] || git clone https://github.com/ROCm/aiter.git
(
  cd aiter
  git fetch origin
  git checkout -f "$AITER_COMMIT"
  git clean -fd aiter/ops/flydsl   # drop files added by a previous patch run
  git submodule update --init --recursive
  # Same edit the Dockerfile makes before patching.
  sed -i 's/from functools import lru_cache/from functools import cache/' aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py
  sed -i 's/@lru_cache(maxsize=32)/@cache/' aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py
  AITER_ROOT=$PWD bash "$BUNDLE/aiter-patches/apply_aiter_patches.sh"
  pip install -c ../rocm-constraints.txt -r requirements.txt
  AITER_USE_SYSTEM_TRITON=1 SETUPTOOLS_SCM_PRETEND_VERSION= \
    pip install -c ../rocm-constraints.txt --no-build-isolation --config-settings editable_mode=compat -e .
)

# 4. sglang-kernel, built from the ROCm pyproject.
(
  cd sglang/python/sglang/kernels/aot
  cp pyproject_rocm.toml pyproject.toml
  python setup_rocm.py install
  git checkout -- pyproject.toml
)

# 5. SGLang itself with the HIP extras (pyproject_other.toml carries srt_hip).
cp sglang-muse/python/pyproject_other.toml sglang-muse/python/pyproject.toml
pip install -c rocm-constraints.txt --extra-index-url "$TORCH_INDEX" -e "sglang-muse/python[srt_hip]"

# 6. xgrammar pulls PyPI triton (3.9), which overwrites torch's triton-rocm in site-packages/triton and
#    whose stricter autotuner rejects kernels in the pinned aiter. Keep only torch's triton-rocm.
pip uninstall -y triton
pip install --force-reinstall --no-deps --index-url "$TORCH_INDEX" "triton-rocm==$(pip show triton-rocm | sed -n 's/^Version: //p')"

# 7. amdsmi from the host ROCm; sglang uses it to detect XGMI for custom all-reduce.
#    Build from a copy since /opt/rocm is read-only.
AMDSMI_SRC=$(mktemp -d)
cp -r /opt/rocm/share/amd_smi "$AMDSMI_SRC/"
pip install -c rocm-constraints.txt "$AMDSMI_SRC/amd_smi"
rm -rf "$AMDSMI_SRC"

cd /tmp   # import the installed packages, not the checkouts
python -c "
import torch, triton, aiter, sglang, amdsmi
from aiter.ops.flydsl.muse_moe_gemm import launch_muse_moe_gemm
print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count(), 'triton', triton.__version__)"
