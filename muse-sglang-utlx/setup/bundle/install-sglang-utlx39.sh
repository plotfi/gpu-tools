#!/usr/bin/env bash
# Install SGLang for Muse Spark Open on MI355X (gfx950) with Triton 3.9 and uTLX, for the TLX MoE and
# GEMM backends. Builds sglang-utlx39-venv next to this script; serve-sglang-utlx39.sh runs it.
#
#   torch 2.15.0+rocm7.14 (brings triton-rocm 3.9.0 and the pip ROCm 7.14 SDK; rocm[devel] adds hipcc
#     and the HIP headers aiter's JIT and the sglang-kernel build need)
#   triton-utlx 3.9.0.post4 (--no-deps: its metadata names the CUDA triton package)
#   aiter-utlx39/       ROCm/aiter at 285579b6 (sglang main's pin) plus aiter-patches/patches-285579b6
#   sglang-muse-utlx39/ worktree of sglang-muse at the TLX branch, installed editable with srt_hip
#
# Everything else in this directory (sglang-rocm-venv, aiter/, sglang-muse/) is left alone.
# Re-running is safe: finished steps are skipped or reinstalled in place.
set -euxo pipefail

BUNDLE="$(cd "$(dirname "$0")" && pwd)"
cd "$BUNDLE"

AITER_COMMIT=285579b6211b0da30f35b91a890c29c823597cd1
SGLANG_BRANCH=${SGLANG_BRANCH:-plotfi-utlx-gemm-moe}
TORCH_INDEX=https://download.pytorch.org/whl/rocm7.14
# Same network setup as install.sh: PyPI through Meta's forward proxy; cargo also needs Meta's CA bundle.
export HTTPS_PROXY=${HTTPS_PROXY:-http://fwdproxy:8080} HTTP_PROXY=${HTTP_PROXY:-http://fwdproxy:8080}
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export CARGO_HTTP_PROXY=http://fwdproxy:8080
export CARGO_HTTP_CAINFO=/etc/pki/tls/certs/fb_certs.pem
export PATH=$HOME/.cargo/bin:$PATH
export GPU_ARCHS=gfx950 PYTORCH_ROCM_ARCH=gfx950 AMDGPU_TARGET=gfx950

# Keep torch and Triton on the ROCm 7.14 builds whatever later requirements ask for.
cat > rocm714-constraints.txt <<'EOF'
torch==2.15.0+rocm7.14
triton-rocm==3.9.0
EOF

# 1. venv, torch, uTLX, and the ROCm 7.14 development tree.
[ -x sglang-utlx39-venv/bin/python ] || python3.12 -m venv sglang-utlx39-venv
source sglang-utlx39-venv/bin/activate
pip install --upgrade pip setuptools setuptools_scm wheel ninja packaging
pip install --index-url "$TORCH_INDEX" --extra-index-url "$PIP_INDEX_URL" "torch==2.15.0+rocm7.14"
pip install --no-deps triton-utlx==3.9.0.post4
pip install --index-url "$TORCH_INDEX" --extra-index-url "$PIP_INDEX_URL" \
  "rocm[devel]==$(pip show rocm | sed -n 's/^Version: //p')"
rocm-sdk init
export ROCM_HOME="$(rocm-sdk path --root)" ROCM_PATH="$(rocm-sdk path --root)"
export PATH="$ROCM_HOME/bin:$PATH"

# 2. AITER at sglang main's pin with the ported Muse patches.
if [ ! -d aiter-utlx39 ]; then
  git -C aiter worktree add --detach "$BUNDLE/aiter-utlx39" "$AITER_COMMIT"
fi
(
  cd aiter-utlx39
  git submodule update --init --recursive
  for p in "$BUNDLE"/aiter-patches/patches-285579b6/*.patch; do
    if git apply --check "$p" 2>/dev/null; then git apply "$p"
    elif git apply --reverse --check "$p" 2>/dev/null; then echo "already applied: $p"
    else echo "cannot apply $p" >&2; exit 1; fi
  done
  pip install -c ../rocm714-constraints.txt -r requirements.txt
  AITER_USE_SYSTEM_TRITON=1 SETUPTOOLS_SCM_PRETEND_VERSION= \
    pip install -c ../rocm714-constraints.txt --no-build-isolation --config-settings editable_mode=compat -e .
)

# 3. SGLang worktree at the TLX branch, with the HIP extras.
[ -d sglang-muse-utlx39 ] || git -C sglang-muse worktree add --detach "$BUNDLE/sglang-muse-utlx39" "$SGLANG_BRANCH"
cp sglang-muse-utlx39/python/pyproject_other.toml sglang-muse-utlx39/python/pyproject.toml

# 4. sglang-kernel (ROCm AOT) from the same tree, against torch 2.15. setup_rocm.py passes hipcc
#    -std=c++17, but torch 2.15's headers require C++20, so build with C++20 and restore the file.
(
  cd sglang-muse-utlx39/python/sglang/kernels/aot
  cp pyproject_rocm.toml pyproject.toml
  sed -i 's/"-std=c++17"/"-std=c++20"/' setup_rocm.py
  python setup_rocm.py install
  git checkout -- pyproject.toml setup_rocm.py
)

# 5. SGLang itself. The ROCm index comes first so torchvision/torchaudio resolve to +rocm7.14 builds.
pip install -c rocm714-constraints.txt --index-url "$TORCH_INDEX" --extra-index-url "$PIP_INDEX_URL" \
  -e "sglang-muse-utlx39/python[srt_hip]"

# 6. xgrammar pulls PyPI triton (the CUDA package), which overwrites triton-rocm in site-packages/triton.
#    Keep only torch's triton-rocm, then restore uTLX in case its files were touched.
pip uninstall -y triton || true
pip install --force-reinstall --no-deps --index-url "$TORCH_INDEX" triton-rocm==3.9.0
pip install --force-reinstall --no-deps triton-utlx==3.9.0.post4

# 7. amdsmi from the host ROCm; sglang uses it to detect XGMI for custom all-reduce.
AMDSMI_SRC=$(mktemp -d)
cp -r /opt/rocm/share/amd_smi "$AMDSMI_SRC/"
pip install -c rocm714-constraints.txt "$AMDSMI_SRC/amd_smi"
rm -rf "$AMDSMI_SRC"

cd /tmp   # import the installed packages, not the checkouts
python -c "
import torch, triton
import triton.language.extra.tlx
import aiter, sglang, sgl_kernel, amdsmi, flydsl
print('torch', torch.__version__, 'hip', torch.version.hip, '| triton', triton.__version__)
print('aiter', aiter.__file__, '| sglang', sglang.__file__)
"
