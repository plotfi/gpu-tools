#!/usr/bin/env bash
# Build the Muse Spark + SGLang + uTLX (stock triton-rocm 3.9) serving environment in a new root, pinned to pins.env.
#
#   setup/reproduce-env.sh NEW_ROOT                 e.g. setup/reproduce-env.sh /home/$USER/muse-utlx
#
# Lays down, under NEW_ROOT:
#   sglang-muse-setup/muse-sglang-mi355x/        the serving tree ("bundle"): setup/bundle/* plus
#     sglang/                sgl-project/sglang main at SGLANG_BASE (remotes origin, plotfi)
#     sglang-muse/           worktree at SGLANG_BASE
#     sglang-muse-utlx39/    worktree on SGLANG_BRANCH at SGLANG_COMMIT: the server's SGLang (editable install)
#     aiter/                 ROCm/aiter at AITER_BASE_COMMIT + aiter-patches/patches (FlyDSL baseline tree)
#     aiter-utlx39/          worktree at AITER_UTLX39_COMMIT + aiter-patches/patches-285579b6 (the server's aiter)
#     fbtriton/              facebookexperimental/triton at FBTRITON_COMMIT (tlx.ops source and tests)
#     triton-ext/            only with WITH_TRITON_EXT=1
#     sglang-utlx39-venv/    torch 2.15.0+rocm7.14, triton-rocm 3.9.0, uTLX (UTLX_PKG), aiter, sglang-kernel, sglang
#   muse-prof/               traces and benchmark results (PROF_DIR of the run scripts)
#
# Options (environment):
#   SRC_ROOT=/home/plotfi/tmp-utlx-tests.ofHRpp_part2   clone the git trees from this root's bundle (fast, works
#                            without GitHub); repos missing there come from GitHub. SRC_ROOT= forces GitHub.
#   COPY_AITER_JIT=1         copy aiter's compiled JIT modules from SRC_ROOT (saves ~30 min on the first start)
#   APPLY_UNCOMMITTED=0      1: also apply patches/sglang-uncommitted.patch (the debug-only split-K shadow check,
#                            inert unless SGLANG_DEBUG_SPLITK_SHADOW=1)
#   WITH_TRITON_EXT=0        1: also clone triton-ext at TRITON_EXT_COMMIT (uTLX source)
#   ONLY_SOURCES=0           1: bundle files and git trees only, no venv
#   UTLX_PKG                 override the uTLX wheel (pins.env: triton-utlx-rocm==3.9.0.post8)
#   FORCE=0                  1: reset trees that have local changes (otherwise the script stops)
#
# Not reproduced: Hugging Face weights (shared in ~/.cache/huggingface; download_models.sh), the FlyDSL-only venv of
# the old bundle (install.sh), traces. Re-running on the same root is safe: clones are reused and checked against
# the pins, the venv is reused.
set -euo pipefail

SETUP="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=pins.env
source "$SETUP/pins.env"
NEW_ROOT="$(realpath -m "${1:?usage: $0 NEW_ROOT}")"
SRC_ROOT="${SRC_ROOT-/home/plotfi/tmp-utlx-tests.ofHRpp_part2}"
SRC_BUNDLE="${SRC_ROOT:+$SRC_ROOT/sglang-muse-setup/muse-sglang-mi355x}"
BUNDLE="$NEW_ROOT/sglang-muse-setup/muse-sglang-mi355x"
COPY_AITER_JIT="${COPY_AITER_JIT:-1}"
APPLY_UNCOMMITTED="${APPLY_UNCOMMITTED:-0}"
WITH_TRITON_EXT="${WITH_TRITON_EXT:-0}"
ONLY_SOURCES="${ONLY_SOURCES:-0}"
FORCE="${FORCE:-0}"
if [[ -n $SRC_BUNDLE && $(realpath -m "$SRC_BUNDLE") == "$BUNDLE" ]]; then
  echo "error: NEW_ROOT is SRC_ROOT; pick a new root (re-pinning a live tree would discard its work)" >&2
  exit 1
fi

SGL_AMD_MONO="sgl-amd-mono @ git+https://github.com/sgl-project/sgl-amd-mono.git@7113024f8b2e4612b891d330a525a9a7d57de371"
CK_URL=https://github.com/ROCm/composable_kernel.git
TORCH_INDEX=https://download.pytorch.org/whl/rocm7.14
# Same network setup as the bundle's install scripts: PyPI and GitHub through Meta's forward proxy.
export HTTPS_PROXY=${HTTPS_PROXY:-http://fwdproxy:8080} HTTP_PROXY=${HTTP_PROXY:-http://fwdproxy:8080}
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export CARGO_HTTP_PROXY=http://fwdproxy:8080
export CARGO_HTTP_CAINFO=/etc/pki/tls/certs/fb_certs.pem
export PATH=$HOME/.cargo/bin:$PATH
export GPU_ARCHS=gfx950 PYTORCH_ROCM_ARCH=gfx950 AMDGPU_TARGET=gfx950
# A global submodule.recurse=true makes checkout / worktree add touch aiter's composable_kernel before it is
# initialized; init_ck checks it out explicitly instead.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=submodule.recurse GIT_CONFIG_VALUE_0=false

mkdir -p "$BUNDLE" "$NEW_ROOT/muse-prof"
exec > >(tee -a "$NEW_ROOT/reproduce-env.log") 2>&1
step() { printf '\n==== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }

# clone_repo NAME URL: clone into $BUNDLE/NAME from SRC_BUNDLE/NAME if it is there, else from URL; origin -> URL.
declare -A FRESH=()  # repos cloned by this run (nothing to protect in them yet)
clone_repo() {
  local name=$1 url=$2 dest="$BUNDLE/$1"
  [[ -e $dest/.git ]] && return
  FRESH[$dest]=1
  if [[ -n $SRC_BUNDLE && -d $SRC_BUNDLE/$name/.git ]]; then
    git clone --no-checkout "$SRC_BUNDLE/$name" "$dest"
    git -C "$dest" remote set-url origin "$url"
  else
    git clone --no-checkout "$url" "$dest"
  fi
}

add_remote() {  # add_remote REPO NAME URL
  git -C "$1" remote get-url "$2" >/dev/null 2>&1 || git -C "$1" remote add "$2" "$3"
}

# guard_tree TREE: stop if TREE has local edits to tracked files (pyproject.toml is ours), unless FORCE=1.
guard_tree() {
  local tree=$1 dirty
  [[ -e $tree/.git && -z ${FRESH[$tree]:-} ]] || return 0
  dirty=$(git -C "$tree" status --porcelain --untracked-files=no --ignore-submodules=all |
    grep -v ' python/pyproject.toml$' || true)
  if [[ -n $dirty && $FORCE != 1 ]]; then
    echo "error: $tree has local changes; commit or stash them, or rerun with FORCE=1 to discard:" >&2
    echo "$dirty" >&2
    exit 1
  fi
}

# init_ck TREE: check out aiter's composable_kernel submodule, from SRC_BUNDLE's copy when it exists.
init_ck() {
  local tree=$1 src="${SRC_BUNDLE:+$SRC_BUNDLE/aiter/3rdparty/composable_kernel}" moddir
  # An interrupted checkout leaves a gitfile and a module dir with no repository in it; start over.
  moddir="$(git -C "$tree" rev-parse --absolute-git-dir)/modules/3rdparty/composable_kernel"
  if [[ -d $moddir && ! -f $moddir/HEAD ]] ||
     { [[ -f $tree/3rdparty/composable_kernel/.git ]] &&
       ! git -C "$tree/3rdparty/composable_kernel" rev-parse -q HEAD >/dev/null 2>&1; }; then
    rm -rf "$moddir" "$tree/3rdparty/composable_kernel"
  fi
  git -C "$tree" submodule init 3rdparty/composable_kernel
  if [[ -n $src && -e $src/.git ]]; then
    git -C "$tree" config submodule.3rdparty/composable_kernel.url "$src"
  fi
  git -C "$tree" -c protocol.file.allow=always submodule update --recursive 3rdparty/composable_kernel
  git -C "$tree" config submodule.3rdparty/composable_kernel.url "$CK_URL"
}

apply_patches() {  # apply_patches TREE PATCH...: apply each, or skip it if already applied
  local tree=$1 p
  shift
  for p in "$@"; do
    if git -C "$tree" apply --check "$p" 2>/dev/null; then
      git -C "$tree" apply "$p"
    elif git -C "$tree" apply --reverse --check "$p" 2>/dev/null; then
      echo "already applied: $(basename "$p")"
    else
      echo "error: cannot apply $p to $tree" >&2
      exit 1
    fi
  done
}

setup_bundle_files() {
  step "bundle files -> $BUNDLE"
  rsync -a "$SETUP/bundle/" "$BUNDLE/"
}

setup_sglang() {
  step "sglang: main $SGLANG_BASE; sglang-muse-utlx39 on $SGLANG_BRANCH at $SGLANG_COMMIT"
  local s="$BUNDLE/sglang" w="$BUNDLE/sglang-muse-utlx39"
  clone_repo sglang https://github.com/sgl-project/sglang.git
  add_remote "$s" plotfi https://github.com/plotfi/sglang
  guard_tree "$s"; guard_tree "$BUNDLE/sglang-muse"; guard_tree "$w"
  git -C "$s" checkout -q -f -B main "$SGLANG_BASE"
  [[ -d $BUNDLE/sglang-muse ]] || git -C "$s" worktree add --detach "$BUNDLE/sglang-muse" "$SGLANG_BASE"
  git -C "$BUNDLE/sglang-muse" checkout -q -f --detach "$SGLANG_BASE"

  # The branch commit: already in the clone (cloned from SRC_ROOT), else fetched from the fork, else rebuilt
  # from patches/sglang on SGLANG_BASE (same tree; different commit hashes).
  if ! git -C "$s" cat-file -e "$SGLANG_COMMIT^{commit}" 2>/dev/null; then
    git -C "$s" fetch plotfi "$SGLANG_BRANCH" || warn "could not fetch $SGLANG_BRANCH from plotfi; using patches/sglang"
  fi
  [[ -d $w ]] || git -C "$s" worktree add --detach "$w" "$SGLANG_BASE"
  if git -C "$s" cat-file -e "$SGLANG_COMMIT^{commit}" 2>/dev/null; then
    git -C "$w" checkout -q -f -B "$SGLANG_BRANCH" "$SGLANG_COMMIT"
    git -C "$w" branch -q --set-upstream-to="plotfi/$SGLANG_BRANCH" 2>/dev/null || true
  else
    git -C "$w" checkout -q -f -B "$SGLANG_BRANCH" "$SGLANG_BASE"
    git -C "$w" -c user.name="${GIT_AUTHOR_NAME:-reproduce-env}" -c user.email="${GIT_AUTHOR_EMAIL:-reproduce-env@localhost}" \
      am -q --committer-date-is-author-date "$SETUP"/patches/sglang/*.patch
    local want got
    want=$(cat "$SETUP/patches/sglang.tree"); got=$(git -C "$w" rev-parse 'HEAD^{tree}')
    [[ $want == "$got" ]] || { echo "error: patched tree $got != expected $want" >&2; exit 1; }
  fi
  if [[ $APPLY_UNCOMMITTED == 1 && -s $SETUP/patches/sglang-uncommitted.patch ]]; then
    apply_patches "$w" "$SETUP/patches/sglang-uncommitted.patch"
  fi
  # The srt_hip extras live in pyproject_other.toml (the install scripts do the same; never commit this change).
  cp "$w/python/pyproject_other.toml" "$w/python/pyproject.toml"
}

setup_aiter() {
  step "aiter $AITER_BASE_COMMIT + aiter-patches/patches; aiter-utlx39 $AITER_UTLX39_COMMIT + patches-285579b6"
  local a="$BUNDLE/aiter" u="$BUNDLE/aiter-utlx39" f
  clone_repo aiter https://github.com/ROCm/aiter.git
  if [[ $FORCE != 1 ]]; then
    # The aiter trees carry the bundle's patches, so only stop on edits the patches don't explain.
    for t in "$a" "$u"; do
      [[ -e $t/.git ]] || continue
      if git -C "$t" rev-parse -q --verify HEAD >/dev/null 2>&1 &&
         [[ $(git -C "$t" rev-parse HEAD) != "$AITER_BASE_COMMIT" && $(git -C "$t" rev-parse HEAD) != "$AITER_UTLX39_COMMIT" ]]; then
        echo "error: $t is at $(git -C "$t" rev-parse --short HEAD), not a pinned commit; FORCE=1 to reset" >&2
        exit 1
      fi
    done
  fi
  git -C "$a" checkout -q -f --detach "$AITER_BASE_COMMIT"
  git -C "$a" clean -fdq aiter/ops/flydsl
  init_ck "$a"
  # The edit install.sh makes before patching, then its patch script.
  f="$a/aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py"
  sed -i 's/from functools import lru_cache/from functools import cache/; s/@lru_cache(maxsize=32)/@cache/' "$f"
  AITER_ROOT="$a" bash "$BUNDLE/aiter-patches/apply_aiter_patches.sh"

  [[ -d $u ]] || git -C "$a" worktree add --detach "$u" "$AITER_UTLX39_COMMIT"
  git -C "$u" checkout -q -f --detach "$AITER_UTLX39_COMMIT"
  init_ck "$u"
  apply_patches "$u" "$BUNDLE"/aiter-patches/patches-285579b6/*.patch
}

setup_fbtriton() {
  step "fbtriton $FBTRITON_COMMIT"
  clone_repo fbtriton https://github.com/facebookexperimental/triton
  add_remote "$BUNDLE/fbtriton" plotfi https://github.com/plotfi/triton-facebookexperimental
  guard_tree "$BUNDLE/fbtriton"
  git -C "$BUNDLE/fbtriton" checkout -q -f -B main "$FBTRITON_COMMIT"
}

setup_triton_ext() {
  step "triton-ext $TRITON_EXT_BRANCH at $TRITON_EXT_COMMIT"
  local t="$BUNDLE/triton-ext"
  clone_repo triton-ext https://github.com/triton-lang/triton-ext
  guard_tree "$t"
  git -C "$t" cat-file -e "$TRITON_EXT_COMMIT^{commit}" 2>/dev/null || git -C "$t" fetch origin "$TRITON_EXT_BRANCH"
  # --no-track: in this repo a branch tracking origin/main once made a plain `git push` land on main.
  git -C "$t" checkout -q -f --no-track -B "$TRITON_EXT_BRANCH" "$TRITON_EXT_COMMIT"
}

# The server venv as install-sglang-utlx39.sh builds it, but with every index package pinned to
# locks/sglang-utlx39-venv.txt and installed without dependency resolution.
setup_server_venv() {
  step "sglang-utlx39-venv"
  cd "$BUNDLE"
  [[ -x sglang-utlx39-venv/bin/python ]] || python3.12 -m venv sglang-utlx39-venv
  # shellcheck disable=SC1091
  source sglang-utlx39-venv/bin/activate
  pip install --upgrade pip setuptools setuptools_scm wheel ninja packaging
  pip install --no-deps --index-url "$TORCH_INDEX" --extra-index-url "$PIP_INDEX_URL" \
    -r "$SETUP/locks/sglang-utlx39-venv.txt"
  # uTLX's metadata asks for triton-rocm~=3.9.0, which the lock already has.
  pip install --no-deps "$UTLX_PKG"

  # The pip ROCm 7.14 SDK (rocm[devel], in the lock) provides hipcc and the HIP headers torch was built with.
  rocm-sdk init
  ROCM_HOME="$(rocm-sdk path --root)"
  export ROCM_HOME ROCM_PATH="$ROCM_HOME" PATH="$ROCM_HOME/bin:$PATH"

  AITER_USE_SYSTEM_TRITON=1 SETUPTOOLS_SCM_PRETEND_VERSION='' \
    pip install --no-deps --no-build-isolation --config-settings editable_mode=compat -e aiter-utlx39

  # sglang-kernel (ROCm AOT). torch 2.15's headers need C++20; setup_rocm.py passes -std=c++17.
  (
    cd sglang-muse-utlx39/python/sglang/kernels/aot
    cp pyproject_rocm.toml pyproject.toml
    sed -i 's/"-std=c++17"/"-std=c++20"/' setup_rocm.py
    python setup_rocm.py install
    git checkout -- pyproject.toml setup_rocm.py
  )

  pip install --no-deps -e sglang-muse-utlx39/python

  # amdsmi from the host ROCm (sglang uses it to detect XGMI), built from a copy since /opt/rocm is read-only.
  local amdsmi_src
  amdsmi_src=$(mktemp -d)
  cp -r /opt/rocm/share/amd_smi "$amdsmi_src/"
  pip install --no-deps "$amdsmi_src/amd_smi"
  rm -rf "$amdsmi_src"

  # Only DeepSeek V4 / GLM / MiniMax use it; the Muse server runs without it.
  pip install --no-deps "$SGL_AMD_MONO" || warn "sgl-amd-mono not installed (harmless for Muse Spark)"

  if [[ $COPY_AITER_JIT == 1 && -n $SRC_BUNDLE && -d $SRC_BUNDLE/aiter-utlx39/aiter/jit ]]; then
    cp -n "$SRC_BUNDLE"/aiter-utlx39/aiter/jit/*.so aiter-utlx39/aiter/jit/ 2>/dev/null || true
  fi

  pip check || warn "pip check reported conflicts (the reference venv has the same set)"
  (
    cd /tmp  # import the installed packages, not the checkouts
    python -P -c "
import torch, triton
import triton.language.extra.tlx  # registered by the uTLX .pth hook; import torch first
import aiter, sglang, sgl_kernel, amdsmi, flydsl
import importlib.metadata as m
print('torch', torch.__version__, 'hip', torch.version.hip, '| triton-rocm', triton.__version__,
      '| triton-utlx-rocm', m.version('triton-utlx-rocm'))
print('aiter', aiter.__file__); print('sglang', sglang.__file__)
"
  )
  deactivate
}

setup_bundle_files
setup_sglang
setup_aiter
setup_fbtriton
if [[ $WITH_TRITON_EXT == 1 ]]; then setup_triton_ext; fi
if [[ $ONLY_SOURCES == 1 ]]; then
  step "sources done (ONLY_SOURCES=1): $NEW_ROOT"
  exit 0
fi
setup_server_venv

step "done: $NEW_ROOT"
cat <<EOF
Serve (from the directory that holds this setup/):
  MUSE_ROOT=$NEW_ROOT ./serve-tlx.sh          # or ./serve-baseline.sh
Log: $NEW_ROOT/reproduce-env.log
EOF
