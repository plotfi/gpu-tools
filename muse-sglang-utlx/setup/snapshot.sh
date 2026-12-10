#!/usr/bin/env bash
# Refresh pins.env, locks/ and patches/ from a live serving tree, so reproduce-env.sh rebuilds its current state.
# Run it after the tree moves (new SGLang commits, a new uTLX wheel, ...), review `git diff`, commit.
#
#   setup/snapshot.sh [BUNDLE]     default: /home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x
#
# Records: sglang main (SGLANG_BASE = merge base of sglang-muse-utlx39 with sglang/ HEAD), the branch and commit of
# sglang-muse-utlx39 and its commits as patches, its uncommitted edits (minus pyproject.toml) as
# patches/sglang-uncommitted.patch, the aiter / fbtriton / triton-ext commits, the uTLX wheel version, and the
# venv's index packages. Reads the tree only. Push the SGLang branch too, or the patches are the only copy.
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=submodule.recurse GIT_CONFIG_VALUE_0=false

SETUP="$(cd "$(dirname "$0")" && pwd)"
B="$(realpath "${1:-/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x}")"
W="$B/sglang-muse-utlx39"
V="$B/sglang-utlx39-venv"
rev() { git -C "$B/$1" rev-parse HEAD; }

base=$(git -C "$W" merge-base HEAD "$(rev sglang)")
branch=$(git -C "$W" branch --show-current)
commit=$(rev sglang-muse-utlx39)
[[ -n $branch ]] || { echo "error: $W is not on a branch" >&2; exit 1; }
if ! git -C "$W" rev-parse -q --verify "@{u}" >/dev/null || [[ -n $(git -C "$W" log --oneline "@{u}..HEAD") ]]; then
  echo "warning: $branch has commits that aren't pushed; patches/sglang will be their only copy" >&2
fi
utlx=$(cd /tmp && "$V/bin/python" -I -c 'import importlib.metadata as m; print(m.version("triton-utlx-rocm"))')
te_branch=""; te_commit=""
if [[ -e $B/triton-ext/.git ]]; then
  te_branch=$(git -C "$B/triton-ext" branch --show-current); te_commit=$(rev triton-ext)
fi

cat > "$SETUP/pins.env" <<EOF
# shellcheck shell=bash disable=SC2034
# The environment reproduce-env.sh builds. Written by snapshot.sh from
# $B on $(date +%F).

# SGLang: sgl-project/sglang main, plus the branch the server runs (pushed to github.com/plotfi/sglang;
# its commits are also in patches/sglang/, applied on SGLANG_BASE when the branch can't be fetched).
SGLANG_BASE=$base
SGLANG_BRANCH=$branch
SGLANG_COMMIT=$commit

# aiter: the FlyDSL baseline tree (aiter/, + aiter-patches/patches) and the tree the server uses
# (aiter-utlx39/, sglang main's pin + aiter-patches/patches-285579b6).
AITER_BASE_COMMIT=$(rev aiter)
AITER_UTLX39_COMMIT=$(rev aiter-utlx39)

# fbtriton (facebookexperimental/triton) main: source of the tlx.ops kernels SGLang vendors, and their tests.
FBTRITON_COMMIT=$(rev fbtriton)

# triton-ext (uTLX source), only with WITH_TRITON_EXT=1; the server uses the uTLX wheel below.
TRITON_EXT_BRANCH=$te_branch
TRITON_EXT_COMMIT=$te_commit

# uTLX plugin for stock triton-rocm 3.9 (PyPI). torch, triton-rocm and the rest are in locks/sglang-utlx39-venv.txt.
UTLX_PKG=triton-utlx-rocm==$utlx
EOF

rm -f "$SETUP"/patches/sglang/*.patch
mkdir -p "$SETUP/patches/sglang" "$SETUP/locks"
git -C "$W" format-patch -q -o "$SETUP/patches/sglang" "$base..$commit"
git -C "$W" rev-parse 'HEAD^{tree}' > "$SETUP/patches/sglang.tree"
{
  git -C "$W" diff -- . ':!python/pyproject.toml'
  # Untracked Python sources (hipify outputs under kernels/aot are build products; skip them).
  git -C "$W" ls-files --others --exclude-standard -- '*.py' | while read -r f; do
    git -C "$W" diff --no-index /dev/null "$f" || true
  done
} > "$SETUP/patches/sglang-uncommitted.patch"

# Index packages only: editable trees, the local amdsmi build, git URLs and uTLX are installed separately.
(cd /tmp && "$V/bin/pip" freeze --exclude-editable) |
  grep -vE '^(amdsmi|sgl-amd-mono|sglang-kernel|triton-utlx-rocm)[ =@]' > "$SETUP/locks/sglang-utlx39-venv.txt"

echo "snapshot of $B:"
grep -E '^[A-Z0-9_]+=' "$SETUP/pins.env"
echo "patches/sglang: $(find "$SETUP/patches/sglang" -name "*.patch" | wc -l) commits; uncommitted patch $(wc -l < "$SETUP/patches/sglang-uncommitted.patch") lines"
echo "review with: git -C $SETUP diff --stat"
