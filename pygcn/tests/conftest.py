import os
import sys
import warnings

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

# Prefer a tip-of-tree LLVM build next to the repo (needed for gfx1250) if present.
_tot = next((p for p in (os.path.join(os.path.dirname(d), "llvm-build", "bin")
                         for d in (ROOT, os.path.dirname(ROOT)))
             if os.path.isdir(p)), "")
if "PYGCN_LLVM_BIN" not in os.environ and os.path.exists(os.path.join(_tot, "llvm-mc")):
    os.environ["PYGCN_LLVM_BIN"] = _tot

os.environ.setdefault("PYGCN_CACHE_DIR", os.path.join(ROOT, ".pytest_cache", "pygcn"))


def _has_toolchain(mcpu: str) -> bool:
    from pygcn.assembler import AssemblerError, find_toolchain
    try:
        find_toolchain(mcpu)
        return True
    except AssemblerError:
        return False


def _gpu_target() -> str | None:
    from pygcn import runtime
    from pygcn.target import TARGETS, detect_target
    if not runtime.available():
        return None
    try:
        t = detect_target()
    except RuntimeError:
        return None
    return t.split(":")[0] if t.split(":")[0] in TARGETS else None


GPU = _gpu_target()


@pytest.fixture
def gpu():
    if GPU is None:
        pytest.skip("no supported AMD GPU")
    return GPU


def needs_toolchain(mcpu):
    return pytest.mark.skipif(not _has_toolchain(mcpu), reason=f"no llvm-mc for {mcpu}")


@pytest.fixture(autouse=True)
def _no_lint_noise():
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        yield
