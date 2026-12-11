"""Import the PR's runtime modules as an image without uTLX would: run with -S so utlx_plugin.pth never executes."""
import sys
SP = "/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x/sglang-utlx39-venv/lib64/python3.12/site-packages"
sys.path[:0] = [sys.argv[1], "/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x/aiter-utlx39", SP]
import torch, triton  # noqa: E401
try:
    import triton.language.extra.tlx  # noqa: F401
    sys.exit("TLX is importable: this check is not simulating a uTLX-less image")
except ImportError as e:
    print("TLX unavailable, as on the default ROCm image:", e)
import importlib
mods = sys.argv[2:]
bad = 0
for m in mods:
    try:
        importlib.import_module(m)
        print("ok  ", m)
    except Exception as e:  # noqa: BLE001
        bad += 1
        print("FAIL", m, "->", type(e).__name__, e)
from sglang.srt.layers.attention import aiter_backend as ab
print("muse_extend_tlx =", ab.muse_extend_tlx, "| verify available() =", ab.muse_verify_tlx.available())
sys.exit(1 if bad else 0)
