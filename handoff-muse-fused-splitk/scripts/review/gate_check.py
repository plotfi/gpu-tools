"""collectives_supported() with or without the installed uTLX.

Usage: python -I -S gate_check.py <installed|none> <worktree python> <aiter> <venv site-packages>
-S skips utlx_plugin.pth; 'installed' then runs the plugin's autoregister by hand, as the .pth would.
"""
import sys

mode = sys.argv[1]
sys.path[:0] = sys.argv[2:]
import torch  # noqa: E402,F401  (before uTLX)

if mode == "installed":
    import _utlx_autoregister  # noqa: F401
from sglang.kernels.ops.communication import tlx  # noqa: E402

print("uTLX:", mode, "| collectives_supported:", tlx.collectives_supported(torch.device("cuda", 0)))
