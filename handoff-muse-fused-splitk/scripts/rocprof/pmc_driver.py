"""Eager calls of the fused split-K kernels for rocprofv3 counter collection: per (site, rows) the Triton loop then the
TLX loop, 40 calls each over 8 weight copies (cold-ish L2). Kernel ids appear in this order in the trace."""

import importlib.util
import sys

import torch

from sglang.srt.environ import envs

spec = importlib.util.spec_from_file_location("bench", sys.argv[1])
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

ORDER = []
with envs.SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK.override(True):
    for site, m in (("qkv", 8), ("joint", 8), ("qkv", 16), ("joint", 16), ("qkv", 32)):
        calls = (bench._qkv_calls if site == "qkv" else bench._joint_calls)(m)
        for variant in ("fused triton", "fused tlx"):
            for fn in calls[variant]:  # compile + warm
                fn()
            torch.cuda.synchronize()
            for _ in range(5):
                for fn in calls[variant]:
                    fn()
            torch.cuda.synchronize()
            ORDER.append(f"{site} m={m} {variant.split()[1]}")
print("ORDER", ORDER)
