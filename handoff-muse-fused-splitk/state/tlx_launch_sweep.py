"""Sweep the TLX loop's (BK, NB) for the fused split-K kernels, timed like bench_muse_spark_fused_splitk.py (graph
replay over 8 weight copies) next to the Triton loop, with a bitwise check against the Triton loop's outputs.
    python tlx_launch_sweep.py BENCH_PY"""

import importlib.util
import itertools
import sys

import torch

from sglang.kernels.ops.attention import qkv_proj_qk_norm_rope_cache_fused as qkv_mod
from sglang.kernels.ops.moe import joint_router_pooler_topk_fused as joint_mod
from sglang.srt.environ import envs

spec = importlib.util.spec_from_file_location("bench", sys.argv[1])
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def outputs(calls):
    torch.manual_seed(0)
    r = calls[0]()
    torch.cuda.synchronize()
    return [t.clone() for t in (r if isinstance(r, (tuple, list)) else [r]) if isinstance(t, torch.Tensor)]


def same(a, b):
    return all(x.shape == y.shape and torch.equal(x.view(torch.uint8) if x.is_floating_point() else x,
                                                  y.view(torch.uint8) if y.is_floating_point() else y)
               for x, y in zip(a, b))


with envs.SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK.override(True):
    for m in (8, 16):
        calls = bench._joint_calls(m)
        ref = outputs(calls["fused triton"])
        t_tri = bench._graph_us(calls["fused triton"])
        base = joint_mod.TLX_LAUNCH
        print(f"joint m={m}: triton {t_tri:.2f} us   (shipped TLX_LAUNCH {base})")
        for bk, nb in itertools.product((64, 128, 256), (2, 3, 4)):
            if 8192 // 8 // bk < nb or nb < 3 and bk == 64:
                continue
            joint_mod.TLX_LAUNCH = (16, bk, 4, nb)
            try:
                ok = same(outputs(calls["fused tlx"]), ref)
                t = bench._graph_us(calls["fused tlx"])
                print(f"  tlx BK={bk:3d} NB={nb}: {t:6.2f} us  {t / t_tri:5.3f}x  bitwise={'yes' if ok else 'NO'}")
            except Exception as e:  # noqa: BLE001
                print(f"  tlx BK={bk:3d} NB={nb}: failed {type(e).__name__}: {str(e)[:100]}")
        joint_mod.TLX_LAUNCH = base
    for m in (8, 16, 32):
        calls = bench._qkv_calls(m)
        ref = outputs(calls["fused triton"])
        t_tri = bench._graph_us(calls["fused triton"])
        base = qkv_mod.TLX_LAUNCH
        bm = 16 if m <= 16 else 32
        print(f"qkv m={m}: triton {t_tri:.2f} us   (shipped TLX_LAUNCH {base})")
        for bk, nb in itertools.product((64, 128, 256), (2, 3, 4)):
            if 8192 // 8 // bk < nb or nb < 3:
                continue
            qkv_mod.TLX_LAUNCH = tuple((rows, (bm, bk, 4, nb) if rows == bm else cfg) for rows, cfg in base)
            try:
                ok = same(outputs(calls["fused tlx"]), ref)
                t = bench._graph_us(calls["fused tlx"])
                print(f"  tlx BK={bk:3d} NB={nb}: {t:6.2f} us  {t / t_tri:5.3f}x  bitwise={'yes' if ok else 'NO'}")
            except Exception as e:  # noqa: BLE001
                print(f"  tlx BK={bk:3d} NB={nb}: failed {type(e).__name__}: {str(e)[:100]}")
        qkv_mod.TLX_LAUNCH = base
