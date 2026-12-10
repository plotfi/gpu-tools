"""Row-wise RMS norm, one source for CDNA4 (gfx950, wave64) and CDNA5 (gfx1250, wave32).

``Y[b, :] = X[b, :] * W / sqrt(mean(X[b, :]^2) + eps)``

One workgroup per row. Each thread accumulates a strided slice with
``dwordx4`` loads, the wave reduces with ``gcn.wave_reduce`` (ds_bpermute
butterfly), wave partials meet in LDS, and every thread rescales the values
it still holds in registers. Only portable macros are used (``global_load``,
``wait_vmem``, ``wave_reduce``, ``lds_store``, ``sync_lds``...), so the same
function assembles for both ISAs - compare ``build(...,"gfx950").asm()`` with
``build(...,"gfx1250").asm()``.

Run: ``python examples/portable/rms_norm.py`` (executes on the local GPU and
prints the gfx1250 assembly size).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from pygcn import Ptr, gcn, get_target, kernel
from pygcn.types import f32, u32

BLOCK = 256


def build_rms_norm(B: int, N: int, *, eps: float = 1e-6, target: str = "auto"):
    t = get_target(target)
    assert N % (BLOCK * 4) == 0, "N must be a multiple of 1024"
    vec_iters = N // (BLOCK * 4)
    waves = BLOCK // t.wave_size

    @kernel(block=BLOCK, target=t, name=f"rms_norm_{N}")
    def rms_norm(X: Ptr, W: Ptr, Y: Ptr):
        tid = gcn.thread_id()
        row = gcn.workgroup_id()
        row_off = gcn.sgpr(dtype=u32)
        gcn.s_mul_i32(row_off, row, N * 4)
        gcn.ptr_add(X, row_off)
        gcn.ptr_add(Y, row_off)

        off = tid * 16                          # byte offset of this thread's first float4
        x = [gcn.vgpr(4, dtype=f32, name=f"x{j}") for j in range(vec_iters)]
        for j in range(vec_iters):
            o = off + j * BLOCK * 16 if j else off
            gcn.global_load(x[j], X, o)
            if j:
                o.free()
        acc = gcn.vgpr(dtype=f32, name="sumsq")
        gcn.v_mov_b32(acc, 0)
        for j in range(vec_iters):
            gcn.wait_vmem(vec_iters - 1 - j)    # in-order: retire one float4 at a time
            for e in range(4):
                gcn.v_fmac_f32(acc, x[j][e], x[j][e])

        gcn.wave_reduce(acc, "add")

        part = gcn.lds_alloc(waves * 4, name="partials")
        lane = gcn.lane_id()
        with gcn.if_(lane == 0):
            a = gcn.vgpr()
            gcn.v_mov_b32(a, gcn.wave_id())
            a <<= 2
            gcn.lds_store(a, acc, offset=part.offset)
            a.free()
        gcn.sync_lds()

        # every thread sums the wave partials (broadcast LDS reads)
        zero = gcn.vgpr()
        gcn.v_mov_b32(zero, 0)
        tot = gcn.vgpr(dtype=f32)
        gcn.v_mov_b32(tot, 0)
        p = gcn.vgpr(dtype=f32)
        for w in range(waves):
            gcn.lds_load(p, zero, offset=part.offset + 4 * w)
            gcn.wait_lds()
            gcn.v_add_f32(tot, tot, p)

        gcn.v_mul_f32(tot, 1.0 / N, tot)
        gcn.v_add_f32(tot, eps, tot)
        rstd = gcn.vgpr(dtype=f32)
        gcn.v_rsq_f32(rstd, tot)

        wv = gcn.vgpr(4, dtype=f32)
        for j in range(vec_iters):
            o = off + j * BLOCK * 16 if j else off
            gcn.global_load(wv, W, o)
            gcn.wait_vmem()
            for e in range(4):
                gcn.v_mul_f32(x[j][e], x[j][e], rstd)
                gcn.v_mul_f32(x[j][e], x[j][e], wv[e])
            gcn.global_store(Y, o, x[j])
            if j:
                o.free()

    return rms_norm


def reference(x, w, eps=1e-6):
    return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps) * w


def main() -> None:
    from pygcn.runtime import DeviceArray, Timer, available
    for target in ("gfx950", "gfx1250"):
        k = build_rms_norm(4, 4096, target=target)
        print(f"{target}: {len(k.hsaco())} byte code object, {k.resources()}")
    if not available():
        return
    for B, N in [(4, 1024), (64, 4096), (2048, 8192)]:
        k = build_rms_norm(B, N)
        rng = np.random.default_rng(B + N)
        x = rng.standard_normal((B, N)).astype(np.float32)
        w = (rng.standard_normal(N) * 0.1 + 1).astype(np.float32)
        dx, dw = DeviceArray.from_numpy(x), DeviceArray.from_numpy(w)
        dy = DeviceArray.zeros((B, N), np.float32)
        k(dx, dw, dy, grid=B)
        y = dy.numpy()
        err = float(np.abs(y - reference(x, w)).max())
        with Timer() as t:
            for _ in range(20):
                k(dx, dw, dy, grid=B)
        gbs = 3 * B * N * 4 * 20 / (t.ms * 1e-3) / 1e9
        print(f"[{'OK  ' if err < 1e-4 else 'FAIL'}] B={B} N={N} max_err={err:.2e} "
              f"{t.ms / 20 * 1e3:.1f} us {gbs:.0f} GB/s")


if __name__ == "__main__":
    main()
