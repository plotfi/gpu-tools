"""fp16 GEMM with MFMA on CDNA3/4 (gfx942 / gfx950): ``C = A @ W.T``.

* ``A``: (M, K) f16 row-major, ``W``: (N, K) f16 row-major (a linear-layer
  weight), ``C``: (M, N) f32.
* Workgroup = 4 waves in a 2x2 grid, 64x64 output tile. Each wave owns a
  32x32 sub-tile = 2x2 ``v_mfma_f32_16x16x16_f16`` tiles whose fp32
  accumulators live in AGPRs (16 AGPRs).
* No LDS: with the K-contiguous ("NT") layout every lane's MFMA operand
  fragment (4 consecutive f16 along K) is one ``global_load_dwordx2``.
* Register double buffering: the fragments for step k+16 are in flight
  while the MFMAs for step k run; ``s_waitcnt vmcnt(4)`` retires exactly
  the older set. The K loop is a uniform SGPR loop (``gcn.for_range``).

MFMA operand layout for 16x16x16 f16 (verified on gfx950 by
``tests/test_gpu.py::test_mfma_layout``): lane ``l`` holds
``A[l % 16, 4*(l//16) : 4*(l//16)+4]`` and ``B[4*(l//16) : +4, l % 16]``;
the result lane ``l`` holds ``D[4*(l//16) + i, l % 16]`` for i in 0..3.

Run: ``python examples/gfx950/gemm_mfma.py``
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from pygcn import Ptr, gcn, kernel
from pygcn.types import u32

TILE = 64          # workgroup tile (M and N)
WTILE = 32         # wave tile
KSTEP = 16         # MFMA K


def build_gemm(M: int, N: int, K: int, *, target: str = "gfx950"):
    assert M % TILE == 0 and N % TILE == 0 and K % (2 * KSTEP) == 0 and K >= 2 * KSTEP

    @kernel(block=256, target=target, name=f"gemm_f16_{M}x{N}x{K}")
    def gemm(A: Ptr, W: Ptr, C: Ptr):
        tid = gcn.thread_id()
        lane = tid & 63
        wave = gcn.wave_id()                    # 0..3 (SGPR)
        wg_n, wg_m = gcn.workgroup_id(0), gcn.workgroup_id(1)

        # -- per-wave scalar base pointers ----------------------------------
        wm = wave >> 1
        wn = wave & 1
        row0 = gcn.sgpr(dtype=u32)              # first output row of this wave
        gcn.s_lshl_b32(row0, wg_m, 6)           # wg_m * 64
        gcn.s_lshl_b32(wm, wm, 5)               # wm * 32
        gcn.s_add_u32(row0, row0, wm)
        col0 = gcn.sgpr(dtype=u32)
        gcn.s_lshl_b32(col0, wg_n, 6)
        gcn.s_lshl_b32(wn, wn, 5)
        gcn.s_add_u32(col0, col0, wn)

        a_ptr = gcn.sgpr(2, name="a_ptr")
        w_ptr = gcn.sgpr(2, name="w_ptr")
        with gcn.scope():
            t = gcn.sgpr()
            gcn.s_mul_i32(t, row0, K * 2)
            gcn.ptr_add(A, t, dst=a_ptr)
            gcn.s_mul_i32(t, col0, K * 2)
            gcn.ptr_add(W, t, dst=w_ptr)

        # -- per-lane fragment offsets (bytes) -------------------------------
        # lane l reads row (l % 16) at k-quad 4*(l//16): ((l%16)*K + 4*(l//16)) * 2
        r16 = lane & 15
        q = lane >> 4
        off0 = gcn.vgpr(name="frag_off")
        gcn.v_mul_u32_u24(off0, K * 2, r16)
        gcn.v_lshl_add_u32(off0, q, 3, off0)    # + q * 8 bytes
        off1 = off0 + 16 * K * 2                # second 16-row tile
        for r in (r16, q):
            r.free()

        acc = [gcn.agpr(4, name=f"acc{i}") for i in range(4)]   # (tm, tn) = divmod(i, 2)
        for a in acc:
            for j in range(4):
                gcn.v_accvgpr_write_b32(a[j], 0)

        sets = [[gcn.vgpr(2, name=f"{n}{s}") for n in ("a0_", "a1_", "w0_", "w1_")]
                for s in range(2)]

        def load(s):
            a0, a1, w0, w1 = sets[s]
            gcn.global_load(a0, a_ptr, off0)
            gcn.global_load(a1, a_ptr, off1)
            gcn.global_load(w0, w_ptr, off0)
            gcn.global_load(w1, w_ptr, off1)
            gcn.ptr_add(a_ptr, KSTEP * 2)
            gcn.ptr_add(w_ptr, KSTEP * 2)

        def mma(s):
            a0, a1, w0, w1 = sets[s]
            for i, (a, w) in enumerate(((a0, w0), (a0, w1), (a1, w0), (a1, w1))):
                gcn.v_mfma_f32_16x16x16_f16(acc[i], a, w, acc[i])

        load(0)
        iters = K // (2 * KSTEP) - 1
        if iters > 0:
            with gcn.for_range(0, iters):
                load(1)
                gcn.wait(vm=4)                  # set 0 landed, set 1 in flight
                mma(0)
                load(0)
                gcn.wait(vm=4)
                mma(1)
        load(1)
        gcn.wait(vm=4)
        mma(0)
        gcn.wait(vm=0)
        mma(1)

        # -- epilogue: C[row0 + tm*16 + 4*(l//16) + i, col0 + tn*16 + l%16] ----
        c_ptr = gcn.sgpr(2, name="c_ptr")
        with gcn.scope():
            t = gcn.sgpr()
            gcn.s_mul_i32(t, row0, N * 4)
            gcn.ptr_add(C, t, dst=c_ptr)
            gcn.s_lshl_b32(t, col0, 2)
            gcn.ptr_add(c_ptr, t)
        cbase = gcn.vgpr()
        q = lane >> 4
        r16 = lane & 15
        gcn.v_mul_u32_u24(cbase, 4 * N * 4, q)  # 4 rows per quad
        gcn.v_lshl_add_u32(cbase, r16, 2, cbase)
        vals = gcn.vgpr(4)
        voff = gcn.vgpr()
        for i, a in enumerate(acc):
            tm, tn = divmod(i, 2)
            gcn.mov(vals, a)
            for j in range(4):
                gcn.v_add_u32(voff, (tm * 16 + j) * N * 4 + tn * 16 * 4, cbase)
                gcn.global_store(c_ptr, voff, vals[j])

    return gemm


def main() -> None:
    from pygcn.runtime import DeviceArray, Timer, synchronize

    for M, N, K in [(64, 64, 32), (128, 192, 256), (1024, 1024, 1024), (4096, 4096, 4096)]:
        k = build_gemm(M, N, K)
        rng = np.random.default_rng(0)
        A = (rng.standard_normal((M, K)) * 0.5).astype(np.float16)
        W = (rng.standard_normal((N, K)) * 0.5).astype(np.float16)
        dA, dW = DeviceArray.from_numpy(A), DeviceArray.from_numpy(W)
        dC = DeviceArray.zeros((M, N), np.float32)
        grid = (N // TILE, M // TILE)
        k(dA, dW, dC, grid=grid)
        C = dC.numpy()
        ref = A.astype(np.float32) @ W.astype(np.float32).T
        err = float(np.abs(C - ref).max() / (np.abs(ref).max() + 1e-6))
        reps = 20
        k(dA, dW, dC, grid=grid)
        synchronize()
        with Timer() as t:
            for _ in range(reps):
                k(dA, dW, dC, grid=grid)
        tflops = 2 * M * N * K * reps / (t.ms * 1e-3) / 1e12
        ok = "OK  " if err < 1e-3 else "FAIL"
        print(f"[{ok}] {M}x{N}x{K}: rel_err={err:.2e}  {t.ms / reps * 1e3:8.1f} us  {tflops:6.1f} TFLOPS")
    print(build_gemm(1024, 1024, 1024).resources())


if __name__ == "__main__":
    main()
