"""CDNA5 (gfx1250) fp16 GEMM with WMMA and > 256 VGPRs: ``C = A @ W.T``.

Same algorithm as ``examples/gfx950/gemm_mfma.py``, re-expressed for CDNA5:

* wave32; 4 waves in a 2x2 grid; **64x64 wave tile** = 4x4
  ``v_wmma_f32_16x16x32_f16`` tiles -> 16 accumulators x 8 VGPRs = 128 VGPRs,
  plus double-buffered A/W fragments (2 sets x 8 fragments x 8 VGPRs = 128).
  That is past the 256 VGPRs an instruction can encode, so pygcn's VGPR-MSB
  pass inserts ``s_set_vgpr_msb`` automatically (look for it in ``.asm()``).
  The accumulators are pinned at v256+ (``gcn.vgpr(..., at=256)``) so the
  mode only changes at load-block / WMMA-block boundaries - each
  ``s_set_vgpr_msb`` implicitly waits for XCNT==0, so placement matters.
* WMMA->WMMA / WMMA->VALU co-execution hazards are padded with
  ``v_nop`` by the hazard pass where the instruction stream needs it.
* Split wait counters: ``gcn.wait(load=N)`` -> ``s_wait_loadcnt N``.

The per-lane A/B/D fragment addressing is in ``build_gemm`` below.

NOTE: there is no CDNA5 hardware in the development environment. This
kernel is verified to assemble and link with LLVM's gfx1250 assembler, but
it has not been executed on silicon.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pygcn import Ptr, gcn, kernel
from pygcn.types import u32

WAVE_TILE = 64
TILE = 2 * WAVE_TILE      # 2x2 waves
KSTEP = 32
FRAGS = WAVE_TILE // 16   # 4 tiles per dimension per wave


def build_gemm(M: int, N: int, K: int, *, target: str = "gfx1250"):
    assert M % TILE == 0 and N % TILE == 0 and K % (2 * KSTEP) == 0 and K >= 2 * KSTEP

    @kernel(block=128, target=target, name=f"gemm_wmma_{M}x{N}x{K}")
    def gemm(A: Ptr, W: Ptr, C: Ptr):
        tid = gcn.thread_id()
        lane = tid & 31
        wave = gcn.wave_id()
        wg_n, wg_m = gcn.workgroup_id(0), gcn.workgroup_id(1)

        wm = wave >> 1
        wn = wave & 1
        row0 = gcn.sgpr(dtype=u32)
        gcn.s_lshl_b32(row0, wg_m, 7)            # * TILE
        gcn.s_lshl_b32(wm, wm, 6)                # * WAVE_TILE
        gcn.s_add_u32(row0, row0, wm)
        col0 = gcn.sgpr(dtype=u32)
        gcn.s_lshl_b32(col0, wg_n, 7)
        gcn.s_lshl_b32(wn, wn, 6)
        gcn.s_add_u32(col0, col0, wn)

        a_ptr = gcn.sgpr(2, name="a_ptr")
        w_ptr = gcn.sgpr(2, name="w_ptr")
        with gcn.scope():
            t = gcn.sgpr()
            gcn.s_mul_i32(t, row0, K * 2)
            gcn.ptr_add(A, t, dst=a_ptr)
            gcn.s_mul_i32(t, col0, K * 2)
            gcn.ptr_add(W, t, dst=w_ptr)

        # lane l: row l%16, k-octet 8*(l//16): byte offset ((l%16)*K + 8*(l//16)) * 2
        r16 = lane & 15
        half = lane >> 4
        offs = [gcn.vgpr(name=f"frag_off{i}") for i in range(FRAGS)]
        gcn.v_mul_u32_u24(offs[0], K * 2, r16)
        gcn.v_lshl_add_u32(offs[0], half, 4, offs[0])
        for i in range(1, FRAGS):
            gcn.v_add_nc_u32(offs[i], i * 16 * K * 2, offs[0])

        # Pin all accumulators (WMMA DST and SRC2) at v256+: every WMMA then
        # runs in one VGPR-MSB mode (DST=1, SRC2=1, SRC0/1=0), so the MSB pass
        # only switches modes between the load block and the WMMA block.
        acc_all = gcn.vgpr(16 * FRAGS * FRAGS // 2, at=256, name="acc")
        acc = [acc_all[8 * i:8 * i + 8] for i in range(FRAGS * FRAGS)]
        for a in acc:
            for j in range(8):
                gcn.v_mov_b32(a[j], 0)

        sets = [{"a": [gcn.vgpr(8, align=8, name=f"a{s}_{i}") for i in range(FRAGS)],
                 "w": [gcn.vgpr(8, align=8, name=f"w{s}_{i}") for i in range(FRAGS)]}
                for s in range(2)]
        loads_per_set = 2 * 2 * FRAGS

        def load(s):
            for name, ptr in (("a", a_ptr), ("w", w_ptr)):
                for i, frag in enumerate(sets[s][name]):
                    gcn.global_load(frag[0:4], ptr, offs[i])
                    gcn.global_load(frag[4:8], ptr, offs[i], offset=32)
            gcn.ptr_add(a_ptr, KSTEP * 2)
            gcn.ptr_add(w_ptr, KSTEP * 2)

        def mma(s):
            for i in range(FRAGS):
                for j in range(FRAGS):
                    d = acc[i * FRAGS + j]
                    gcn.v_wmma_f32_16x16x32_f16(d, sets[s]["a"][i], sets[s]["w"][j], d)

        load(0)
        iters = K // (2 * KSTEP) - 1
        if iters > 0:
            with gcn.for_range(0, iters):
                load(1)
                gcn.wait(load=loads_per_set)
                mma(0)
                load(0)
                gcn.wait(load=loads_per_set)
                mma(1)
        load(1)
        gcn.wait(load=loads_per_set)
        mma(0)
        gcn.wait(load=0)
        mma(1)

        # epilogue: D[r + 8*(l//16), l%16] of tile (i, j)
        c_ptr = gcn.sgpr(2, name="c_ptr")
        with gcn.scope():
            t = gcn.sgpr()
            gcn.s_mul_i32(t, row0, N * 4)
            gcn.ptr_add(C, t, dst=c_ptr)
            gcn.s_lshl_b32(t, col0, 2)
            gcn.ptr_add(c_ptr, t)
        cbase = gcn.vgpr()
        gcn.v_mul_u32_u24(cbase, 8 * N * 4, half)
        gcn.v_lshl_add_u32(cbase, r16, 2, cbase)
        voff = gcn.vgpr()
        for i in range(FRAGS):
            for j in range(FRAGS):
                d = acc[i * FRAGS + j]
                for r in range(8):
                    # cbase as src0 (the literal goes to src1, VOP3): keeps SRC1
                    # free for the high store data -> no MSB toggling per store.
                    gcn.v_add_nc_u32_e64(voff, cbase, (i * 16 + r) * N * 4 + j * 16 * 4)
                    gcn.global_store(c_ptr, voff, d[r])

    return gemm


def main() -> None:
    k = build_gemm(1024, 1024, 1024)
    asm = k.asm()
    print(asm[: asm.index(".text")])
    print(k.resources())
    print("s_set_vgpr_msb inserted:", asm.count("s_set_vgpr_msb"))
    print("v_nop inserted (WMMA hazards):", asm.count("v_nop"))
    print("code object:", len(k.hsaco()), "bytes")


if __name__ == "__main__":
    main()
