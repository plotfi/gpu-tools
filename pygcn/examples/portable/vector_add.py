"""The smallest useful kernel: ``c[i] = a[i] + b[i]`` - same source for wave64 and wave32.

Shows the basic shape of a pygcn kernel: annotated arguments (loaded into
SGPRs by the prologue), IDs, operator sugar for index math, a divergent
``gcn.if_`` for the tail, portable loads/stores/waits.

Run: ``python examples/portable/vector_add.py``
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np

from pygcn import Ptr, gcn, kernel
from pygcn.types import f32, u32

BLOCK = 256


def build_vector_add(target: str = "auto"):
    @kernel(block=BLOCK, target=target)
    def vector_add(a: Ptr, b: Ptr, c: Ptr, n: u32):
        gid = gcn.thread_id() + gcn.workgroup_id() * BLOCK   # s_mul_i32 + v_add_u32
        with gcn.if_(gid < n):                               # v_cmp + EXEC mask
            off = gid * 4                                    # v_lshlrev_b32
            x = gcn.vgpr(dtype=f32)
            y = gcn.vgpr(dtype=f32)
            gcn.global_load(x, a, off)
            gcn.global_load(y, b, off)
            gcn.wait_vmem()
            gcn.global_store(c, off, x + y)                  # v_add_f32
    return vector_add


def main() -> None:
    from pygcn.runtime import available
    print(build_vector_add("gfx950").asm().split(".rodata")[0])
    print(build_vector_add("gfx1250").asm().split("vector_add:")[1].split(".Lvector_add_end")[0])
    if available():
        k = build_vector_add()
        n = 1_000_003
        a = np.random.rand(n).astype(np.float32)
        b = np.random.rand(n).astype(np.float32)
        c = np.zeros_like(a)
        k(a, b, c, n, grid=(n + BLOCK - 1) // BLOCK)
        print("correct:", np.array_equal(c, a + b))


if __name__ == "__main__":
    main()
