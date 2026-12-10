"""pygcn - write AMD GPU (GCN / CDNA) assembly kernels in Python.

One Python call = one machine instruction. Registers are physical and
explicit; the DSL allocates them, sets up the kernel ABI, fills in the
kernel descriptor, assembles with LLVM, and launches through HIP.

Targets: gfx90a / gfx942 / gfx950 (CDNA2-4, wave64) and gfx1250 (CDNA5,
wave32).
"""

from pygcn import gcn, types
from pygcn.kernel import ArgRef, Kernel, Ptr, Scalar, kernel
from pygcn.regs import Reg
from pygcn.target import TARGETS, Target, detect_target, get_target

__version__ = "0.1.0"

__all__ = ["gcn", "types", "kernel", "Kernel", "Ptr", "Scalar", "ArgRef", "Reg",
           "Target", "TARGETS", "get_target", "detect_target"]
