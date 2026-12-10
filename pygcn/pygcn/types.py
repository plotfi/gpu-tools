"""Scalar element types.

GCN registers are untyped - the instruction mnemonic carries the type
(``v_add_f32`` vs ``v_add_u32``). A dtype attached to a register is
therefore *only* used by the operator sugar (``a + b``) and the kernel
argument specs to pick a mnemonic / argument size. Raw instruction calls
ignore it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DType:
    name: str
    bits: int
    kind: str  # "f" float, "u" unsigned, "i" signed, "b" untyped bits

    @property
    def bytes(self) -> int:
        return self.bits // 8

    @property
    def dwords(self) -> int:
        return max(1, self.bits // 32)

    @property
    def is_float(self) -> bool:
        return self.kind == "f"

    @property
    def is_signed(self) -> bool:
        return self.kind == "i"

    def __repr__(self) -> str:
        return self.name


f16 = DType("f16", 16, "f")
bf16 = DType("bf16", 16, "f")
f32 = DType("f32", 32, "f")
f64 = DType("f64", 64, "f")
i8 = DType("i8", 8, "i")
u8 = DType("u8", 8, "u")
i16 = DType("i16", 16, "i")
u16 = DType("u16", 16, "u")
i32 = DType("i32", 32, "i")
u32 = DType("u32", 32, "u")
i64 = DType("i64", 64, "i")
u64 = DType("u64", 64, "u")
b32 = DType("b32", 32, "b")
b64 = DType("b64", 64, "b")

ALL = {t.name: t for t in (f16, bf16, f32, f64, i8, u8, i16, u16, i32, u32, i64, u64, b32, b64)}
