"""Tiny IR for traced kernels.

The IR is a flat list of statements (instructions, labels, comments, raw
lines). Operands are frozen value objects so passes can compare and hash
them freely. Each instruction remembers the Python source location that
created it so assembler errors can be reported against the user's code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


# ---------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GPR:
    """A physical register range: ``v5``, ``s[0:1]``, ``a[0:15]``, ``ttmp9``."""

    kind: str          # "v" | "s" | "a" | "ttmp"
    index: int
    count: int = 1
    half: str = ""     # "", "l" or "h" (gfx12 true16 halves: v1.l)

    @property
    def last(self) -> int:
        return self.index + self.count - 1

    def text(self, index_override: int | None = None) -> str:
        i = self.index if index_override is None else index_override
        if self.count == 1:
            s = f"{self.kind}{i}"
        else:
            s = f"{self.kind}[{i}:{i + self.count - 1}]"
        if self.half:
            s += "." + self.half
        return s

    def __str__(self) -> str:
        return self.text()


@dataclass(frozen=True)
class Special:
    """Named special operand: vcc, exec, m0, scc, null, off, exec_lo..."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Imm:
    value: Union[int, float]

    def __str__(self) -> str:
        v = self.value
        if isinstance(v, bool):
            return str(int(v))
        if isinstance(v, int):
            if -16 <= v <= 64:
                return str(v)
            if v < 0:
                return str(v)
            return hex(v)
        # floats: llvm-mc accepts decimal float literals and converts them to
        # the instruction's operand type (inline constant when possible).
        r = repr(float(v))
        if r in ("inf", "-inf", "nan"):
            raise ValueError("non-finite float literal; pass the bit pattern as an int")
        return r


@dataclass(frozen=True)
class LabelRef:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Mod:
    """A source modifier wrapper: ``-v1``, ``|v1|``, ``-|v1|``, ``sext(v1)``."""

    inner: "Operand"
    neg: bool = False
    abs: bool = False
    sext: bool = False

    def __str__(self) -> str:
        s = str(self.inner)
        if self.sext:
            s = f"sext({s})"
        if self.abs:
            s = f"|{s}|"
        if self.neg:
            s = f"-{s}"
        return s


@dataclass(frozen=True)
class RawOp:
    """Verbatim operand text (escape hatch): ``"hwreg(HW_REG_MODE, 0, 4)"``."""

    text: str

    def __str__(self) -> str:
        return self.text


Operand = Union[GPR, Special, Imm, LabelRef, Mod, RawOp]


def base_gpr(op: Operand) -> GPR | None:
    """The GPR inside an operand (unwrapping modifiers), if any."""
    while isinstance(op, Mod):
        op = op.inner
    return op if isinstance(op, GPR) else None


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SrcLoc:
    file: str
    line: int
    func: str = ""

    def __str__(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass(frozen=True)
class Instr:
    mnemonic: str
    operands: tuple[Operand, ...] = ()
    modifiers: tuple[str, ...] = ()
    comment: str = ""
    loc: SrcLoc | None = None

    def text(self) -> str:
        parts = [self.mnemonic]
        ops = ", ".join(str(o) for o in self.operands)
        if ops:
            parts.append(ops)
        if self.modifiers:
            parts.append(" ".join(self.modifiers))
        s = " ".join(parts)
        return s


@dataclass(frozen=True)
class Label:
    name: str


@dataclass(frozen=True)
class Comment:
    text: str


@dataclass(frozen=True)
class Raw:
    """A verbatim assembly line (directive, or instruction the DSL can't model)."""

    text: str
    loc: SrcLoc | None = None


Statement = Union[Instr, Label, Comment, Raw]


@dataclass
class KernelIR:
    """Everything needed to emit one kernel's assembly."""

    name: str
    target: "object"  # pygcn.target.Target
    body: list[Statement] = field(default_factory=list)
    kernarg_size: int = 0
    args_meta: list[dict] = field(default_factory=list)
    lds_bytes: int = 0
    block: tuple[int, int, int] = (64, 1, 1)
    next_free_sgpr: int = 0
    next_free_vgpr: int = 0      # architectural VGPRs
    num_agpr: int = 0
    wg_id_enable: tuple[bool, bool, bool] = (True, False, False)
    workitem_id_dims: int = 0    # 0 -> x only, 1 -> x,y, 2 -> x,y,z
    user_sgpr_count: int = 2
    reserve_vcc: bool = True
    uses_scratch: bool = False
    scratch_bytes: int = 0
    reg_names: list[tuple[str, str]] = field(default_factory=list)
    descriptor_overrides: dict = field(default_factory=dict)
