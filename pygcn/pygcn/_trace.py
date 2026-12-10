"""Thread-local tracing context and the physical register allocator."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

from pygcn.ir import Comment, Instr, Label, Raw, SrcLoc, Statement
from pygcn.target import Target

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def caller_loc() -> SrcLoc | None:
    """Source location of the first stack frame outside the pygcn package."""
    f = sys._getframe(1)
    while f is not None:
        fn = f.f_code.co_filename
        if not os.path.abspath(fn).startswith(_PKG_DIR + os.sep):
            return SrcLoc(fn, f.f_lineno, f.f_code.co_name)
        f = f.f_back
    return None


class RegisterFile:
    """First-fit allocator over one register file with alignment and scopes.

    Allocation is fully explicit and deterministic: the same Python program
    always gets the same physical registers. ``high_water`` feeds the kernel
    descriptor's ``next_free_*`` fields.
    """

    def __init__(self, kind: str, size: int) -> None:
        self.kind = kind
        self.size = size
        self.used = [False] * size
        self.high_water = 0
        self.owner: dict[int, str] = {}

    def reserve(self, index: int, count: int = 1, name: str = "") -> None:
        for i in range(index, index + count):
            if i >= self.size:
                raise ValueError(f"{self.kind}{i} out of range (max {self.size})")
            self.used[i] = True
            if name:
                self.owner[i] = name
        self.high_water = max(self.high_water, index + count)

    def alloc(self, count: int, align: int = 1, name: str = "") -> int:
        if count <= 0:
            raise ValueError("register count must be positive")
        i = 0
        while i + count <= self.size:
            if i % align:
                i += align - i % align
                continue
            if not any(self.used[i:i + count]):
                self.reserve(i, count, name)
                return i
            i += 1
        in_use = sum(self.used)
        raise RuntimeError(
            f"out of {self.kind.upper()}GPRs: need {count} (align {align}), "
            f"{in_use}/{self.size} in use. Free registers with .free() or "
            f"allocate inside `with gcn.scope():` blocks."
        )

    def free(self, index: int, count: int) -> None:
        for i in range(index, index + count):
            self.used[i] = False
            self.owner.pop(i, None)

    def is_used(self, index: int) -> bool:
        return self.used[index]


class TraceContext:
    def __init__(self, target: Target) -> None:
        self.target = target
        self.statements: list[Statement] = []
        self.sgprs = RegisterFile("s", target.max_sgprs)
        self.vgprs = RegisterFile("v", target.max_vgprs)
        self.agprs = RegisterFile("a", max(target.max_agprs, 1))
        self._label_counter = 0
        self._scopes: list[list] = []      # stack of lists of Reg handles
        self._if_stack: list = []          # pending if_ records (for else_)
        self.lds_offset = 0
        self.lds_allocs: list[tuple[str, int, int]] = []
        self.hidden_args_used: set[str] = set()
        self.reg_names: list[tuple[str, str]] = []
        self.wg_id_used = [False, False, False]
        self.loc_comments = False
        self.uses_vcc = False
        self.cache: dict = {}              # per-kernel memo (e.g. lane id reg)

    # -- emission -------------------------------------------------------
    def emit(self, stmt: Statement) -> None:
        self.statements.append(stmt)

    def instr(self, mnemonic: str, operands=(), modifiers=(), comment: str = "") -> Instr:
        ins = Instr(mnemonic, tuple(operands), tuple(modifiers), comment, caller_loc())
        self.statements.append(ins)
        return ins

    def fresh_label(self, prefix: str = "L") -> str:
        n = self._label_counter
        self._label_counter += 1
        return f".L{prefix}_{n}"

    # -- register bookkeeping ---------------------------------------------
    def file_for(self, kind: str) -> RegisterFile:
        return {"s": self.sgprs, "v": self.vgprs, "a": self.agprs}[kind]

    def track(self, reg) -> None:
        if self._scopes:
            self._scopes[-1].append(reg)

    @contextmanager
    def scope(self) -> Iterator[None]:
        self._scopes.append([])
        try:
            yield
        finally:
            for r in self._scopes.pop():
                r.free()


_local = threading.local()


def get_ctx() -> TraceContext:
    ctx = getattr(_local, "ctx", None)
    if ctx is None:
        raise RuntimeError(
            "No active kernel trace. pygcn instructions must be called inside a "
            "@pygcn.kernel function (or a `with pygcn.trace(target):` block)."
        )
    return ctx


def maybe_ctx() -> TraceContext | None:
    return getattr(_local, "ctx", None)


@contextmanager
def trace_scope(target: Target) -> Iterator[TraceContext]:
    ctx = TraceContext(target)
    old = getattr(_local, "ctx", None)
    _local.ctx = ctx
    try:
        yield ctx
    finally:
        _local.ctx = old


__all__ = ["TraceContext", "get_ctx", "maybe_ctx", "trace_scope", "caller_loc",
           "Comment", "Label", "Raw", "Instr"]
