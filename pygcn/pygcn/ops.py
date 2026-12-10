"""Instruction emission: Python values -> IR operands, kwargs -> modifiers.

``emit("v_add_f32", d, a, b)`` records exactly one ``Instr``. This is the
only path by which instructions enter the trace; every DSL helper funnels
through it.

Operand conversion
------------------
==================  =========================================
Python value        assembly
==================  =========================================
``Reg``             ``v5`` / ``s[0:1]`` / ``a[0:15]``
``int``             ``12`` / ``0x400``
``float``           ``0.5`` (assembler converts to operand type)
``-reg``            ``-v1``   (neg source modifier)
``abs(reg)``        ``|v1|``  (abs source modifier)
``gcn.vcc`` etc.    ``vcc`` / ``vcc_lo`` (wave-size aware)
``[v4, v5, v6]``    ``v[4:6]`` (must be contiguous)
``str``             verbatim text (escape hatch)
==================  =========================================

Modifier kwargs
---------------
``True`` -> bare flag (``glc``, ``nt``, ``offen``); ``int``/``str`` ->
``name:value`` (``offset:16``, ``scope:SCOPE_SYS``); ``list`` ->
``name:[a,b]`` (``op_sel:[0,1]``, ``quad_perm:[1,0,3,2]``). ``False``
or ``None`` are dropped. A trailing underscore is stripped so Python
keywords can be spelled (``lds_=True``).
"""

from __future__ import annotations

from typing import Any

from pygcn._trace import get_ctx
from pygcn.ir import GPR, Imm, Instr, LabelRef, Mod, RawOp, Special


def to_operand(x: Any):
    from pygcn.regs import Reg, SCC, _HalfReg

    if isinstance(x, Reg):
        return x.gpr
    if isinstance(x, (GPR, Special, Imm, LabelRef, Mod, RawOp)):
        return x
    if isinstance(x, _HalfReg):
        return x.gpr
    if isinstance(x, SCC):
        return Special("scc")
    if isinstance(x, bool):
        return Imm(int(x))
    if isinstance(x, (int, float)):
        return Imm(x)
    if isinstance(x, str):
        return RawOp(x)
    if isinstance(x, (list, tuple)) and x and all(isinstance(r, Reg) for r in x):
        k, i0 = x[0].kind, x[0].index
        n = 0
        for r in x:
            if r.kind != k or r.index != i0 + n:
                raise ValueError(f"register list {[str(r) for r in x]} is not contiguous")
            n += r.count
        return GPR(k, i0, n)
    raise TypeError(f"cannot use {x!r} ({type(x).__name__}) as an instruction operand")


def format_modifiers(kwargs: dict) -> tuple[str, ...]:
    out = []
    for k, v in kwargs.items():
        name = k[:-1] if k.endswith("_") else k
        if v is None or v is False:
            continue
        if v is True:
            out.append(name)
        elif isinstance(v, (list, tuple)):
            out.append(f"{name}:[{','.join(str(int(e)) for e in v)}]")
        elif isinstance(v, int):
            out.append(f"{name}:{v}")
        else:
            out.append(f"{name}:{v}")
    return tuple(out)


def emit(mnemonic: str, *operands: Any, mods: tuple[str, ...] | list[str] = (),
         comment: str = "", **modifiers: Any):
    """Record one instruction. Returns the first operand (the destination)."""
    ctx = get_ctx()
    ops = tuple(to_operand(o) for o in operands)
    for o in ops:
        if isinstance(o, Special) and o.name.startswith("vcc"):
            ctx.uses_vcc = True
    m = tuple(mods) + format_modifiers(modifiers)
    ctx.instr(mnemonic, ops, m, comment)
    return operands[0] if operands else None


class _InstNamespace:
    """``gcn.inst.<mnemonic>(*operands, **modifiers)`` - any instruction.

    The mnemonic is passed through verbatim; validity is checked by the
    assembler (errors are mapped back to the Python line that emitted the
    instruction) and, when available, the ISA database in ``pygcn.isa``.
    """

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return make_emitter(name)

    def __call__(self, mnemonic: str, *operands, **modifiers):
        return emit(mnemonic, *operands, **modifiers)


def make_emitter(mnemonic: str):
    from pygcn import isa

    def _emit(*operands, **modifiers):
        isa.check_mnemonic(mnemonic, get_ctx().target)
        return emit(mnemonic, *operands, **modifiers)

    _emit.__name__ = mnemonic
    _emit.__qualname__ = mnemonic
    _emit.__doc__ = f"Emit one `{mnemonic}` instruction."
    return _emit


inst = _InstNamespace()
