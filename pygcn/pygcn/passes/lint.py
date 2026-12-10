"""Missing-wait lint: flags registers touched while a memory op still owns them.

GCN does not interlock on memory results. A VGPR written by
``global_load`` (or an SGPR written by ``s_load``) holds garbage until the
matching wait counter says the load returned - forgetting the
``s_waitcnt`` is the classic hand-written-assembly bug, and it fails
silently and intermittently. This pass does a linear scan of the traced
program modeling the counters:

* gfx9: ``vmcnt`` (in-order, loads and stores), ``lgkmcnt`` (LDS in-order,
  SMEM out-of-order - only ``lgkmcnt(0)`` retires SMEM).
* gfx12: ``loadcnt``, ``storecnt``, ``dscnt``, ``kmcnt`` (out-of-order),
  ``asynccnt``, ``tensorcnt``.

Any *read or write* of a register with a pending load is reported (WAW is
a hazard too) with the Python line that did it. The scan is linear in
program order (branches are not followed), so treat it as a lint: it
catches the common straight-line mistakes and the first iteration of
loops. Disable with ``@kernel(lint=False)``; make it fatal with
``lint="error"``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pygcn.ir import GPR, Instr, Raw, SrcLoc, Statement, base_gpr


@dataclass
class LintWarning:
    loc: SrcLoc | None
    message: str

    def __str__(self) -> str:
        where = f"{self.loc}: " if self.loc else ""
        return f"{where}{self.message}"


@dataclass
class _Pending:
    counter: str            # vm | lgkm | load | store | ds | km | async | tensor
    regs: frozenset         # {(kind, index)}
    issued_by: Instr
    ooo: bool = False       # out-of-order return (SMEM)


def _regs(op) -> set:
    g = base_gpr(op)
    if g is None:
        return set()
    return {(g.kind, i) for i in range(g.index, g.index + g.count)}


def _classify(ins: Instr, gfx12: bool) -> list[tuple[str, bool, bool]]:
    """[(counter, writes_op0, out_of_order)] for memory instructions."""
    m = ins.mnemonic
    mods = ins.modifiers
    rtn_atomic = "atomic" in m and (("glc" in mods or "sc0" in mods) if not gfx12 else
                                    any(x.startswith("th:TH_ATOMIC_RETURN") for x in mods))
    lds_dma = "lds" in mods
    if m.startswith(("s_load", "s_buffer_load", "s_scratch_load")):
        return [("km" if gfx12 else "lgkm", True, True)]
    if m.startswith("s_sendmsg"):
        return [("km" if gfx12 else "lgkm", False, False)]
    if m.startswith("tensor_"):
        return [("tensor", False, False)] if gfx12 else []
    if gfx12 and ("async_to_lds" in m or "async_from_lds" in m):
        return [("async", False, False)]
    if m.startswith("ds_"):
        writes = bool(re.match(r"ds_(load|read|bpermute|permute|swizzle|consume|append)", m)) \
            or "_rtn" in m
        return [("ds" if gfx12 else "lgkm", writes, False)]
    if m.startswith(("global_", "buffer_", "scratch_", "flat_", "image_", "tbuffer_")):
        is_load = "_load" in m and not lds_dma
        is_store = "_store" in m or ("atomic" in m and not rtn_atomic) or lds_dma
        out = []
        if gfx12:
            if is_load or rtn_atomic:
                out.append(("load", True, False))
            elif is_store:
                out.append(("store", False, False))
        else:
            out.append(("vm", is_load or rtn_atomic, False))
        if m.startswith("flat_"):
            out.append(("ds" if gfx12 else "lgkm", False, False))
        return out
    return []


_WAITCNT_FIELD = re.compile(r"(vmcnt|lgkmcnt|expcnt|vscnt)\((\d+)\)")


def _waits(st) -> dict[str, int] | None:
    text = st.text() if isinstance(st, Instr) else st.text.strip()
    if isinstance(st, Instr):
        m = st.mnemonic
        if m == "s_waitcnt":
            fields = dict((k, int(v)) for k, v in _WAITCNT_FIELD.findall(text))
            out = {}
            if "vmcnt" in fields:
                out["vm"] = fields["vmcnt"]
            if "lgkmcnt" in fields:
                out["lgkm"] = fields["lgkmcnt"]
            if not fields and st.operands:
                v = st.operands[0]
                if hasattr(v, "value") and v.value == 0:
                    out = {"vm": 0, "lgkm": 0}
            return out
        mm = re.match(r"s_wait_(load|store|ds|km|x|async|tensor)cnt$", m)
        if mm and st.operands and hasattr(st.operands[0], "value"):
            return {mm.group(1): int(st.operands[0].value)}
        if re.match(r"s_wait_(loadcnt_dscnt|storecnt_dscnt)$", m):
            v = int(st.operands[0].value) if st.operands and hasattr(st.operands[0], "value") else 0
            a, b = m[7:].split("_")
            return {a[:-3]: (v >> 8) & 0x3F, b[:-3]: v & 0x3F}
        return None
    if text.startswith("s_waitcnt") or text.startswith("s_wait_"):
        return {"vm": 0, "lgkm": 0, "load": 0, "store": 0, "ds": 0, "km": 0, "async": 0,
                "tensor": 0}
    return None


def lint_waits(body: list[Statement], target) -> list[LintWarning]:
    gfx12 = target.is_gfx12
    pending: list[_Pending] = []
    warnings: list[LintWarning] = []
    reported: set = set()

    def retire(counter: str, n: int) -> None:
        nonlocal pending
        same = [p for p in pending if p.counter == counter]
        if n == 0:
            keep = set()
        else:
            if any(p.ooo for p in same):
                # Out-of-order returns: only count 0 guarantees anything.
                keep = {id(p) for p in same}
            else:
                keep = {id(p) for p in same[-n:]}
        pending = [p for p in pending if p.counter != counter or id(p) in keep]

    for st in body:
        w = _waits(st) if isinstance(st, (Instr, Raw)) else None
        if w is not None:
            for c, n in w.items():
                retire(c, n)
            continue
        if not isinstance(st, Instr):
            continue
        touched = set()
        for o in st.operands:
            touched |= _regs(o)
        for p in pending:
            hit = touched & p.regs
            if hit and (id(p), id(st)) not in reported:
                reported.add((id(p), id(st)))
                k, i = sorted(hit)[0]
                cnt = {"vm": "vmcnt", "lgkm": "lgkmcnt"}.get(p.counter, p.counter + "cnt")
                src = f" (issued at {p.issued_by.loc})" if p.issued_by.loc else ""
                warnings.append(LintWarning(
                    st.loc,
                    f"`{st.text()}` uses {k}{i} while `{p.issued_by.text()}`{src} may still "
                    f"be writing it - missing wait on {cnt}"))
        for counter, writes, ooo in _classify(st, gfx12):
            regs = frozenset(_regs(st.operands[0])) if writes and st.operands else frozenset()
            pending.append(_Pending(counter, regs, st, ooo))
    return warnings
