"""Software hazard resolution for CDNA gfx9 (gfx90a / gfx942 / gfx950).

On gfx9 several data dependencies are *not* interlocked by hardware; the
program must put enough independent instructions (or ``s_nop``) between
producer and consumer. Getting this wrong produces silently wrong results
(e.g. ``v_readfirstlane_b32 s5, v2`` immediately followed by
``v_mov_b32 v3, s5`` reads a stale ``s5`` on gfx950). This pass measures the
"wait states" (instructions issued; ``s_nop N`` counts N+1) between each
producer/consumer pair and inserts ``s_nop`` where the distance is short.

Rules are ported from LLVM's ``GCNHazardRecognizer`` (wait-state counts in
parentheses):

* VALU writes SGPR -> VMEM reads it (5)
* VALU writes SGPR -> v_readlane/v_writelane lane select (4)
* VALU writes SGPR/VCC -> VALU reads it (2, gfx940+ "VDecCoExec")
* VALU writes EXEC -> v_readlane/v_readfirstlane/v_writelane (4, gfx940+)
* VALU writes VGPR -> v_readlane/v_readfirstlane src0 (1, gfx940+)
* any write of a VGPR -> DPP read (2); VALU writes EXEC -> DPP (5)
* VALU writes VCC -> v_div_fmas (4)
* SALU writes M0 -> M0 reader (s_sendmsg, LDS-DMA loads, s_movrel, gws) (1)
* transcendental VALU result -> next non-trans VALU (1, gfx940+)
* VMEM store of > 8 bytes -> VALU overwriting the store data (1)
* VALU writes VGPR -> MFMA reads it (2); VALU writes EXEC -> MFMA (4)
* MFMA result -> VALU/VMEM/DS read, VALU overwrite, MFMA SrcA/B read
  (worst case, 16-pass XDL: 19 on gfx942, 20 on gfx950)
* MFMA result -> different MFMA / partially overlapping SrcC
  (worst case: 17 gfx942 / 18 gfx950); same MFMA, identical SrcC = dst:
  0 (accumulator forwarding), 2 for 4x4 shapes on gfx940+
* MFMA reads SrcC -> VALU overwrites it (WAR, worst case 15)

MFMA pass counts come from LLVM's scheduling model, which pygcn does not
replicate, so MFMA rules use the worst case. In a GEMM main loop the
accumulators are not read until the epilogue, so this costs nothing there.

Control flow: the scan is linear, but at each label the histories of every
branch that targets it (forward and backward) are merged in, iterating
until no more ``s_nop`` are needed - so loop back-edges are covered.

gfx1250 (CDNA5) interlocks ordinary data hazards (``FeatureNoDataDepHazard``)
but WMMA has co-execution requirements, measured in *VALU* instructions
(``s_nop`` does not count; ``v_nop`` is inserted). Counts follow LLVM's
``GCNHazardRecognizer::checkWMMACoexecutionHazards`` table:

* WMMA D -> next WMMA/SWMMAC A/B/index (RAW): 5 (dense), 9 (iu8, f8f6f4),
  3 (sparse 16-bit), 5 (sparse iu8)
* WMMA D -> VALU read (RAW) / VALU write (WAW), WMMA A/B -> VALU write (WAR):
  4 (dense), 8 (iu8, f8f6f4), 2 (sparse 16-bit), 4 (sparse iu8)

LLVM picks the row by each opcode's scheduling latency; pygcn uses a
mnemonic heuristic that errs high (e.g. 4-cycle fp8 WMMAs need only 2/1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pygcn.ir import GPR, Imm, Instr, Label, LabelRef, Raw, Special, Statement, base_gpr

_WINDOW = 21

_TRANS = re.compile(r"^v_(exp|log|rcp|rsq|sqrt|sin|cos)_(f32|f16|legacy_f32|iflag_f32)")
_VMEM = re.compile(r"^(global|buffer|flat|scratch|image|tbuffer)_")
_M0_READERS = re.compile(r"^(s_sendmsg\w*|s_movrel\w*|ds_gws_\w+|ds_(read|write)_addtid_b32)$")
_RWLANE = ("v_readlane_b32", "v_writelane_b32")
_VOP3SD = re.compile(
    r"^v_(add|sub|subrev)_co(_ci)?_u32|^v_(addc|subb|subbrev)_co_u32|^v_div_scale_"
    r"|^v_mad_(co_)?[ui]64_[ui]32")


def _is_mfma(m: str) -> bool:
    return m.startswith(("v_mfma", "v_smfmac"))


def _is_valu(m: str) -> bool:
    return m.startswith("v_") and not _is_mfma(m)


def _is_salu(m: str) -> bool:
    return m.startswith("s_") and not m.startswith(("s_load", "s_buffer", "s_store",
                                                     "s_scratch", "s_dcache", "s_memtime",
                                                     "s_memrealtime", "s_nop", "s_waitcnt",
                                                     "s_barrier", "s_sendmsg", "s_branch",
                                                     "s_cbranch", "s_endpgm"))


def _regs_of(op) -> set:
    if isinstance(op, Special):
        n = op.name
        if n in ("vcc", "vcc_lo", "vcc_hi"):
            return {("vcc", 0)}
        if n in ("exec", "exec_lo", "exec_hi"):
            return {("exec", 0)}
        if n == "m0":
            return {("m0", 0)}
        return set()
    g = base_gpr(op)
    if g is None:
        return set()
    return {(g.kind, i) for i in range(g.index, g.index + g.count)}


@dataclass
class _Info:
    ins: Instr
    defs: set
    uses: set
    valu: bool
    salu: bool
    mfma: bool
    trans: bool
    wide_store_data: set
    srcc: set          # MFMA src2 regs
    srcab: set         # MFMA src0/src1 regs


def _analyze(ins: Instr) -> _Info:
    m = ins.mnemonic
    ops = ins.operands
    defs: set = set()
    uses: set = set()
    store_data: set = set()
    srcc: set = set()
    srcab: set = set()
    is_mem = bool(_VMEM.match(m)) or m.startswith("ds_")
    if m.startswith(("s_cmp", "s_bitcmp", "s_cbranch", "s_branch", "s_waitcnt", "s_nop",
                     "s_endpgm", "s_barrier", "s_sendmsg", "s_setprio", "s_sleep")):
        for o in ops:
            uses |= _regs_of(o)
    elif is_mem:
        loads = "_load" in m or m.startswith(("ds_read", "ds_bpermute", "ds_permute",
                                              "ds_swizzle")) or "_rtn" in m \
            or ("atomic" in m and ("glc" in ins.modifiers or "sc0" in ins.modifiers))
        if loads and ops and "lds" not in ins.modifiers:
            defs |= _regs_of(ops[0])
            for o in ops[1:]:
                uses |= _regs_of(o)
        else:
            for o in ops:
                uses |= _regs_of(o)
            if _VMEM.match(m) and "_store" in m and len(ops) >= 2:
                g = base_gpr(ops[1])
                if g is not None and g.count > 2:
                    store_data = _regs_of(ops[1])
    elif ops:
        defs |= _regs_of(ops[0])
        rest = list(ops[1:])
        if _VOP3SD.match(m) and rest:
            defs |= _regs_of(rest.pop(0))
        for o in rest:
            uses |= _regs_of(o)
        if m.startswith("v_cmpx_"):
            defs.add(("exec", 0))
        if _is_mfma(m) and len(ops) >= 4:
            srcab = _regs_of(ops[1]) | _regs_of(ops[2])
            srcc = _regs_of(ops[3])
    return _Info(ins, defs, uses, _is_valu(m), _is_salu(m), _is_mfma(m),
                 bool(_TRANS.match(m)), store_data, srcc, srcab)


def _is_dpp(ins: Instr) -> bool:
    return "_dpp" in ins.mnemonic or any(
        x.startswith(("quad_perm", "row_", "wave_shl", "wave_shr", "wave_rol", "wave_ror"))
        for x in ins.modifiers)


def _wait_states(ins: Instr, target=None) -> int:
    if target is not None and target.is_gfx12:
        # WMMA requirements count VALU instructions only.
        return 1 if ins.mnemonic.startswith("v_") else 0
    if ins.mnemonic == "s_nop" and ins.operands and isinstance(ins.operands[0], Imm):
        return int(ins.operands[0].value) + 1
    return 1


def _required(cur: _Info, prev: _Info, t) -> int:
    """Wait states ``cur`` needs after ``prev`` (0 if no hazard)."""
    m = cur.ins.mnemonic
    gfx940 = t.name in ("gfx942", "gfx950")
    gfx950 = t.name == "gfx950"
    need = 0
    sgpr_defs = {r for r in prev.defs if r[0] in ("s", "vcc")}

    if prev.valu:
        # VALU writes SGPR -> VMEM reads it
        if _VMEM.match(m) and sgpr_defs & cur.uses:
            need = max(need, 5)
        if m in _RWLANE and len(cur.ins.operands) >= 3:
            sel = _regs_of(cur.ins.operands[2])
            if sel & sgpr_defs:
                need = max(need, 4)
        if gfx940:
            if cur.valu or cur.mfma:
                if sgpr_defs & cur.uses:
                    need = max(need, 2)
            if m in _RWLANE or m == "v_readfirstlane_b32":
                if ("exec", 0) in prev.defs:
                    need = max(need, 4)
                if m != "v_writelane_b32" and len(cur.ins.operands) >= 2:
                    if prev.defs & _regs_of(cur.ins.operands[1]):
                        need = max(need, 1)
            if prev.trans and cur.valu and not cur.trans and prev.defs & cur.uses:
                need = max(need, 1)
        if m.startswith("v_div_fmas") and ("vcc", 0) in prev.defs:
            need = max(need, 4)
        if _is_dpp(cur.ins) and ("exec", 0) in prev.defs:
            need = max(need, 5)
        if cur.mfma:
            if {r for r in prev.defs if r[0] in ("v", "a")} & cur.uses:
                need = max(need, 2)
            if ("exec", 0) in prev.defs:
                need = max(need, 4)
    if _is_dpp(cur.ins) and {r for r in prev.defs if r[0] == "v"} & cur.uses:
        need = max(need, 2)
    if prev.salu and ("m0", 0) in prev.defs and (
            _M0_READERS.match(m) or ("lds" in cur.ins.modifiers and _VMEM.match(m))):
        need = max(need, 1)
    if prev.wide_store_data and cur.valu and prev.wide_store_data & cur.defs:
        need = max(need, 1)

    if prev.mfma and t.max_agprs:
        xdl_max = (20 if gfx950 else 19) if gfx940 else 19
        dst = prev.defs
        if cur.mfma:
            if dst & cur.srcab:
                need = max(need, xdl_max)
            if dst & cur.srcc:
                same = cur.ins.mnemonic == prev.ins.mnemonic and cur.srcc == dst
                if same:
                    if gfx940 and "_4x4" in prev.ins.mnemonic:
                        need = max(need, 2)
                else:
                    need = max(need, (18 if gfx950 else 17) if gfx940 else 18)
        elif cur.valu or _VMEM.match(m) or m.startswith("ds_"):
            if dst & (cur.uses | cur.defs):
                need = max(need, xdl_max)
            if cur.valu and prev.srcc & cur.defs:
                need = max(need, 15)
    return need


def _branch_target(ins: Instr) -> str | None:
    if ins.mnemonic == "s_branch" or ins.mnemonic.startswith("s_cbranch"):
        for o in ins.operands:
            if isinstance(o, LabelRef):
                return o.name
    return None


def _wmma_class(m: str) -> tuple[int, int] | None:
    """(WMMA->WMMA A/B wait, WMMA->VALU wait) in VALU instructions, gfx1250."""
    if m.startswith("v_wmma_"):
        return (9, 8) if ("iu8" in m or "f8f6f4" in m) else (5, 4)
    if m.startswith("v_swmmac_"):
        return (5, 4) if "iu8" in m else (3, 2)
    return None


def _required_gfx12(cur: _Info, prev: _Info) -> int:
    pc = _wmma_class(prev.ins.mnemonic)
    if pc is None:
        return 0
    m = cur.ins.mnemonic
    d = prev.defs
    ab = set()
    for o in prev.ins.operands[1:3]:
        ab |= _regs_of(o)
    if _wmma_class(m) is not None:
        cur_ab = set()
        for o in cur.ins.operands[1:3]:
            cur_ab |= _regs_of(o)
        if m.startswith("v_swmmac_") and len(cur.ins.operands) > 3:
            cur_ab |= _regs_of(cur.ins.operands[3])
        return pc[0] if d & cur_ab else 0
    if m.startswith("v_"):
        if d & (cur.uses | cur.defs) or ab & cur.defs:
            return pc[1]
    return 0


def fix_hazards(body: list[Statement], target, *, mode: str = "fix") -> tuple[list[Statement], list[str]]:
    """Insert ``s_nop`` (gfx9) / ``v_nop`` (gfx1250) for unresolved hazards.

    Returns (new body, human-readable notes for every hazard found)."""
    if not (target.is_gfx9 or target.is_gfx12):
        return list(body), []
    notes: list[str] = []
    tails: dict[str, list[list[tuple[int, _Info]]]] = {}
    out = list(body)
    for _ in range(4):
        new_out, changed, new_tails, notes = _scan(out, target, tails, mode)
        out = new_out
        if not changed and new_tails.keys() == tails.keys() and _same_tails(new_tails, tails):
            break
        tails = new_tails
    return out, notes


def _same_tails(a, b) -> bool:
    for k in a:
        if len(a[k]) != len(b.get(k, [])):
            return False
        for x, y in zip(a[k], b[k]):
            if [(d, i.ins) for d, i in x] != [(d, i.ins) for d, i in y]:
                return False
    return True


def _scan(body, target, tails, mode):
    out: list[Statement] = []
    hist: list[tuple[int, _Info]] = []   # (wait states since, info), most recent first
    new_tails: dict[str, list] = {}
    changed = False
    notes: list[str] = []

    def advance(n: int) -> None:
        nonlocal hist
        hist = [(d + n, i) for d, i in hist if d + n < _WINDOW]

    for st in body:
        if isinstance(st, Label):
            for tail in tails.get(st.name, []):
                hist = hist + tail
            out.append(st)
            continue
        if not isinstance(st, Instr):
            if isinstance(st, Raw):
                advance(1)
            out.append(st)
            continue
        info = _analyze(st)
        need = 0
        req = _required_gfx12 if target.is_gfx12 else (lambda c, p: _required(c, p, target))
        for dist, prev in hist:
            r = req(info, prev)
            if r > dist:
                need = max(need, r - dist)
        if need and mode != "off":
            reason = f"hazard: {need} wait state(s) before {st.mnemonic}"
            notes.append(f"{st.loc}: {reason}" if st.loc else reason)
            if mode == "fix":
                if target.is_gfx12:
                    for _ in range(need):
                        out.append(Instr("v_nop", (), (), "wmma hazard", st.loc))
                else:
                    n = need
                    while n > 0:
                        k = min(n, 8)
                        out.append(Instr("s_nop", (Imm(k - 1),), (), "hazard", st.loc))
                        n -= k
                advance(need)
                changed = True
        out.append(st)
        ws = _wait_states(st, target)
        hist = [(0, info)] + [(d, i) for d, i in hist]
        # distance of an entry = wait states issued *after* it
        hist = [(d if i is info else d + ws, i) for d, i in hist]
        hist = [(d, i) for d, i in hist if d < _WINDOW][:64]
        tgt = _branch_target(st)
        if tgt:
            new_tails.setdefault(tgt, []).append([(d, i) for d, i in hist])
        if st.mnemonic in ("s_branch", "s_endpgm", "s_setpc_b64"):
            hist = []
    return out, changed, new_tails, notes
