"""gfx1250 (CDNA5): lower VGPRs v256..v1023 via ``s_set_vgpr_msb``.

CDNA5 instructions encode only 8 bits of VGPR address. Four 2-bit MODE
fields (DST, SRC0, SRC1, SRC2) provide bits [9:8] for the corresponding
operand slot of every subsequent vector instruction. ``llvm-mc`` will not do this for you - ``v300`` is rejected - so
pygcn does it here, after tracing, the same way LLVM's
``AMDGPULowerVGPREncoding`` pass does for compiled code:

* operands are rewritten to their low 8-bit number (``v300`` -> ``v44``)
  and ``s_set_vgpr_msb`` is inserted when the required mode changes;
* the immediate is ``new_mode | old_mode << 8`` with
  ``mode = src0 | src1 << 2 | src2 << 4 | dst << 6`` (LLVM convention);
* every label and branch is a mode-0 boundary (blocks start with all MSBs
  zero - the ABI LLVM established; also keeps disassembly readable);
* slots an instruction doesn't use are "don't care", so a later
  requirement may be folded into the previous ``s_set_vgpr_msb`` instead
  of inserting a new one (``s_set_vgpr_msb`` implicitly waits for
  ``XCNT==0``, so fewer is better);
* a new ``s_set_vgpr_msb`` is hoisted above directly-preceding waits /
  barriers / ``s_delay_alu`` (co-issue rule);
* ``s_nop 0`` is inserted if it would directly follow
  ``s_setreg_imm32_b32 hwreg(HW_REG_MODE...)`` (gfx1250 drops it).

Operand-slot mapping follows LLVM's ``AMDGPULowerVGPREncoding`` (VALU: VDST/SRC0-2;
DS: VDST/ADDR/DATA0/DATA1; FLAT/GLOBAL/SCRATCH: VDST/ADDR/VSRC;
VBUFFER: VDATA/VADDR). VOPD and VIMAGE with high VGPRs are rejected -
write the ``s_set_vgpr_msb`` yourself for those.
"""

from __future__ import annotations

import dataclasses
import re

from pygcn.ir import GPR, Comment, Imm, Instr, Label, Mod, Raw, Statement, base_gpr

DST, SRC0, SRC1, SRC2 = 0, 1, 2, 3
_UNKNOWN = -1

_VOP3SD = re.compile(
    r"^v_(add|sub|subrev)_co(_ci)?_u32|^v_(addc|subb|subbrev)_co_u32|^v_div_scale_"
    r"|^v_mad_(co_)?[ui]64_[ui]32")
_BRANCH = re.compile(r"^s_(branch|cbranch_\w+|setpc_b64|swappc_b64|endpgm\w*|trap|rfe_b64)$")
_PROGRAM_STATE = re.compile(r"^s_(waitcnt\w*|wait_\w+|barrier\w*|delay_alu)$")
_DS_RET = re.compile(r"^ds_(load|read|bpermute|permute|swizzle|consume|append|ordered_count)"
                     r"|^ds_\w*_rtn_|^ds_\w*_rtn$")


class VGPRMSBError(ValueError):
    pass


def _slots(ins: Instr) -> list[tuple[int, int]]:
    """[(operand_position, slot)] for operands that may hold VGPRs."""
    m = ins.mnemonic
    n = len(ins.operands)
    if m.startswith("v_"):
        if m.startswith("v_dual_"):
            return [(i, -1) for i in range(n)]  # VOPD: unsupported -> error if high
        if m.startswith("v_cmpx_"):
            return [(i, SRC0 + i) for i in range(min(n, 3))]
        pos = list(range(n))
        if _VOP3SD.match(m) and n > 1:
            pos.pop(1)  # carry-out SGPR destination
        return [(p, s) for s, p in enumerate(pos[:4])]
    if m.startswith("ds_"):
        if _DS_RET.match(m):
            return [(i, s) for i, s in zip(range(n), (DST, SRC0, SRC1, SRC2))]
        return [(i, s) for i, s in zip(range(n), (SRC0, SRC1, SRC2))]
    if m.startswith(("global_", "flat_", "scratch_")):
        rtn = "atomic" in m and any(x.startswith("th:TH_ATOMIC_RETURN") for x in ins.modifiers)
        if "_load" in m or rtn:
            return [(i, s) for i, s in zip(range(n), (DST, SRC0, SRC1))]
        return [(i, s) for i, s in zip(range(n), (SRC0, SRC1))]
    if m.startswith("buffer_"):
        return [(i, s) for i, s in zip(range(n), (DST, SRC0))]
    if m.startswith(("image_", "tensor_")):
        return [(i, -1) for i in range(n)]
    return []


def _encode(mode: list[int | None]) -> int:
    v = 0
    for slot, shift in ((SRC0, 0), (SRC1, 2), (SRC2, 4), (DST, 6)):
        x = mode[slot]
        v |= ((x if x is not None and x >= 0 else 0) & 3) << shift
    return v


def _is_setreg_mode(st: Statement) -> bool:
    return (isinstance(st, Instr) and st.mnemonic.startswith("s_setreg")
            and any("HW_REG_MODE" in str(o) or "HW_REG_WAVE_MODE" in str(o)
                    for o in st.operands))


def lower_vgpr_msb(body: list[Statement]) -> list[Statement]:
    """Return a new statement list with high VGPRs lowered."""
    if not any(isinstance(st, Instr) and any(
            (g := base_gpr(o)) is not None and g.kind == "v" and g.index + g.count > 256
            for o in st.operands) for st in body):
        return list(body)

    out: list[Statement] = []
    # None = hardware value is 0 but no instruction since the last boundary
    # depends on it ("don't care"); ints are values some instruction relies on.
    mode: list[int | None] = [None] * 4
    last_set: int | None = None       # index in `out` of the most recent s_set_vgpr_msb
    clause_left = 0

    def set_mode(new_req: dict[int, int], loc) -> None:
        nonlocal last_set, mode
        changed = [s for s, v in new_req.items() if (mode[s] if mode[s] is not None else 0) != v]
        if not changed:
            for s, v in new_req.items():
                mode[s] = v
            return
        if clause_left:
            raise VGPRMSBError("VGPR MSB mode change needed inside an s_clause; "
                               "split the clause or set s_set_vgpr_msb manually")
        rewritten = any(mode[s] is not None for s in changed)
        new_mode = list(mode)
        for s, v in new_req.items():
            new_mode[s] = v
        if last_set is not None and not rewritten:
            # Fold into the previous s_set_vgpr_msb: the changed slots were
            # "don't care" for every instruction since it.
            old = out[last_set]
            prev_bits = old.operands[0].value & 0xFF00
            out[last_set] = dataclasses.replace(old, operands=(Imm(_encode(new_mode) | prev_bits),))
            mode = new_mode
            return
        old_bits = _encode(mode) << 8 if _UNKNOWN not in mode else 0
        ins = Instr("s_set_vgpr_msb", (Imm(_encode(new_mode) | old_bits),), (),
                    "", loc)
        # Hoist above directly-preceding waits / barriers (co-issue rule).
        at = len(out)
        while at > 0 and isinstance(out[at - 1], Instr) and _PROGRAM_STATE.match(out[at - 1].mnemonic):
            at -= 1
        prev = at - 1
        while prev >= 0 and isinstance(out[prev], Comment):
            prev -= 1
        if prev >= 0 and _is_setreg_mode(out[prev]):
            out.insert(at, Instr("s_nop", (Imm(0),), (), "setreg(MODE) hazard", loc))
            at += 1
        out.insert(at, ins)
        last_set = at
        mode = new_mode

    def reset(loc) -> None:
        set_mode({DST: 0, SRC0: 0, SRC1: 0, SRC2: 0}, loc)

    for st in body:
        if isinstance(st, Label):
            reset(None)
            out.append(st)
            mode = [None] * 4
            last_set = None
            continue
        if isinstance(st, Raw):
            if re.search(r"\bv(\d+)|\bv\[(\d+)", st.text):
                nums = [int(a or b) for a, b in re.findall(r"\bv(\d+)|\bv\[(\d+)", st.text)]
                if any(x >= 256 for x in nums):
                    raise VGPRMSBError(f"raw line references a high VGPR: {st.text!r}")
            out.append(st)
            continue
        if not isinstance(st, Instr):
            out.append(st)
            continue

        m = st.mnemonic
        if m == "s_set_vgpr_msb":
            raise VGPRMSBError("manual s_set_vgpr_msb mixed with automatic lowering; "
                               "pass vgpr_msb='manual' to @kernel to disable the pass")
        if _is_setreg_mode(st):
            reset(st.loc)
            out.append(st)
            mode = [_UNKNOWN] * 4
            last_set = None
            continue
        if _BRANCH.match(m):
            reset(st.loc)
            out.append(st)
            mode = [None] * 4
            last_set = None
            continue
        if m == "s_clause":
            out.append(st)
            clause_left = int(st.operands[0].value) + 1 if st.operands else 0
            continue

        req: dict[int, int] = {}
        new_ops = list(st.operands)
        notes = []
        for pos, slot in _slots(st):
            op = st.operands[pos]
            g = base_gpr(op)
            if g is None or g.kind != "v":
                continue
            msb = g.index >> 8
            if slot < 0:
                if msb:
                    raise VGPRMSBError(f"{m}: automatic VGPR-MSB lowering does not support "
                                       "this encoding with VGPRs >= 256")
                continue
            if (g.index & 0xFF) + g.count > 256 and msb < 3:
                pass  # tuples may cross a 256 boundary (base decides the MSBs)
            if slot in req and req[slot] != msb:
                raise VGPRMSBError(f"{m}: operands sharing slot {slot} need different MSBs")
            req[slot] = msb
            if msb:
                low = dataclasses.replace(g, index=g.index & 0xFF)
                notes.append(f"{g}")
                new_ops[pos] = _replace_gpr(op, low)
        set_mode(req, st.loc)
        if notes:
            c = (st.comment + "; " if st.comment else "") + "hi: " + ", ".join(notes)
            st = dataclasses.replace(st, operands=tuple(new_ops), comment=c)
        out.append(st)
        if clause_left:
            clause_left -= 1
    # end of program: leave mode 0
    if any((x or 0) != 0 for x in mode):
        reset(None)
    return out


def _replace_gpr(op, new: GPR):
    if isinstance(op, GPR):
        return new
    if isinstance(op, Mod):
        return dataclasses.replace(op, inner=_replace_gpr(op.inner, new))
    return op
