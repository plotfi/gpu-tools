"""Lint (missing waits), hazard resolution, and gfx1250 VGPR-MSB lowering."""

import re
import warnings

import pytest

from conftest import needs_toolchain
from pygcn import Ptr, gcn, kernel
from pygcn.ir import GPR, Imm, Instr, Label
from pygcn.passes.hazards import fix_hazards
from pygcn.passes.vgpr_msb import VGPRMSBError, lower_vgpr_msb
from pygcn.target import get_target
from pygcn.types import f32, u32


def instrs(k, target=None):
    asm = k.asm(target)
    b = asm.split(f"{k.name}:\n", 1)[1].split(f".L{k.name}_end", 1)[0]
    return [l.split(";")[0].strip() for l in b.splitlines() if l.strip() and not l.strip().endswith(":")]


def nops_before(ls, needle):
    i = next(i for i, l in enumerate(ls) if l.startswith(needle))
    n = 0
    j = i - 1
    while j >= 0 and (ls[j].startswith("s_nop") or ls[j] == "v_nop"):
        n += int(ls[j].split()[1]) + 1 if ls[j].startswith("s_nop") else 1
        j -= 1
    return n


# -- lint ---------------------------------------------------------------------

def test_lint_flags_missing_wait():
    @kernel(block=64, target="gfx950")
    def k(x: Ptr):
        v = gcn.vgpr()
        o = gcn.thread_id() * 4
        gcn.global_load(v, x, o)
        gcn.v_add_f32(v, 1.0, v)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        k.asm()
    msgs = [str(x.message) for x in w]
    assert any("missing wait on vmcnt" in m and "test_passes.py" in m for m in msgs)


def test_lint_clean_and_partial_waits():
    @kernel(block=64, target="gfx950", lint="error")
    def k(x: Ptr):
        a, b = gcn.vgpr(), gcn.vgpr()
        o = gcn.thread_id() * 4
        gcn.global_load(a, x, o)
        gcn.global_load(b, x, o, offset=256)
        gcn.wait(vm=1)              # in-order: a is done, b may not be
        gcn.v_add_f32(a, 1.0, a)
        gcn.wait(vm=0)
        gcn.v_add_f32(b, 1.0, b)
    k.asm()  # no error

    @kernel(block=64, target="gfx950", lint="error")
    def bad(x: Ptr):
        a, b = gcn.vgpr(), gcn.vgpr()
        o = gcn.thread_id() * 4
        gcn.global_load(a, x, o)
        gcn.global_load(b, x, o, offset=256)
        gcn.wait(vm=1)
        gcn.v_add_f32(b, 1.0, b)
    with pytest.raises(RuntimeError, match="missing wait"):
        bad.asm()


def test_lint_smem_out_of_order_and_gfx12_counters():
    @kernel(block=64, target="gfx1250", load_args=False, lint="error")
    def bad(x: Ptr):
        p = x.load(wait=False)          # s_load without a wait ...
        q = gcn.sgpr(2)
        gcn.scalar_load(q, p, 0)        # ... then used as an address
        gcn.wait(km=0)
    with pytest.raises(RuntimeError, match="kmcnt"):
        bad.asm()

    @kernel(block=64, target="gfx1250", lint="error")
    def bad2(x: Ptr):
        v = gcn.vgpr()
        gcn.global_load(v, x, gcn.thread_id())
        gcn.wait(ds=0)              # wrong counter
        gcn.v_add_f32(v, v, v)
    with pytest.raises(RuntimeError, match="loadcnt"):
        bad2.asm()


# -- gfx9 hazards ---------------------------------------------------------------

def test_readfirstlane_hazards_gfx950():
    @kernel(block=256, target="gfx950", lint=False)
    def k(y: Ptr):
        w = gcn.vgpr()
        gcn.v_lshrrev_b32(w, 6, gcn.thread_id())
        s = gcn.sgpr()
        gcn.v_readfirstlane_b32(s, w)      # VALU wrote w -> readlane: 1
        gcn.v_mov_b32(w, s)                # VALU wrote s -> VALU read: 2
        gcn.global_store(y, w, w)

    ls = instrs(k)
    assert nops_before(ls, "v_readfirstlane_b32") == 1
    assert nops_before(ls, "v_mov_b32") == 2


def test_valu_sgpr_to_vmem_and_lane_select():
    @kernel(block=64, target="gfx942", lint=False)
    def k(y: Ptr):
        s = gcn.sgpr(2)
        v = gcn.vgpr()
        gcn.v_readfirstlane_b32(s[0], v)
        gcn.global_load_dword(v, v, s)         # SGPR address written by VALU: 5
        gcn.v_readlane_b32(s[1], v, s[0])      # lane select written by VALU: 4 (already satisfied)

    ls = instrs(k)
    assert nops_before(ls, "global_load_dword") == 5
    assert nops_before(ls, "v_readlane_b32") == 0


def test_mfma_hazards():
    def make(t):
        @kernel(block=64, target=t, lint=False)
        def k():
            a, b = gcn.vgpr(2), gcn.vgpr(2)
            acc = gcn.agpr(4)
            acc2 = gcn.agpr(4)
            gcn.v_mov_b32(a[0], 1.0)                              # VALU -> MFMA srcA: 2
            gcn.v_mfma_f32_16x16x16_f16(acc, a, b, acc)
            gcn.v_mfma_f32_16x16x16_f16(acc, a, b, acc)           # same MFMA chain: 0
            gcn.v_mfma_f32_16x16x16_f16(acc2, a, b, acc)          # different dst, srcC overlap
            v = gcn.vgpr()
            gcn.v_accvgpr_read_b32(v, acc2[0])                    # MFMA -> VALU read
        return k

    ls = instrs(make("gfx950"))
    mf = [i for i, l in enumerate(ls) if l.startswith("v_mfma")]
    assert nops_before(ls[: mf[0] + 1], "v_mfma") == 2      # VALU wrote srcA right before
    assert not ls[mf[1] - 1].startswith("s_nop")             # accumulator forwarding
    assert nops_before(ls, "v_accvgpr_read_b32") == 20       # gfx950 worst case
    assert nops_before(instrs(make("gfx942")), "v_accvgpr_read_b32") == 19


def test_hazards_across_loop_backedge():
    @kernel(block=64, target="gfx950", lint=False)
    def k(y: Ptr):
        s = gcn.sgpr(2)
        gcn.s_mov_b64(s, y)
        v = gcn.vgpr()
        gcn.v_mov_b32(v, 0)
        with gcn.for_range(0, 4):
            gcn.global_store_dword(v, v, s)     # VMEM reads s[0] ...
            gcn.v_readfirstlane_b32(s[0], v)    # ... which a VALU writes at loop end
    ls = instrs(k)
    # back-edge: v_readfirstlane, s_add, s_cmp, s_cbranch -> 3 wait states, need 5
    assert nops_before(ls, "global_store_dword") == 2


def test_hazard_modes():
    @kernel(block=64, target="gfx950", lint=False, hazards="warn")
    def k():
        s = gcn.sgpr()
        v = gcn.vgpr()
        gcn.v_readfirstlane_b32(s, v)
        gcn.v_mov_b32(v, s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ls = instrs(k)
    assert not any(l.startswith("s_nop") for l in ls)
    assert any("unresolved hazards" in str(x.message) for x in w)


def test_gfx1250_wmma_hazards_use_v_nop():
    @kernel(block=32, target="gfx1250", lint=False)
    def k():
        a, b = gcn.vgpr(8), gcn.vgpr(8)
        d = gcn.vgpr(8)
        d2 = gcn.vgpr(8)
        gcn.v_wmma_f32_16x16x32_f16(d, a, b, d)
        gcn.s_nop(7)                                        # does not count
        gcn.v_wmma_f32_16x16x32_f16(d2, d[0:8], b, d2)      # D -> A RAW: 5 VALU
        gcn.v_add_f32(a[0], d2[0], a[0])                    # D -> VALU read: 4
    ls = instrs(k)
    i = [i for i, l in enumerate(ls) if l.startswith("v_wmma")][1]
    assert ls[i - 5:i] == ["v_nop"] * 5
    assert nops_before(ls, "v_add_f32") == 4


# -- VGPR MSB lowering (gfx1250) ----------------------------------------------------

def _ins(m, *ops, mods=()):
    return Instr(m, tuple(ops), tuple(mods))


def V(i, n=1):
    return GPR("v", i, n)


def test_msb_encoding_and_slots():
    body = [
        _ins("v_add_f32", V(1), V(300), V(2)),               # SRC0 = 1
        _ins("v_add_f32", V(3), V(4), V(5)),                 # all low, SRC0 back to 0
        _ins("global_load_b32", V(520), V(1), GPR("s", 0, 2)),  # DST = 2
        _ins("global_store_b32", V(1), V(800), GPR("s", 0, 2)),  # SRC1 = 3 (data)
        _ins("v_wmma_f32_16x16x32_f16", V(256, 8), V(8, 8), V(16, 8), V(256, 8)),  # DST,SRC2 = 1
    ]
    out = lower_vgpr_msb(body)
    txt = [i.text() for i in out]
    assert txt[0] == "s_set_vgpr_msb 1"
    assert txt[1] == "v_add_f32 v1, v44, v2"
    assert txt[2] == "s_set_vgpr_msb 0x100"                 # new 0, old 1 << 8
    assert txt[4].startswith("s_set_vgpr_msb") and int(txt[4].split()[1], 0) & 0xFF == 2 << 6
    assert txt[5] == "global_load_b32 v8, v1, s[0:1]"
    assert (int(txt[6].split()[1], 0) >> 2) & 3 == 3      # SRC1 (DST stays: don't care)
    assert txt[7] == "global_store_b32 v1, v32, s[0:1]"
    m = int(txt[8].split()[1], 0) & 0xFF
    assert m == (1 << 6) | (1 << 4)
    assert txt[9] == "v_wmma_f32_16x16x32_f16 v[0:7], v[8:15], v[16:23], v[0:7]"
    assert txt[-1].startswith("s_set_vgpr_msb")             # reset at end


def test_msb_fold_dont_care_and_label_reset():
    body = [
        _ins("v_mov_b32", V(1), V(300)),                     # DST=0, SRC0=1
        _ins("v_cvt_f32_u32", V(2), V(3)),                   # SRC0=0 -> new set
        Label(".L1"),
        _ins("s_add_u32", GPR("s", 0), GPR("s", 0), Imm(1)),
        _ins("v_mov_b32", V(600), Imm(0)),                   # DST=2 only
        _ins("v_mov_b32", V(1), V(700)),                     # DST=0 now conflicts -> new set
        _ins("s_cbranch_scc1", ),
    ]
    out = [i.text() if isinstance(i, Instr) else i.name for i in lower_vgpr_msb(body)]
    assert out == [
        "s_set_vgpr_msb 1", "v_mov_b32 v1, v44",
        "s_set_vgpr_msb 0x100", "v_cvt_f32_u32 v2, v3",      # SRC0 relied on -> rewrite
        ".L1", "s_add_u32 s0, s0, 1",                        # SALU: mode untouched
        "s_set_vgpr_msb 0x80", "v_mov_b32 v88, 0",           # DST=2
        "s_set_vgpr_msb 0x8002", "v_mov_b32 v1, v188",       # DST=0, SRC0=2 (old 0x80)
        "s_set_vgpr_msb 0x200", "s_cbranch_scc1",            # mode 0 at branches
    ]

    # a requirement on a don't-care slot folds into the previous s_set_vgpr_msb
    body = [_ins("v_mov_b32", V(300), Imm(0)),               # DST=1 (SRC0 not a VGPR)
            _ins("v_cvt_f32_u32", V(301), V(400))]           # DST=1, SRC0=1 -> fold
    out = [i.text() for i in lower_vgpr_msb(body)]
    assert out[0] == "s_set_vgpr_msb 0x41" and out[1] == "v_mov_b32 v44, 0"
    assert out[2] == "v_cvt_f32_u32 v45, v144"


def test_msb_hoists_above_waits_and_setreg_nop():
    body = [
        _ins("s_setreg_imm32_b32", "hwreg(HW_REG_MODE, 0, 4)", Imm(0)),
        _ins("v_mov_b32", V(1), V(400)),
    ]
    from pygcn.ir import RawOp
    body[0] = _ins("s_setreg_imm32_b32", RawOp("hwreg(HW_REG_MODE, 0, 4)"), Imm(0))
    out = [i.text() for i in lower_vgpr_msb(body)]
    assert out[1] == "s_nop 0" and out[2].startswith("s_set_vgpr_msb")

    body = [_ins("global_load_b32", V(5), V(1), GPR("s", 0, 2)),
            _ins("s_wait_loadcnt", Imm(0)),
            _ins("v_mov_b32", V(1), V(400))]
    out = [i.text() for i in lower_vgpr_msb(body)]
    assert out[1].startswith("s_set_vgpr_msb") and out[2] == "s_wait_loadcnt 0"


def test_msb_rejects_vopd_high():
    with pytest.raises(VGPRMSBError, match="does not support"):
        lower_vgpr_msb([_ins("v_dual_mov_b32", V(300), V(1))])


@needs_toolchain("gfx1250")
def test_msb_roundtrip_through_llvm_disassembler():
    """Independent check: LLVM's disassembler tracks s_set_vgpr_msb itself and
    annotates high registers as ``v[132:135] /*v[900:903]*/``."""
    from pygcn.assembler import disassemble

    @kernel(block=32, target="gfx1250", lint=False)
    def k(p: Ptr):
        hi = gcn.vgpr(8, at=300)
        lo = gcn.vgpr(8)
        far = gcn.vgpr(4, at=900)
        o = gcn.thread_id() * 16
        gcn.global_load(far, p, o)
        gcn.wait_vmem()
        for i in range(8):
            gcn.v_add_f32(hi[i], far[i % 4], lo[i])
        gcn.v_wmma_f32_16x16x32_f16(hi, lo, lo, hi)
        gcn.global_store(p, o, far)

    dis = disassemble(k.hsaco(), "gfx1250")
    seen = []
    for l in dis.splitlines():
        code = re.sub(r"//\s*[0-9a-fA-F]+:.*$", "", l).strip()   # drop "// addr: encoding"
        if not code or code.endswith(":") or code.startswith("."):
            continue
        # replace "vLOW /*vHIGH*/" with vHIGH
        code = re.sub(r"(v\[?\d+(?::\d+)?\]?)\s*/\*(v\[?\d+(?::\d+)?\]?)\*/", r"\2", code)
        seen.append(re.sub(r"\s+", " ", code))
    assert "global_load_b128 v[900:903], v1, s[2:3]" in seen
    assert any(re.match(r"v_add_f32(_e32)? v300, v900, v2$", x) for x in seen), seen
    assert any(re.match(r"v_add_f32(_e32)? v307, v903, v9$", x) for x in seen)
    assert any(x.startswith("v_wmma_f32_16x16x32_f16 v[300:307], v[2:9], v[2:9], v[300:307]")
               for x in seen)
    assert "global_store_b128 v1, v[900:903], s[2:3]" in seen
