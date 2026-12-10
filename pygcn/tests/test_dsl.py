"""Tracing, register allocation, operator sugar, macros, emission (no toolchain needed)."""

import re

import pytest

from pygcn import Ptr, Scalar, gcn, kernel
from pygcn.isa import UnknownInstructionError
from pygcn.types import f32, i32, u32


def body(k, target=None):
    asm = k.asm(target)
    return asm.split(f"{k.name}:\n", 1)[1].split(f".L{k.name}_end", 1)[0]


def lines(k, target=None):
    return [l.split(";")[0].strip() for l in body(k, target).splitlines()
            if l.strip() and not l.strip().startswith(";") and not l.strip().endswith(":")]


# -- allocation ---------------------------------------------------------------

def test_allocation_alignment_and_scope():
    seen = {}

    @kernel(block=64, target="gfx950", lint=False)
    def k():
        a = gcn.vgpr()
        b = gcn.vgpr(4)
        with gcn.scope():
            c = gcn.vgpr(2)
            seen["c"] = str(c)
        d = gcn.vgpr(2)
        p = gcn.sgpr(2)
        q = gcn.sgpr(4)
        pinned = gcn.vgpr(4, at=100)
        seen.update(a=str(a), b=str(b), d=str(d), p=str(p), q=str(q), pinned=str(pinned))
        gcn.v_mov_b32(a, 0)

    k.asm()
    assert seen["a"] == "v1"                 # v0 = work-item IDs
    assert seen["b"] == "v[2:5]"             # 2-aligned tuples on gfx90a+
    assert seen["c"] == "v[6:7]"
    assert seen["d"] == "v[6:7]"             # reused after the scope closed
    assert seen["p"] == "s[6:7]"             # s0-1 kernarg ptr, s2-4 workgroup IDs
    assert seen["q"] == "s[8:11]"            # 4-aligned
    assert seen["pinned"] == "v[100:103]"
    assert k.resources()["vgprs"] == 104


def test_out_of_registers_message():
    @kernel(block=64, target="gfx950")
    def k():
        gcn.vgpr(200)
        gcn.vgpr(100)

    with pytest.raises(RuntimeError, match="out of VGPRs"):
        k.asm()


def test_register_bool_is_an_error():
    @kernel(block=64, target="gfx950")
    def k():
        x = gcn.vgpr()
        if x:  # noqa
            pass

    with pytest.raises(TypeError, match="truth value"):
        k.asm()


# -- kernel args / ABI ------------------------------------------------------------

def test_arg_prologue_and_metadata():
    @kernel(block=128, target="gfx950")
    def k(a: Ptr, b: Ptr, n: u32, scale: f32, c: Ptr):
        pass

    ls = lines(k)
    # a(0) b(8) n(16) scale(20) c(24): 32 bytes -> one coalesced dwordx8
    assert ls[:2] == ["s_load_dwordx8 s[8:15], s[0:1], 0", "s_waitcnt lgkmcnt(0)"]
    asm = k.asm()
    assert ".kernarg_segment_size: 32" in asm
    assert "{.name: a, .offset: 0, .size: 8, .value_kind: global_buffer" in asm
    assert "{.offset: 16, .size: 4, .value_kind: by_value}" in asm  # 'n' is YAML-ambiguous
    assert "{.name: scale, .offset: 20, .size: 4, .value_kind: by_value}" in asm
    assert ".reqd_workgroup_size: [128, 1, 1]" in asm


def test_descriptor_per_target():
    @kernel(block=64, target="gfx950")
    def k():
        acc = gcn.agpr(8)
        v = gcn.vgpr(10)
        gcn.v_accvgpr_write_b32(acc[7], v[9])

    asm = k.asm("gfx950")
    assert ".amdhsa_accum_offset 12" in asm            # 11 VGPRs -> 12
    assert ".amdhsa_next_free_vgpr 20" in asm          # 12 + 8 AGPRs
    asm = k.asm("gfx908")
    assert ".amdhsa_accum_offset" not in asm
    with pytest.raises(RuntimeError, match="no AGPRs"):
        k.asm("gfx1250")


def test_gfx1250_abi():
    @kernel(block=(32, 4), target="gfx1250", lint=False)
    def k(out: Ptr):
        x = gcn.workgroup_id(0)
        y = gcn.workgroup_id(1)
        ty = gcn.thread_id(1)
        assert str(x) == "ttmp9"
        gcn.v_mov_b32(gcn.vgpr(), y)
        gcn.v_mov_b32(gcn.vgpr(), ty)

    asm = k.asm()
    ls = lines(k)
    assert "s_and_b32 s4, ttmp7, 0xffff" in ls            # s[2:3] = out
    assert "v_bfe_u32 v1, v0, 10, 10" in ls
    assert ".amdhsa_wavefront_size32 1" in asm
    assert ".amdhsa_system_sgpr_workgroup_id_y 1" in asm
    assert ".amdhsa_system_vgpr_workitem_id 1" in asm
    assert "accum_offset" not in asm and "ieee_mode" not in asm


# -- operator sugar ---------------------------------------------------------------

@pytest.mark.parametrize("target,add,cmp_mask", [("gfx950", "v_add_u32", "s[6:7]"),
                                                 ("gfx1250", "v_add_nc_u32", "s3")])
def test_sugar_selection(target, add, cmp_mask):
    @kernel(block=64, target=target, lint=False)
    def k(n: u32):
        t = gcn.thread_id()
        a = t + n                    # VALU add, SGPR in src0
        b = t * 8                    # power of two -> shift
        c = t * 7                    # mul_lo
        f = gcn.vgpr(dtype=f32)
        g = f - 1.5                  # float sub with constant second -> subrev
        m = t < n                    # vector compare -> lane mask
        s = n + 3                    # scalar add
        sc = n < 10                  # scalar compare
        n += 1

    ls = lines(k)
    assert f"{add} v1, s{'8' if target == 'gfx950' else '4'}, v0" in ls[2:] or any(
        l.startswith(add) for l in ls)
    assert any(l.startswith("v_lshlrev_b32") and ", 3, v0" in l for l in ls)
    assert any(l.startswith("v_mul_lo_u32") for l in ls)
    assert any(l.startswith("v_subrev_f32") and "1.5" in l for l in ls)
    assert any(l.startswith("v_cmp_lt_u32_e64 " + cmp_mask) for l in ls)
    assert any(l.startswith("s_add_u32") and l.endswith(", 3") for l in ls)
    assert any(l.startswith("s_cmp_lt_u32") for l in ls)


def test_sugar_gfx9_literal_materialization():
    @kernel(block=64, target="gfx950", lint=False)
    def k():
        t = gcn.thread_id()
        x = t * 1000                 # VOP3 on gfx9 can't take a literal
        m = t < 5000

    ls = lines(k)
    assert "s_mov_b32 s5, 0x3e8" in ls
    assert any(l.startswith("v_mul_lo_u32") and "s5" in l for l in ls)
    assert any(l.startswith("v_cmp_gt_u32_e64") or ("v_cmp_lt_u32_e64" in l and "s" in l.split(",")[-1])
               for l in ls)


def test_scalar_compare_with_constant_first():
    @kernel(block=64, target="gfx950", lint=False)
    def k(n: u32):
        c = 10 < n
    assert "s_cmp_gt_u32 s5, 10" in lines(k)


# -- control flow -------------------------------------------------------------------

def test_if_else_structure():
    @kernel(block=64, target="gfx950", lint=False)
    def k(n: u32):
        t = gcn.thread_id()
        v = gcn.vgpr()
        with gcn.if_(t < n):
            gcn.v_mov_b32(v, 1)
        with gcn.else_():
            gcn.v_mov_b32(v, 2)

    b = body(k)
    seq = [l.strip() for l in b.splitlines() if l.strip()]
    assert seq[2:] == [
        "v_cmp_lt_u32_e64 s[6:7], v0, s5",
        "s_and_saveexec_b64 s[8:9], s[6:7]",      # S = exec, exec &= mask
        "s_xor_b64 s[8:9], exec, s[8:9]",         # S = else lanes
        "s_cbranch_execz .LElse_0",
        "v_mov_b32 v1, 1",
        ".LElse_0:",
        "s_or_saveexec_b64 s[8:9], s[8:9]",       # S = then lanes, exec = all
        "s_xor_b64 exec, exec, s[8:9]",           # exec = else lanes
        "s_cbranch_execz .LEndIf_1",
        "v_mov_b32 v1, 2",
        ".LEndIf_1:",
        "s_or_b64 exec, exec, s[8:9]",
        "s_endpgm"]


def test_uniform_if_and_loops():
    @kernel(block=64, target="gfx1250", lint=False)
    def k(n: u32):
        with gcn.if_(n == 0):
            gcn.s_nop(0)
        with gcn.else_():
            gcn.s_nop(1)
        with gcn.for_range(0, n) as i:
            gcn.s_nop(2)
        with gcn.loop() as lp:
            lp.break_if(n > 3)

    ls = lines(k)
    assert "s_cbranch_scc0 .LElse_0" in ls
    assert "s_branch .LEndIf_1" in ls
    assert "s_cmp_ge_u32 s3, s2" in ls and "s_cbranch_scc1 .LForEnd_3" in ls
    assert "s_cmp_lt_u32 s3, s2" in ls and "s_cbranch_scc1 .LFor_2" in ls


def test_else_must_follow_if():
    @kernel(block=64, target="gfx950")
    def k():
        with gcn.else_():
            pass
    with pytest.raises(RuntimeError, match="must directly follow"):
        k.asm()


# -- portable macros ------------------------------------------------------------------

def test_portable_memory_and_waits():
    def make(t):
        @kernel(block=64, target=t, lint=False)
        def k(p: Ptr):
            v = gcn.vgpr(4)
            o = gcn.thread_id() * 16
            gcn.global_load(v, p, o, offset=64)
            gcn.wait_vmem()
            gcn.lds_store(o, v)
            gcn.sync_lds()
            gcn.global_store(p, o, v[0:2])
        return k

    l9, l12 = lines(make("gfx950")), lines(make("gfx1250"))
    assert "global_load_dwordx4 v[2:5], v1, s[6:7] offset:64" in l9
    assert "global_load_b128 v[2:5], v1, s[2:3] offset:64" in l12
    assert "s_waitcnt vmcnt(0)" in l9 and "s_wait_loadcnt 0" in l12
    assert "ds_write_b128 v1, v[2:5]" in l9 and "ds_store_b128 v1, v[2:5]" in l12
    assert "s_barrier" in l9 and "s_barrier_signal -1" in l12 and "s_barrier_wait -1" in l12
    assert "global_store_dwordx2 v1, v[2:3], s[6:7]" in l9


def test_wait_validation():
    @kernel(block=64, target="gfx1250")
    def k():
        gcn.wait(vm=0)
    with pytest.raises(ValueError, match="split counters"):
        k.asm()


def test_buffer_rsrc_layouts():
    def make(t):
        @kernel(block=64, target=t, lint=False)
        def k(p: Ptr):
            gcn.buffer_rsrc(p, 1000)
        return k

    l9, l12 = lines(make("gfx950")), lines(make("gfx1250"))
    assert "s_mov_b32 s11, 0x20000" in l9 and "s_mov_b32 s10, 0x3e8" in l9
    # gfx1250: 45-bit num_records split: low 7 bits -> word1[31:25]
    assert "s_and_b32 s5, s3, 0x1ffffff" in l12           # 57-bit base
    assert f"s_or_b32 s5, s5, {hex((1000 & 0x7F) << 25)}" in l12
    assert f"s_mov_b32 s6, {1000 >> 7}" in l12


def test_isa_check_suggests():
    @kernel(block=64, target="gfx950")
    def k():
        gcn.v_ad_f32(gcn.vgpr(), 1.0, gcn.vgpr())
    with pytest.raises(UnknownInstructionError, match="did you mean.*v_add_f32"):
        k.asm()

    @kernel(block=64, target="gfx950")
    def k2():
        gcn.s_wait_loadcnt(0)
    with pytest.raises(UnknownInstructionError, match="exists on gfx1250"):
        k2.asm()


def test_modifier_formatting():
    @kernel(block=64, target="gfx950", lint=False)
    def k():
        v = gcn.vgpr()
        gcn.v_add_f32_dpp(v, v, v, quad_perm=[1, 0, 3, 2], row_mask=0xF, bound_ctrl=True)
        gcn.v_add_f32(v, -v, abs(v))
        gcn.s_waitcnt("vmcnt(0)")
        gcn.v_mov_b32(v, [gcn.v(4)])

    ls = lines(k)
    assert "v_add_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2] row_mask:15 bound_ctrl" in ls
    assert "v_add_f32 v1, -v1, |v1|" in ls
    assert "s_waitcnt vmcnt(0)" in ls


def test_loc_comments_and_reg_names():
    @kernel(block=64, target="gfx950", loc_comments=True, lint=False)
    def k():
        acc = gcn.vgpr(name="accumulator")
        gcn.v_mov_b32(acc, 0)
    asm = k.asm()
    assert re.search(r"; .*test_dsl.py:\d+", asm)
    assert "v1           accumulator" in asm
