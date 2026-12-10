"""The ``gcn`` namespace: instructions, registers, and macros.

Every attribute that looks like a mnemonic emits that one instruction::

    gcn.v_add_f32(d, a, b)                    # v_add_f32 v3, v1, v2
    gcn.global_load_dword(d, voff, ptr, offset=16)
    gcn.v_mfma_f32_32x32x8_f16(acc, a, b, acc)
    gcn.s_waitcnt("vmcnt(0) lgkmcnt(0)")       # string operands are verbatim

Everything else here is a *macro*: a named, documented sequence of
instructions that is the same every time and that you could write by
hand. Macros are target-aware - the same kernel source can be assembled
for gfx950 (CDNA4, wave64) and gfx1250 (CDNA5, wave32) when it sticks to
the portable helpers (``wait``, ``global_load``, ``barrier``, ``if_``,
``wave_reduce`` ...).
"""

from __future__ import annotations

import struct
from contextlib import contextmanager
from typing import Iterator

from pygcn import types as T
from pygcn._trace import get_ctx
from pygcn.ir import Comment, GPR, Imm, Label, LabelRef, Mod, Raw, Special
from pygcn.ops import emit, inst, make_emitter, to_operand
from pygcn.regs import (NegMask, Reg, SCC, agpr, fixed, is_inline_constant, lane_mask,
                        sgpr, specials, vgpr)

__all__ = [
    "v", "s", "a", "ttmp", "ptr_add",
    "inst", "emit", "vgpr", "sgpr", "agpr", "lane_mask", "fixed", "scope", "target",
    "label", "fresh_label", "branch", "raw", "comment", "neg", "abs_", "sext", "imm_f32",
    "wait", "wait_vmem", "wait_smem", "wait_lds", "wait_all", "barrier", "sync_lds",
    "lds_alloc", "thread_id", "workgroup_id", "lane_id", "wave_id", "num_workgroups",
    "mov", "ptr_add", "readfirstlane", "global_load", "global_store", "scalar_load", "lds_load",
    "lds_store", "buffer_rsrc", "buffer_load", "buffer_store", "if_", "else_", "loop",
    "for_range", "wave_reduce", "wave_broadcast", "end",
]


# ---------------------------------------------------------------------------
# Namespace plumbing
# ---------------------------------------------------------------------------

_MNEMONIC_PREFIXES = ("s_", "v_", "ds_", "global_", "buffer_", "flat_", "scratch_",
                      "tensor_", "image_", "tbuffer_", "exp")
_SPECIALS = {"exec", "exec_lo", "exec_hi", "vcc", "vcc_lo", "vcc_hi", "m0", "scc", "off",
             "null"}


def __getattr__(name: str):
    if name in _SPECIALS:
        return getattr(specials, name)
    if name.startswith(_MNEMONIC_PREFIXES):
        return make_emitter(name)
    raise AttributeError(
        f"pygcn.gcn has no attribute {name!r} (instruction mnemonics must start with one of "
        f"{', '.join(_MNEMONIC_PREFIXES)}; use gcn.inst.{name}(...) to force)")


def v(i: int, j: int | None = None) -> Reg:
    """Physical VGPR view: ``v(5)`` -> v5, ``v(4, 7)`` -> v[4:7] (inclusive)."""
    return fixed("v", i, 1 if j is None else j - i + 1)


def s(i: int, j: int | None = None) -> Reg:
    """Physical SGPR view: ``s(0, 1)`` -> s[0:1] (inclusive)."""
    return fixed("s", i, 1 if j is None else j - i + 1)


def a(i: int, j: int | None = None) -> Reg:
    """Physical AGPR view: ``a(0, 3)`` -> a[0:3] (inclusive)."""
    return fixed("a", i, 1 if j is None else j - i + 1)


def ttmp(i: int, j: int | None = None) -> Reg:
    """Trap temporary SGPR view (gfx1250 workgroup IDs live in ttmp7/ttmp9)."""
    return fixed("ttmp", i, 1 if j is None else j - i + 1)


def target():
    """The :class:`~pygcn.target.Target` being traced."""
    return get_ctx().target


def scope():
    """``with gcn.scope():`` - free every register allocated inside on exit."""
    return get_ctx().scope()


def raw(text: str) -> None:
    """Emit a verbatim assembly line (escape hatch)."""
    from pygcn._trace import caller_loc
    get_ctx().emit(Raw(text, caller_loc()))


def comment(text: str) -> None:
    get_ctx().emit(Comment(text))


def fresh_label(prefix: str = "L") -> LabelRef:
    return LabelRef(get_ctx().fresh_label(prefix))


def label(name: str | LabelRef | None = None) -> LabelRef:
    """Place a label here. ``gcn.label()`` creates a fresh unique one."""
    ctx = get_ctx()
    if name is None:
        name = ctx.fresh_label("L")
    if isinstance(name, LabelRef):
        name = name.name
    ctx.emit(Label(name))
    return LabelRef(name)


def branch(target_label: LabelRef | str) -> None:
    emit("s_branch", target_label if isinstance(target_label, LabelRef) else LabelRef(target_label))


def neg(x):
    return Mod(to_operand(x), neg=True)


def abs_(x):
    return Mod(to_operand(x), abs=True)


def sext(x):
    return Mod(to_operand(x), sext=True)


def imm_f32(x: float) -> int:
    """Bit pattern of an f32 constant (exact literal, no assembler rounding)."""
    return struct.unpack("<I", struct.pack("<f", x))[0]


def end() -> None:
    """``s_endpgm``."""
    emit("s_endpgm")


# ---------------------------------------------------------------------------
# Waits and barriers (portable)
# ---------------------------------------------------------------------------

def wait(*, vm: int | None = None, lgkm: int | None = None, exp: int | None = None,
         load: int | None = None, store: int | None = None, ds: int | None = None,
         km: int | None = None, x: int | None = None, async_: int | None = None,
         tensor: int | None = None) -> None:
    """Wait for memory counters (``s_waitcnt`` on gfx9, ``s_wait_*cnt`` on gfx12).

    Portable names: ``load`` (vector memory loads), ``store`` (vector memory
    stores), ``ds`` (LDS), ``km`` (scalar memory / messages).
    gfx9 names: ``vm``, ``lgkm``, ``exp``. gfx12 extras: ``x``, ``async_``,
    ``tensor``.

    On gfx9 the portable counters fold conservatively: ``load``/``store`` ->
    ``vmcnt`` (gfx9 counts both in vmcnt), ``ds``/``km`` -> ``lgkmcnt``
    (``km`` other than 0 is rejected because SMEM returns out of order).
    """
    t = get_ctx().target
    if t.is_gfx9:
        if any(v is not None for v in (x, async_, tensor)):
            raise ValueError(f"{t.name} has no xcnt/asynccnt/tensorcnt")
        if km not in (None, 0):
            raise ValueError("scalar memory returns out of order; only km=0 is meaningful")
        vms = [v for v in (vm, load, store) if v is not None]
        lgs = [v for v in (lgkm, ds, km) if v is not None]
        parts = []
        if vms:
            parts.append(f"vmcnt({min(vms)})")
        if exp is not None:
            parts.append(f"expcnt({exp})")
        if lgs:
            parts.append(f"lgkmcnt({min(lgs)})")
        if not parts:
            raise ValueError("gcn.wait() needs at least one counter")
        emit("s_waitcnt", " ".join(parts))
        return
    if vm is not None or lgkm is not None or exp is not None:
        raise ValueError(f"{t.name} uses split counters: pass load=/store=/ds=/km= instead "
                         "of vm=/lgkm=")
    pairs = [("loadcnt", load), ("storecnt", store), ("dscnt", ds), ("kmcnt", km),
             ("xcnt", x), ("asynccnt", async_), ("tensorcnt", tensor)]
    done = False
    for name, v in pairs:
        if v is not None:
            emit(f"s_wait_{name}", v)
            done = True
    if not done:
        raise ValueError("gcn.wait() needs at least one counter")


def wait_vmem(n: int = 0) -> None:
    """Wait until at most ``n`` vector-memory loads are outstanding."""
    wait(load=n)


def wait_smem() -> None:
    """Wait for all scalar-memory loads (``lgkmcnt(0)`` / ``s_wait_kmcnt 0``)."""
    wait(km=0)


def wait_lds(n: int = 0) -> None:
    """Wait until at most ``n`` LDS ops are outstanding."""
    wait(ds=n)


def wait_all() -> None:
    t = get_ctx().target
    if t.is_gfx9:
        wait(vm=0, lgkm=0)
    else:
        wait(load=0, store=0, ds=0, km=0)


def barrier() -> None:
    """Workgroup execution barrier (``s_barrier`` / ``s_barrier_signal+wait``)."""
    t = get_ctx().target
    if t.is_gfx12:
        emit("s_barrier_signal", -1)
        emit("s_barrier_wait", -1)
    else:
        emit("s_barrier")


def sync_lds() -> None:
    """Make this wave's LDS writes visible to the workgroup, then barrier."""
    wait_lds(0)
    barrier()


# ---------------------------------------------------------------------------
# LDS allocation
# ---------------------------------------------------------------------------

class LDSBuffer:
    def __init__(self, offset: int, nbytes: int, name: str) -> None:
        self.offset = offset
        self.nbytes = nbytes
        self.name = name

    def __repr__(self) -> str:
        return f"<LDS {self.name or 'buf'} [{self.offset}:{self.offset + self.nbytes}]>"


def lds_alloc(nbytes: int, align: int = 16, name: str = "") -> LDSBuffer:
    """Reserve ``nbytes`` of LDS (static; sets group_segment_fixed_size)."""
    ctx = get_ctx()
    off = (ctx.lds_offset + align - 1) // align * align
    if off + nbytes > ctx.target.max_lds:
        raise RuntimeError(f"LDS overflow: {off + nbytes} > {ctx.target.max_lds} bytes")
    ctx.lds_offset = off + nbytes
    ctx.lds_allocs.append((name, off, nbytes))
    return LDSBuffer(off, nbytes, name)


# ---------------------------------------------------------------------------
# ABI values: IDs
# ---------------------------------------------------------------------------

def _abi():
    ctx = get_ctx()
    abi = getattr(ctx, "abi", None)
    if abi is None:
        raise RuntimeError("kernel ABI not initialised (use @pygcn.kernel)")
    return abi


def _cached(key, fn):
    """Cache derived ABI values - only when computed outside control flow.

    A VALU op inside a divergent ``if_`` only writes active lanes, so a value
    first computed there must not be reused outside.
    """
    ctx = get_ctx()
    if key in ctx.cache:
        return ctx.cache[key]
    v = fn()
    if not ctx._if_stack and not getattr(ctx, "_loop_depth", 0):
        ctx.cache[key] = v
    return v


def thread_id(dim: int = 0) -> Reg:
    """Work-item ID within the workgroup along ``dim`` (VGPR)."""
    abi = _abi()
    t = abi.target
    bx, by, bz = abi.block
    if dim > 0 and abi.block[dim] == 1:
        raise ValueError(f"block dim {dim} has size 1; thread_id({dim}) is always 0")
    if not t.packed_tid:
        return fixed("v", dim, 1, T.u32)
    if dim == 0 and by == 1 and bz == 1:
        return fixed("v", 0, 1, T.u32)  # Y/Z bits are zero for 1-D blocks

    def compute():
        r = vgpr(dtype=T.u32, name=f"tid.{'xyz'[dim]}")
        if dim == 0:
            emit("v_and_b32", r, 0x3FF, fixed("v", 0))
        else:
            emit("v_bfe_u32", r, fixed("v", 0), 10 * dim, 10)
        return r
    return _cached(("tid", dim), compute)


def workgroup_id(dim: int = 0) -> Reg | GPR:
    """Workgroup ID along ``dim`` (SGPR, or TTMP9 on gfx1250)."""
    abi = _abi()
    ctx = get_ctx()
    ctx.wg_id_used[dim] = True
    t = abi.target
    if not t.architected_sgprs:
        return abi.wg_id_regs[dim]
    # gfx1250: TTMP9 = grid X, TTMP7 = {Z[15:0], Y[15:0]} (LLVM AMDGPULegalizerInfo, architected SGPRs).
    if dim == 0:
        return fixed("ttmp", 9, 1, T.u32)

    def compute():
        r = sgpr(dtype=T.u32, name=f"wg.{'xyz'[dim]}")
        if dim == 1:
            emit("s_and_b32", r, fixed("ttmp", 7), 0xFFFF)
        else:
            emit("s_lshr_b32", r, fixed("ttmp", 7), 16)
        return r
    return _cached(("wgid", dim), compute)


def num_workgroups(dim: int = 0) -> Reg:
    """Grid size in workgroups along ``dim`` (loaded from the hidden kernargs)."""
    abi = _abi()
    return _cached(("nwg", dim), lambda: abi.load_hidden(f"hidden_block_count_{'xyz'[dim]}"))


def lane_id() -> Reg:
    """Lane index within the wave (0..wave_size-1), VGPR."""
    def compute():
        t = get_ctx().target
        r = vgpr(dtype=T.u32, name="lane_id")
        emit("v_mbcnt_lo_u32_b32", r, -1, 0)
        if t.wave_size == 64:
            emit("v_mbcnt_hi_u32_b32", r, -1, r)
        return r
    return _cached(("lane",), compute)


def wave_id() -> Reg:
    """Wave index within the workgroup (SGPR) = readfirstlane(tid_flat / wave)."""
    def compute():
        t = get_ctx().target
        abi = _abi()
        if abi.block[1] != 1 or abi.block[2] != 1:
            raise NotImplementedError("wave_id() for multi-dimensional blocks")
        v = vgpr()
        emit("v_lshrrev_b32", v, t.wave_size.bit_length() - 1, thread_id(0))
        s = sgpr(dtype=T.u32, name="wave_id")
        emit("v_readfirstlane_b32", s, v)
        v.free()
        return s
    return _cached(("wave",), compute)


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------

def mov(dst: Reg, src) -> Reg:
    """Copy ``src`` into ``dst`` (``s_mov``/``v_mov``/``v_accvgpr_*``; per-dword)."""
    n = dst.count
    if dst.kind == "s":
        if n == 2 and (not isinstance(src, Reg) or src.count == 2):
            emit("s_mov_b64", dst, src)
            return dst
        for i in range(n):
            emit("s_mov_b32", dst[i], src[i] if isinstance(src, Reg) else src)
        return dst
    for i in range(n):
        s = src[i] if isinstance(src, Reg) and src.count > 1 else src
        if dst.kind == "a":
            emit("v_accvgpr_write_b32", dst[i], s)
        elif isinstance(s, Reg) and s.kind == "a":
            emit("v_accvgpr_read_b32", dst[i], s)
        else:
            emit("v_mov_b32", dst[i], s)
    return dst


def ptr_add(ptr: Reg, offset, dst: Reg | None = None) -> Reg:
    """64-bit SGPR pointer += 32-bit offset (``s_add_u32`` + ``s_addc_u32``).

    ``offset`` may be a Python int (may exceed 32 bits) or a 32-bit SGPR.
    In place unless ``dst`` is given.
    """
    dst = dst if dst is not None else ptr
    if isinstance(offset, int):
        emit("s_add_u32", dst[0], ptr[0], offset & 0xFFFFFFFF)
        emit("s_addc_u32", dst[1], ptr[1], (offset >> 32) & 0xFFFFFFFF)
    else:
        emit("s_add_u32", dst[0], ptr[0], offset)
        emit("s_addc_u32", dst[1], ptr[1], 0)
    return dst


def readfirstlane(v: Reg, dst: Reg | None = None) -> Reg:
    """``v_readfirstlane_b32``: a (uniform) VGPR value -> SGPR."""
    dst = dst if dst is not None else sgpr(dtype=v.dtype)
    for i in range(v.count):
        emit("v_readfirstlane_b32", dst[i] if v.count > 1 else dst, v[i] if v.count > 1 else v)
    return dst


# ---------------------------------------------------------------------------
# Memory (portable spelling)
# ---------------------------------------------------------------------------

def _addr_operands(base: Reg, voffset):
    """Global addressing: SGPR-pair base + 32-bit VGPR offset, or VGPR-pair address."""
    if base.kind == "s":
        if voffset is None:
            raise ValueError("SGPR base needs a VGPR byte offset (global saddr mode)")
        return voffset, base
    if base.kind == "v" and base.count == 2:
        if voffset is not None:
            raise ValueError("VGPR-pair address already includes the offset")
        return base, specials.off
    raise TypeError(f"bad global base {base!r}: want an SGPR pair or a VGPR pair")


def global_load(dst: Reg, base: Reg, voffset: Reg | None = None, *, offset: int = 0,
                **mods) -> Reg:
    """Load ``dst.count`` dwords: ``global_load_dword[xN]`` / ``global_load_bN``."""
    t = get_ctx().target
    vaddr, saddr = _addr_operands(base, voffset)
    emit(f"global_load_{t.mem_suffix(dst.count)}", dst, vaddr, saddr,
         offset=offset or None, **mods)
    return dst


def global_store(base: Reg, voffset: Reg | None, src: Reg, *, offset: int = 0, **mods) -> None:
    """Store ``src.count`` dwords: ``global_store_dword[xN]`` / ``global_store_bN``."""
    t = get_ctx().target
    vaddr, saddr = _addr_operands(base, voffset)
    emit(f"global_store_{t.mem_suffix(src.count)}", vaddr, src, saddr,
         offset=offset or None, **mods)


def scalar_load(dst: Reg, base: Reg, offset: int | Reg = 0, **mods) -> Reg:
    """``s_load_dword[xN]`` / ``s_load_bN``: uniform load into SGPRs."""
    t = get_ctx().target
    emit(f"s_load_{t.smem_suffix(dst.count)}", dst, base, offset, **mods)
    return dst


def lds_load(dst: Reg, addr: Reg, *, offset: int = 0, **mods) -> Reg:
    """LDS read of ``dst.count`` dwords (``ds_read_bN`` / ``ds_load_bN``)."""
    t = get_ctx().target
    ld, _ = t.ds_suffix(dst.count)
    emit(ld, dst, addr, offset=offset or None, **mods)
    return dst


def lds_store(addr: Reg, src: Reg, *, offset: int = 0, **mods) -> None:
    """LDS write of ``src.count`` dwords (``ds_write_bN`` / ``ds_store_bN``)."""
    t = get_ctx().target
    _, st = t.ds_suffix(src.count)
    emit(st, addr, src, offset=offset or None, **mods)


def buffer_rsrc(base: Reg, num_records: int | Reg = 0xFFFFFFFF, *, stride: int = 0,
                dst: Reg | None = None) -> Reg:
    """Build a raw buffer resource descriptor (V#) in 4 aligned SGPRs.

    gfx9: ``{base_lo, base_hi | stride<<16, num_records, 0x00020000}``.
    gfx1250: 57-bit base, 45-bit num_records split over words 1-3 (layout from
    LLVM ``AMDGPULegalizerInfo::legalizePointerAsRsrcIntrin``).
    """
    t = get_ctx().target
    d = dst if dst is not None else sgpr(4, align=4, name="rsrc")
    if t.is_gfx9:
        emit("s_mov_b32", d[0], base[0])
        if stride:
            emit("s_and_b32", d[1], base[1], 0xFFFF)
            emit("s_or_b32", d[1], d[1], stride << 16)
        else:
            emit("s_and_b32", d[1], base[1], 0xFFFF)
        emit("s_mov_b32", d[2], num_records)
        emit("s_mov_b32", d[3], 0x00020000)
        return d
    # gfx1250
    if stride >= (1 << 14):
        raise ValueError("gfx1250 V# stride field is 14 bits (use stride scale manually)")
    emit("s_mov_b32", d[0], base[0])
    if isinstance(num_records, int):
        nr = num_records & ((1 << 45) - 1)
        emit("s_and_b32", d[1], base[1], 0x01FFFFFF)
        if nr & 0x7F:
            emit("s_or_b32", d[1], d[1], (nr & 0x7F) << 25)
        emit("s_mov_b32", d[2], (nr >> 7) & 0xFFFFFFFF)
        emit("s_mov_b32", d[3], ((nr >> 39) & 0x3F) | (stride << 12))
    else:
        tmp = sgpr()
        emit("s_lshl_b32", tmp, num_records, 25)
        emit("s_and_b32", d[1], base[1], 0x01FFFFFF)
        emit("s_or_b32", d[1], d[1], tmp)
        emit("s_lshr_b32", d[2], num_records, 7)
        emit("s_mov_b32", d[3], stride << 12)
        tmp.free()
    return d


def buffer_load(dst: Reg, voffset: Reg, rsrc: Reg, soffset=0, *, offset: int = 0,
                **mods) -> Reg:
    """``buffer_load_dword[xN] dst, voffset, rsrc, soffset offen`` (raw buffer)."""
    t = get_ctx().target
    emit(f"buffer_load_{t.mem_suffix(dst.count)}", dst, voffset, rsrc, soffset,
         offen=True, offset=offset or None, **mods)
    return dst


def buffer_store(src: Reg, voffset: Reg, rsrc: Reg, soffset=0, *, offset: int = 0,
                 **mods) -> None:
    t = get_ctx().target
    emit(f"buffer_store_{t.mem_suffix(src.count)}", src, voffset, rsrc, soffset,
         offen=True, offset=offset or None, **mods)


# ---------------------------------------------------------------------------
# Control flow
# ---------------------------------------------------------------------------

class _IfRecord:
    def __init__(self, saved: Reg | None, else_label: str, close_index: int | None) -> None:
        self.saved = saved
        self.else_label = else_label
        self.close_index = close_index


@contextmanager
def if_(cond) -> Iterator[None]:
    """Structured ``if``.

    * lane mask (from a vector compare) -> EXEC masking::

          s_and_saveexec_b64 S, M      ; S = old exec, exec &= M
          s_xor_b64          S, exec, S ; S = lanes for the (optional) else
          s_cbranch_execz    .Lelse
          <body>
        .Lelse:
          s_or_b64 exec, exec, S        ; restore

    * ``~mask`` uses ``s_andn2_saveexec`` (``s_and_not1_saveexec`` on gfx12).
    * SCC (from a scalar compare) -> uniform branch ``s_cbranch_scc0``.

    May be followed by ``with gcn.else_():``.
    """
    ctx = get_ctx()
    t = ctx.target
    sfx = t.mask_suffix
    else_lbl = ctx.fresh_label("Else")
    if isinstance(cond, SCC):
        emit("s_cbranch_scc1" if cond.negated else "s_cbranch_scc0", LabelRef(else_lbl))
        rec = _IfRecord(None, else_lbl, None)
        ctx._if_stack.append(rec)
        try:
            yield
        finally:
            ctx._if_stack.pop()
        ctx.emit(Label(else_lbl))
        ctx._last_if = (rec, len(ctx.statements))
        return
    negate = isinstance(cond, NegMask)
    mask = cond.mask if negate else cond
    if not (isinstance(mask, Reg) and mask.kind == "s"):
        raise TypeError("gcn.if_ needs a lane mask (vector compare), ~mask, or SCC "
                        f"(scalar compare); got {cond!r}")
    saved = lane_mask(name="saved_exec")
    exec_ = Special(t.exec_reg)
    if negate:
        op = "s_and_not1_saveexec" if t.is_gfx12 else "s_andn2_saveexec"
        emit(op + sfx, saved, mask)
    else:
        emit("s_and_saveexec" + sfx, saved, mask)
    emit("s_xor" + sfx, saved, exec_, saved)
    emit("s_cbranch_execz", LabelRef(else_lbl))
    rec = _IfRecord(saved, else_lbl, None)
    ctx._if_stack.append(rec)
    try:
        yield
    finally:
        ctx._if_stack.pop()
    ctx.emit(Label(else_lbl))
    emit("s_or" + sfx, exec_, exec_, saved)
    rec.close_index = len(ctx.statements) - 1
    ctx._last_if = (rec, len(ctx.statements))
    saved.free()


@contextmanager
def else_() -> Iterator[None]:
    """``else`` branch for the ``gcn.if_`` block that *immediately* precedes it."""
    ctx = get_ctx()
    t = ctx.target
    last = getattr(ctx, "_last_if", None)
    if last is None or last[1] != len(ctx.statements):
        raise RuntimeError("gcn.else_() must directly follow a `with gcn.if_(...)` block")
    rec, _ = last
    ctx._last_if = None
    end_lbl = ctx.fresh_label("EndIf")
    if rec.saved is None:
        # Uniform: then-branch falls into the else label; insert a skip branch.
        lbl_stmt = ctx.statements.pop()  # the else label
        emit("s_branch", LabelRef(end_lbl))
        ctx.emit(lbl_stmt)
        ctx._if_stack.append(rec)
        try:
            yield
        finally:
            ctx._if_stack.pop()
        ctx.emit(Label(end_lbl))
        return
    sfx = t.mask_suffix
    exec_ = Special(t.exec_reg)
    # Drop the closing s_or emitted by if_ and re-own the saved mask.
    closing = ctx.statements.pop()
    assert closing.mnemonic.startswith("s_or"), closing
    saved = rec.saved
    get_ctx().file_for("s").reserve(saved.index, saved.count)
    saved._freed = False
    # S holds else-lanes; exec holds then-lanes (possibly 0).
    emit("s_or_saveexec" + sfx, saved, saved)       # S = then-lanes, exec = then|else
    emit("s_xor" + sfx, exec_, exec_, saved)        # exec = else-lanes
    emit("s_cbranch_execz", LabelRef(end_lbl))
    ctx._if_stack.append(rec)
    try:
        yield
    finally:
        ctx._if_stack.pop()
    ctx.emit(Label(end_lbl))
    emit("s_or" + sfx, exec_, exec_, saved)
    saved.free()


class _Loop:
    def __init__(self, top: str, end: str) -> None:
        self.top = LabelRef(top)
        self.end = LabelRef(end)

    def break_if(self, cond: SCC) -> None:
        """Leave the loop when the (uniform) SCC condition holds."""
        if not isinstance(cond, SCC):
            raise TypeError("break_if needs a scalar (SCC) condition; loops are uniform")
        emit("s_cbranch_scc0" if cond.negated else "s_cbranch_scc1", self.end)

    def continue_if(self, cond: SCC) -> None:
        if not isinstance(cond, SCC):
            raise TypeError("continue_if needs a scalar (SCC) condition")
        emit("s_cbranch_scc0" if cond.negated else "s_cbranch_scc1", self.top)

    def break_if_execz(self) -> None:
        emit("s_cbranch_execz", self.end)


@contextmanager
def loop() -> Iterator[_Loop]:
    """Uniform infinite loop; leave it with ``lp.break_if(scc_cond)``::

        with gcn.loop() as lp:
            ...
            lp.break_if(i >= n)
    """
    ctx = get_ctx()
    top, end_ = ctx.fresh_label("Loop"), ctx.fresh_label("LoopEnd")
    ctx.emit(Label(top))
    ctx._loop_depth = getattr(ctx, "_loop_depth", 0) + 1
    try:
        yield _Loop(top, end_)
    finally:
        ctx._loop_depth -= 1
    emit("s_branch", LabelRef(top))
    ctx.emit(Label(end_))


@contextmanager
def for_range(start, stop, step: int = 1, *, counter: Reg | None = None) -> Iterator[Reg]:
    """Uniform counted loop with an SGPR induction variable::

        with gcn.for_range(0, k_tiles) as k:   # k is an SGPR
            ...

    Emits a guarded do-while (the guard is omitted when ``start``/``stop``
    are Python ints and the trip count is known to be positive).
    """
    ctx = get_ctx()
    i = counter if counter is not None else sgpr(dtype=T.u32, name="i")
    emit("s_mov_b32", i, start)
    top, end_ = ctx.fresh_label("For"), ctx.fresh_label("ForEnd")
    static = isinstance(start, int) and isinstance(stop, int)
    if static and stop <= start:
        raise ValueError(f"for_range({start}, {stop}) has zero trips")
    if not static:
        emit("s_cmp_ge_u32", i, stop)
        emit("s_cbranch_scc1", LabelRef(end_))
    ctx.emit(Label(top))
    ctx._loop_depth = getattr(ctx, "_loop_depth", 0) + 1
    try:
        yield i
    finally:
        ctx._loop_depth -= 1
    emit("s_add_u32", i, i, step)
    emit("s_cmp_lt_u32", i, stop)
    emit("s_cbranch_scc1", LabelRef(top))
    ctx.emit(Label(end_))
    if counter is None:
        i.free()


# ---------------------------------------------------------------------------
# Wave-level collectives
# ---------------------------------------------------------------------------

_REDUCE_OPS = {
    ("add", "f32"): "v_add_f32", ("max", "f32"): "v_max_f32", ("min", "f32"): "v_min_f32",
    ("add", "u32"): None, ("max", "u32"): "v_max_u32", ("min", "u32"): "v_min_u32",
    ("max", "i32"): "v_max_i32", ("min", "i32"): "v_min_i32",
    ("and", "u32"): "v_and_b32", ("or", "u32"): "v_or_b32", ("xor", "u32"): "v_xor_b32",
}


def wave_reduce(val: Reg, op: str = "add", *, dtype: T.DType | None = None,
                width: int | None = None) -> Reg:
    """Butterfly all-reduce across the wave (result in every lane, in place).

    Uses ``ds_bpermute_b32`` (works on gfx9 and gfx12, all lanes must be
    active): ``log2(width)`` rounds of {address xor, bpermute, wait, op}.
    """
    ctx = get_ctx()
    t = ctx.target
    dt = dtype if dtype is not None else val.dtype or T.f32
    key = (op, "f32" if dt.is_float else ("i32" if dt.is_signed and op in ("max", "min") else "u32"))
    mn = _REDUCE_OPS.get(key, "missing")
    if mn == "missing":
        raise ValueError(f"wave_reduce: unsupported op/dtype {op}/{dt}")
    if mn is None:
        mn = t.v_add_u32
    width = width if width is not None else t.wave_size
    lane = lane_id()
    with scope():
        lane4 = vgpr()
        emit("v_lshlrev_b32", lane4, 2, lane)
        addr = vgpr()
        tmp = vgpr()
        m = 1
        while m < width:
            emit("v_xor_b32", addr, m * 4, lane4)
            emit("ds_bpermute_b32", tmp, addr, val)
            wait_lds(0)
            emit(mn, val, tmp, val)
            m *= 2
    return val


def wave_broadcast(val: Reg, lane: int, dst: Reg | None = None) -> Reg:
    """``v_readlane_b32``: value of ``val`` in ``lane`` -> SGPR."""
    dst = dst if dst is not None else sgpr(dtype=val.dtype)
    emit("v_readlane_b32", dst, val, lane)
    return dst
