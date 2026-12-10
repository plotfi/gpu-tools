"""Register handles, allocation entry points, and operator sugar.

GCN has a *physical* register file, so unlike PTX there is no free
supply of virtual registers. pygcn allocates physical registers for you,
deterministically, first-fit::

    a = gcn.vgpr()                 # v4      (one VGPR)
    q = gcn.vgpr(4)                # v[8:11] (aligned to 2 on gfx90a+)
    p = gcn.sgpr(2)                # s[6:7]  (64-bit pairs are even-aligned)
    acc = gcn.agpr(16)             # a[0:15] (gfx908+/CDNA gfx9 only)

    with gcn.scope():              # everything allocated here is freed on exit
        t = gcn.vgpr()

    a.free()                       # or free explicitly

The allocator's high-water marks become ``.amdhsa_next_free_{s,v}gpr`` /
``accum_offset`` automatically.

Operator sugar
--------------
Each operator emits exactly one instruction (two for 64-bit scalar adds,
which have no single-instruction form) and returns a freshly allocated
register. Scalar-only operands produce ``s_*`` ops; if any operand is a
VGPR the ``v_*`` form is chosen. The register ``dtype`` (default ``u32``)
selects ``_f32`` / ``_u32`` / ``_i32``::

    off = tid * 4                  # v_mul_lo_u32  (or v_lshlrev_b32 for 4 = 1<<2)
    x = a + b                      # v_add_f32 if a.dtype is f32
    m = tid < n                    # v_cmp_lt_u32 s[..], v, s   -> lane mask
    c = sidx < 8                   # s_cmp_lt_u32               -> SCC condition
    i += 1                         # in-place: s_add_u32 i, i, 1

The sugar is not a general algebra layer; for anything else call the
instruction directly (``gcn.v_fma_f32(d, a, b, c)``).
"""

from __future__ import annotations

from typing import Any

from pygcn import types as T
from pygcn._trace import get_ctx
from pygcn.ir import GPR, Imm, Mod, Special

_FLOAT_INLINE = {0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0}


def is_inline_constant(v: Any) -> bool:
    if isinstance(v, bool):
        return True
    if isinstance(v, int):
        return -16 <= v <= 64
    if isinstance(v, float):
        return v in _FLOAT_INLINE or abs(v - 0.15915494309189535) < 1e-12
    return False


class Reg:
    """A handle to an allocated physical register range (or a view of one)."""

    __slots__ = ("kind", "index", "count", "dtype", "name", "_owned", "_freed", "is_mask")

    def __init__(self, kind: str, index: int, count: int = 1, dtype: T.DType | None = None,
                 name: str = "", owned: bool = False, is_mask: bool = False) -> None:
        self.kind = kind
        self.index = index
        self.count = count
        self.dtype = dtype
        self.name = name
        self._owned = owned
        self._freed = False
        self.is_mask = is_mask

    # -- identity -----------------------------------------------------------
    __hash__ = object.__hash__

    @property
    def gpr(self) -> GPR:
        if self._freed:
            raise RuntimeError(f"use of freed register {self}")
        return GPR(self.kind, self.index, self.count)

    def __str__(self) -> str:
        return GPR(self.kind, self.index, self.count).text()

    def __repr__(self) -> str:
        n = f" {self.name!r}" if self.name else ""
        d = f" {self.dtype}" if self.dtype else ""
        return f"<Reg {self}{d}{n}>"

    # -- views ----------------------------------------------------------------
    def __getitem__(self, item) -> "Reg":
        if isinstance(item, slice):
            start, stop, step = item.indices(self.count)
            if step != 1 or stop <= start:
                raise IndexError("register slices must be contiguous and non-empty")
            return Reg(self.kind, self.index + start, stop - start, self.dtype)
        if item < 0:
            item += self.count
        if not 0 <= item < self.count:
            raise IndexError(f"{self}[{item}] out of range")
        return Reg(self.kind, self.index + item, 1, self.dtype)

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        for i in range(self.count):
            yield self[i]

    @property
    def lo(self) -> "Reg":
        return self[0]

    @property
    def hi(self) -> "Reg":
        return self[1]

    def as_(self, dtype: T.DType) -> "Reg":
        """Same registers, different dtype for the operator sugar."""
        return Reg(self.kind, self.index, self.count, dtype, self.name)

    def half(self, which: str):
        """gfx12 true16 half-register operand: ``v1.l`` / ``v1.h``."""
        from pygcn.ir import GPR as _G
        return _HalfReg(_G(self.kind, self.index, 1, which))

    # -- lifetime -------------------------------------------------------------
    def free(self) -> None:
        if not self._owned or self._freed:
            return
        get_ctx().file_for(self.kind).free(self.index, self.count)
        self._freed = True

    # -- source modifiers -----------------------------------------------------
    def __neg__(self) -> Mod:
        return Mod(self.gpr, neg=True)

    def __abs__(self) -> Mod:
        return Mod(self.gpr, abs=True)

    # -- operator sugar ---------------------------------------------------------
    def __add__(self, o): return _binop("add", self, o)
    def __radd__(self, o): return _binop("add", o, self)
    def __sub__(self, o): return _binop("sub", self, o)
    def __rsub__(self, o): return _binop("sub", o, self)
    def __mul__(self, o): return _binop("mul", self, o)
    def __rmul__(self, o): return _binop("mul", o, self)
    def __lshift__(self, o): return _binop("shl", self, o)
    def __rshift__(self, o): return _binop("shr", self, o)
    def __and__(self, o): return _binop("and", self, o)
    def __rand__(self, o): return _binop("and", o, self)
    def __or__(self, o): return _binop("or", self, o)
    def __ror__(self, o): return _binop("or", o, self)
    def __xor__(self, o): return _binop("xor", self, o)
    def __rxor__(self, o): return _binop("xor", o, self)

    def __iadd__(self, o): return _binop("add", self, o, dst=self)
    def __isub__(self, o): return _binop("sub", self, o, dst=self)
    def __imul__(self, o): return _binop("mul", self, o, dst=self)
    def __ilshift__(self, o): return _binop("shl", self, o, dst=self)
    def __irshift__(self, o): return _binop("shr", self, o, dst=self)
    def __iand__(self, o): return _binop("and", self, o, dst=self)
    def __ior__(self, o): return _binop("or", self, o, dst=self)
    def __ixor__(self, o): return _binop("xor", self, o, dst=self)

    def __lt__(self, o): return _cmp("lt", self, o)
    def __le__(self, o): return _cmp("le", self, o)
    def __gt__(self, o): return _cmp("gt", self, o)
    def __ge__(self, o): return _cmp("ge", self, o)
    def __eq__(self, o): return _cmp("eq", self, o)  # type: ignore[override]
    def __ne__(self, o): return _cmp("ne", self, o)  # type: ignore[override]

    def __invert__(self):
        if self.is_mask:
            return NegMask(self)
        raise TypeError("~ is only defined for lane masks and SCC conditions; "
                        "use gcn.s_not_b32 / gcn.v_not_b32 for bitwise NOT")

    def __bool__(self) -> bool:
        raise TypeError(
            "a pygcn register has no Python truth value. Python `if`/`and`/`or` "
            "run at trace time; use `with gcn.if_(cond):` for GPU control flow."
        )


class _HalfReg:
    __slots__ = ("gpr",)

    def __init__(self, gpr: GPR) -> None:
        self.gpr = gpr

    def __str__(self) -> str:
        return str(self.gpr)


class SCC:
    """Result of a scalar comparison (lives in the SCC bit)."""

    __slots__ = ("negated",)

    def __init__(self, negated: bool = False) -> None:
        self.negated = negated

    def __invert__(self) -> "SCC":
        return SCC(not self.negated)

    def __bool__(self) -> bool:
        raise TypeError("SCC has no Python truth value; use `with gcn.if_(cond):`")

    def __repr__(self) -> str:
        return "~SCC" if self.negated else "SCC"


class NegMask:
    """``~mask`` - selects the lanes *not* in ``mask`` (for ``gcn.if_``)."""

    __slots__ = ("mask",)

    def __init__(self, mask: Reg) -> None:
        self.mask = mask

    def __invert__(self) -> Reg:
        return self.mask


# ---------------------------------------------------------------------------
# Allocation entry points
# ---------------------------------------------------------------------------

def _alloc(kind: str, count: int, dtype, align: int | None, name: str, is_mask=False,
           at: int | None = None) -> Reg:
    ctx = get_ctx()
    t = ctx.target
    if at is not None:
        f = ctx.file_for(kind)
        if any(f.is_used(i) for i in range(at, min(at + count, f.size))) or at + count > f.size:
            raise RuntimeError(f"{kind}[{at}:{at + count - 1}] is not free")
        f.reserve(at, count, name)
        r = Reg(kind, at, count, dtype, name, owned=True, is_mask=is_mask)
        if name:
            ctx.reg_names.append((str(r), name))
        ctx.track(r)
        return r
    if align is None:
        if kind == "s":
            align = 4 if count >= 4 else (2 if count == 2 else 1)
        elif kind in ("v", "a"):
            needs_align = t.unified_vgpr_file or t.is_gfx12
            align = 2 if (needs_align and count >= 2) else 1
        else:
            align = 1
    if kind == "a" and not t.max_agprs:
        raise RuntimeError(f"{t.name} has no AGPRs (accumulation registers)")
    idx = ctx.file_for(kind).alloc(count, align, name)
    r = Reg(kind, idx, count, dtype, name, owned=True, is_mask=is_mask)
    if name:
        ctx.reg_names.append((str(r), name))
    ctx.track(r)
    return r


def vgpr(count: int = 1, dtype: T.DType | None = None, *, align: int | None = None,
         name: str = "", at: int | None = None) -> Reg:
    """Allocate ``count`` contiguous VGPRs (``at=`` pins the first index)."""
    if isinstance(count, T.DType):  # vgpr(f32)
        count, dtype = count.dwords, count
    return _alloc("v", count, dtype, align, name, at=at)


def sgpr(count: int = 1, dtype: T.DType | None = None, *, align: int | None = None,
         name: str = "", at: int | None = None) -> Reg:
    """Allocate ``count`` contiguous SGPRs."""
    if isinstance(count, T.DType):
        count, dtype = count.dwords, count
    return _alloc("s", count, dtype, align, name, at=at)


def agpr(count: int = 1, dtype: T.DType | None = None, *, align: int | None = None,
         name: str = "", at: int | None = None) -> Reg:
    """Allocate ``count`` contiguous AGPRs (MFMA accumulators, CDNA gfx9)."""
    return _alloc("a", count, dtype, align, name, at=at)


def lane_mask(name: str = "") -> Reg:
    """Allocate SGPR(s) able to hold an EXEC-sized lane mask."""
    n = get_ctx().target.lane_mask_sgprs
    return _alloc("s", n, T.b64 if n == 2 else T.b32, None, name, is_mask=True)


def fixed(kind: str, index: int, count: int = 1, dtype: T.DType | None = None) -> Reg:
    """A view of a specific physical register (not allocated, not freed)."""
    return Reg(kind, index, count, dtype)


# ---------------------------------------------------------------------------
# Special registers
# ---------------------------------------------------------------------------

class _Specials:
    """``gcn.exec``, ``gcn.vcc``, ``gcn.m0``, ``gcn.scc``, ``gcn.off``..."""

    @property
    def exec(self) -> Special: return Special(get_ctx().target.exec_reg)
    @property
    def exec_lo(self) -> Special: return Special("exec_lo")
    @property
    def exec_hi(self) -> Special: return Special("exec_hi")
    @property
    def vcc(self) -> Special:
        ctx = get_ctx()
        ctx.uses_vcc = True
        return Special(ctx.target.vcc_reg)
    @property
    def vcc_lo(self) -> Special: return Special("vcc_lo")
    @property
    def vcc_hi(self) -> Special: return Special("vcc_hi")
    @property
    def m0(self) -> Special: return Special("m0")
    @property
    def scc(self) -> Special: return Special("scc")
    @property
    def off(self) -> Special: return Special("off")
    @property
    def null(self) -> Special: return Special("null")


specials = _Specials()


# ---------------------------------------------------------------------------
# Operator sugar implementation
# ---------------------------------------------------------------------------

def _kind(x) -> str:
    if isinstance(x, Reg):
        return x.kind
    if isinstance(x, (int, float)):
        return "imm"
    raise TypeError(f"unsupported operand for register sugar: {x!r}")


def _dtype_of(*xs) -> T.DType:
    for x in xs:
        if isinstance(x, Reg) and x.dtype is not None:
            return x.dtype
    for x in xs:
        if isinstance(x, float):
            return T.f32
    return T.u32


def _materialize(ctx, v):
    """Literal -> SGPR (for gfx9 VOP3 encodings, which cannot hold literals)."""
    from pygcn.ops import emit
    s = sgpr()
    emit("s_mov_b32", s, v)
    return s


def _binop(op: str, a, b, dst: Reg | None = None):
    from pygcn.ops import emit
    ctx = get_ctx()
    t = ctx.target
    ka, kb = _kind(a), _kind(b)
    if ka == "imm" and kb == "imm":
        raise TypeError("both operands are Python constants; compute them in Python")
    dt = _dtype_of(a, b)
    vector = "v" in (ka, kb)
    if "a" in (ka, kb):
        raise TypeError("AGPRs can't be used with operator sugar; move to VGPRs first")

    if dt.bits == 64:
        return _binop64(op, a, b, dst, dt, vector)
    if dt.bits != 32:
        raise TypeError(f"operator sugar supports 32/64-bit dtypes, got {dt}")

    if dst is None:
        dst = vgpr(dtype=dt) if vector else sgpr(dtype=dt)
    elif vector and dst.kind != "v":
        raise TypeError(f"in-place op on SGPR {dst} with a VGPR operand; result is per-lane")

    f = dt.is_float
    sfx = "f32" if f else ("i32" if dt.is_signed else "u32")

    if not vector:
        if f:
            if not t.is_gfx12:
                raise TypeError(f"{t.name} has no scalar float ALU; use VGPRs for f32 math")
            m = {"add": "s_add_f32", "sub": "s_sub_f32", "mul": "s_mul_f32"}.get(op)
        else:
            m = {"add": "s_add_u32" if not dt.is_signed else "s_add_i32",
                 "sub": "s_sub_u32" if not dt.is_signed else "s_sub_i32",
                 "mul": "s_mul_i32", "shl": "s_lshl_b32",
                 "shr": "s_ashr_i32" if dt.is_signed else "s_lshr_b32",
                 "and": "s_and_b32", "or": "s_or_b32", "xor": "s_xor_b32"}.get(op)
        if m is None:
            raise TypeError(f"no scalar {op} for {dt}")
        emit(m, dst, a, b)
        return dst

    gfx9_no_lit = t.is_gfx9

    def vop2(mn: str, x, y, commutative: bool, rev: str | None = None):
        # VOP2: src1 must be a VGPR; src0 may be SGPR / constant / literal.
        if _kind(y) == "v":
            emit(mn, dst, x, y)
        elif commutative:
            emit(mn, dst, y, x)
        elif rev is not None and _kind(x) == "v":
            emit(rev, dst, y, x)
        else:
            emit(mn, dst, x, y)  # assembler promotes to VOP3
        return dst

    def vop3(mn: str, x, y):
        if gfx9_no_lit:
            if isinstance(x, (int, float)) and not is_inline_constant(x):
                x = _materialize(ctx, x)
            if isinstance(y, (int, float)) and not is_inline_constant(y):
                y = _materialize(ctx, y)
        emit(mn, dst, x, y)
        return dst

    if op == "add":
        return vop2(f"v_add_f32" if f else t.v_add_u32, a, b, True)
    if op == "sub":
        if f:
            return vop2("v_sub_f32", a, b, False, rev="v_subrev_f32")
        return vop2(t.v_sub_u32, a, b, False, rev=t.v_subrev_u32)
    if op == "mul":
        if f:
            return vop2("v_mul_f32", a, b, True)
        # Power-of-two constant multiplies become a single shift.
        for x, y in ((a, b), (b, a)):
            if isinstance(y, int) and y > 0 and (y & (y - 1)) == 0 and _kind(x) == "v":
                emit("v_lshlrev_b32", dst, y.bit_length() - 1, x)
                return dst
        return vop3("v_mul_lo_u32", a, b)
    if f:
        raise TypeError(f"operator {op} not defined for float registers")
    if op in ("shl", "shr"):
        if _kind(a) != "v":
            raise TypeError("vector shift needs the shifted value in a VGPR")
        mn = {"shl": "v_lshlrev_b32",
              "shr": "v_ashrrev_i32" if dt.is_signed else "v_lshrrev_b32"}[op]
        emit(mn, dst, b, a)  # "rev" forms take the shift amount first
        return dst
    mn = {"and": "v_and_b32", "or": "v_or_b32", "xor": "v_xor_b32"}[op]
    return vop2(mn, a, b, True)


def _binop64(op, a, b, dst, dt, vector):
    from pygcn.ops import emit
    ctx = get_ctx()
    t = ctx.target
    if op not in ("add", "shl"):
        raise TypeError(f"64-bit sugar supports + and << only (got {op})")
    if dst is None:
        dst = vgpr(2, dtype=dt) if vector else sgpr(2, dtype=dt)
    if op == "shl":
        if not isinstance(b, int):
            raise TypeError("64-bit shift amount must be a Python int")
        if vector:
            emit("v_lshlrev_b64", dst, b, a)
        else:
            emit("s_lshl_b64", dst, a, b)
        return dst
    if not vector:
        # No single-instruction 64-bit SALU add on gfx9: add + addc.
        if isinstance(b, int):
            emit("s_add_u32", dst[0], a[0], b & 0xFFFFFFFF)
            emit("s_addc_u32", dst[1], a[1], (b >> 32) & 0xFFFFFFFF)
        else:
            if not (isinstance(b, Reg) and b.count == 2):
                raise TypeError("64-bit add needs a 64-bit register pair or an int")
            emit("s_add_u32", dst[0], a[0], b[0])
            emit("s_addc_u32", dst[1], a[1], b[1])
        return dst
    if isinstance(b, Reg) and b.count == 1:
        raise TypeError("64-bit + 32-bit: zero-extend the 32-bit operand into a pair first")
    if t.name in ("gfx942", "gfx950", "gfx1250"):
        emit("v_lshl_add_u64", dst, a, 0, b)
        return dst
    emit("v_add_co_u32", dst[0], specials.vcc, a[0] if isinstance(a, Reg) else a,
         b[0] if isinstance(b, Reg) else b)
    emit("v_addc_co_u32", dst[1], specials.vcc, a[1], b[1], specials.vcc)
    return dst


_SWAP = {"lt": "gt", "gt": "lt", "le": "ge", "ge": "le", "eq": "eq", "ne": "ne"}


def _cmp(op: str, a, b):
    from pygcn.ops import emit
    ctx = get_ctx()
    t = ctx.target
    ka, kb = _kind(a), _kind(b)
    dt = _dtype_of(a, b)
    if dt.bits != 32:
        raise TypeError(f"comparison sugar supports 32-bit dtypes, got {dt}")
    sfx = "f32" if dt.is_float else ("i32" if dt.is_signed else "u32")
    if "v" not in (ka, kb):
        if dt.is_float and not t.is_gfx12:
            raise TypeError(f"{t.name} has no scalar float compare")
        if ka == "imm":          # s_cmp wants the register first: swap + mirror
            a, b, op = b, a, _SWAP[op]
        sop = {"ne": "neq" if dt.is_float else "lg"}.get(op, op)
        emit(f"s_cmp_{sop}_{sfx}", a, b)
        return SCC()
    vop = op
    if dt.is_float and op == "ne":
        vop = "neq"
    if ka != "v":  # keep the VGPR first so a literal can go in src1 on gfx10+
        a, b = b, a
        vop = _SWAP[op] if vop != "neq" else vop
    if t.is_gfx9 and isinstance(b, (int, float)) and not is_inline_constant(b):
        b = _materialize(ctx, b)
    m = lane_mask()
    emit(f"v_cmp_{vop}_{sfx}_e64", m, a, b)
    return m
