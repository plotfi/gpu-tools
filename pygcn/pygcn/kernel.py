"""``@kernel``: trace a Python function into an AMDHSA kernel and launch it.

::

    from pygcn import kernel, gcn, Ptr
    from pygcn.types import f32, u32

    @kernel(block=256, target="gfx950")
    def vadd(a: Ptr, b: Ptr, c: Ptr, n: u32):
        ...

    print(vadd.asm())            # exactly what you wrote, plus ABI boilerplate
    vadd(a_dev, b_dev, c_dev, n, grid=n // 256)

ABI handled for you (and visible in ``.asm()``):

* kernarg segment pointer in ``s[0:1]``; workgroup IDs in ``s2..s4`` on
  gfx9, or TTMP9/TTMP7 on gfx1250 (architected SGPRs);
* work-item IDs in ``v0`` (packed 10:10:10 on gfx90a+/gfx1250);
* by default every kernel argument is loaded into SGPRs in the prologue
  (coalesced ``s_load_dwordx{8,4,2}`` + one wait), and the Python function
  receives SGPR handles. ``load_args=False`` gives you :class:`ArgRef`
  objects to load yourself;
* the kernel descriptor (``next_free_{s,v}gpr``, ``accum_offset``, LDS size,
  wave size...) and the code-object metadata are derived from the trace.
"""

from __future__ import annotations

import inspect
import typing
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

from pygcn import types as T
from pygcn._trace import trace_scope
from pygcn.ir import GPR, Instr, KernelIR, Raw, base_gpr
from pygcn.target import Target, get_target


# ---------------------------------------------------------------------------
# Argument specs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Ptr:
    """A global-memory pointer argument (8 bytes). ``dtype`` is informational."""

    dtype: T.DType | None = None
    name: str = ""

    def __class_getitem__(cls, dtype):
        return cls(dtype)


@dataclass(frozen=True)
class Scalar:
    """A by-value scalar argument."""

    dtype: T.DType = T.u32
    name: str = ""


@dataclass
class ArgSlot:
    name: str
    spec: Ptr | Scalar
    offset: int
    size: int


class ArgRef:
    """Unloaded kernel argument (``load_args=False``)."""

    def __init__(self, slot: ArgSlot, abi: "KernelABI") -> None:
        self.slot = slot
        self.abi = abi

    @property
    def offset(self) -> int:
        return self.slot.offset

    def load(self, dst=None, *, wait: bool = True):
        from pygcn import gcn
        from pygcn.regs import sgpr
        n = max(1, self.slot.size // 4)
        dtype = self.slot.spec.dtype if isinstance(self.slot.spec, Scalar) else T.u64
        dst = dst if dst is not None else sgpr(n, dtype=dtype, name=self.slot.name)
        gcn.scalar_load(dst, self.abi.kernarg_ptr, self.slot.offset)
        if wait:
            gcn.wait_smem()
        return dst


_HIDDEN = {
    "hidden_block_count_x": (0, 4), "hidden_block_count_y": (4, 4),
    "hidden_block_count_z": (8, 4), "hidden_group_size_x": (12, 2),
    "hidden_group_size_y": (14, 2), "hidden_group_size_z": (16, 2),
    "hidden_remainder_x": (18, 2), "hidden_remainder_y": (20, 2),
    "hidden_remainder_z": (22, 2),
}


class KernelABI:
    def __init__(self, target: Target, block, slots: list[ArgSlot], explicit_size: int) -> None:
        self.target = target
        self.block = block
        self.slots = slots
        self.explicit_size = explicit_size
        self.hidden_base = (explicit_size + 7) // 8 * 8
        self.kernarg_ptr = None
        self.wg_id_regs = None
        self.hidden_used: set[str] = set()

    def load_hidden(self, kind: str):
        from pygcn import gcn
        from pygcn.regs import sgpr
        off, size = _HIDDEN[kind]
        if size != 4:
            raise NotImplementedError(f"{kind} is a 16-bit field")
        self.hidden_used.add(kind)
        r = sgpr(dtype=T.u32, name=kind)
        gcn.scalar_load(r, self.kernarg_ptr, self.hidden_base + off)
        gcn.wait_smem()
        return r


def _resolve_specs(fn: Callable, args) -> list[tuple[str, Ptr | Scalar]]:
    params = list(inspect.signature(fn).parameters.values())
    if args is not None:
        if len(args) != len(params):
            raise TypeError(f"{fn.__name__}: {len(args)} arg specs for {len(params)} parameters")
        specs = list(args)
    else:
        try:
            hints = typing.get_type_hints(fn)
        except Exception:
            hints = {}
            for p in params:
                a = p.annotation
                if isinstance(a, str):
                    try:
                        a = eval(a, fn.__globals__)
                    except Exception:
                        a = inspect.Parameter.empty
                hints[p.name] = a
        specs = [hints.get(p.name, inspect.Parameter.empty) for p in params]
    out = []
    for p, s in zip(params, specs):
        if s is inspect.Parameter.empty or s is None or s is Ptr:
            s = Ptr()
        elif isinstance(s, T.DType):
            s = Scalar(s)
        elif isinstance(s, str):
            s = Scalar(T.ALL[s])
        if not isinstance(s, (Ptr, Scalar)):
            raise TypeError(f"{fn.__name__}: bad spec for {p.name}: {s!r}")
        out.append((p.name, s))
    return out


def _layout(specs) -> tuple[list[ArgSlot], int]:
    off = 0
    slots = []
    for name, s in specs:
        size = 8 if isinstance(s, Ptr) else max(s.dtype.bytes, 4) if s.dtype.bits >= 32 else s.dtype.bytes
        align = min(size, 8)
        off = (off + align - 1) // align * align
        slots.append(ArgSlot(name, s, off, size))
        off += size
    return slots, off


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

@dataclass
class Built:
    ir: KernelIR
    asm: str
    line_map: dict
    warnings: list
    hazards: list = field(default_factory=list)
    _hsaco: bytes | None = None
    _func: Any = None
    _module: Any = None


class Kernel:
    def __init__(self, fn: Callable, *, args=None, block=64, target: str | Target = "auto",
                 name: str | None = None, load_args: bool = True, lint: bool | str = True,
                 vgpr_msb: str = "auto", hazards: str = "fix", loc_comments: bool = False,
                 descriptor: dict | None = None, metadata_args: list | None = None,
                 kernarg_size: int | None = None, reserve_abi: bool = True) -> None:
        self.fn = fn
        self.name = name or fn.__name__
        self.block = (block, 1, 1) if isinstance(block, int) else tuple(block) + (1,) * (3 - len(block))
        self.default_target = target
        self.load_args = load_args
        self.lint = lint
        self.vgpr_msb = vgpr_msb
        if hazards not in ("fix", "warn", "off"):
            raise ValueError("hazards must be 'fix', 'warn' or 'off'")
        self.hazards = hazards
        self.loc_comments = loc_comments
        self.descriptor = descriptor or {}
        self.metadata_args = metadata_args
        self.kernarg_size_override = kernarg_size
        self.reserve_abi = reserve_abi
        self.specs = _resolve_specs(fn, args)
        self.slots, self.explicit_size = _layout(self.specs)
        self._builds: dict[str, Built] = {}
        self.__doc__ = fn.__doc__
        self.__name__ = self.name

    # -- build pipeline -------------------------------------------------------
    def _target(self, target) -> Target:
        return get_target(target or self.default_target)

    def build(self, target=None) -> Built:
        t = self._target(target)
        if t.name in self._builds:
            return self._builds[t.name]
        b = self._trace(t)
        self._builds[t.name] = b
        return b

    def _trace(self, t: Target) -> Built:
        from pygcn import gcn
        from pygcn.emitter import emit_kernel
        from pygcn.passes.lint import lint_waits
        from pygcn.passes.hazards import fix_hazards
        from pygcn.passes.vgpr_msb import lower_vgpr_msb
        from pygcn.regs import Reg

        if self.block[0] * self.block[1] * self.block[2] > 1024:
            raise ValueError("workgroup size > 1024")
        with trace_scope(t) as ctx:
            ctx.loc_comments = self.loc_comments
            abi = KernelABI(t, self.block, self.slots, self.explicit_size)
            ctx.abi = abi
            if self.reserve_abi:
                ctx.sgprs.reserve(0, 2, "kernarg_ptr")
            abi.kernarg_ptr = Reg("s", 0, 2, T.u64, "kernarg_ptr")
            if t.architected_sgprs:
                abi.wg_id_regs = None
            else:
                if self.reserve_abi:
                    ctx.sgprs.reserve(2, 3, "workgroup_id")
                abi.wg_id_regs = tuple(Reg("s", 2 + i, 1, T.u32, f"wg.{'xyz'[i]}") for i in range(3))
            dims = 2 if self.block[2] > 1 else (1 if self.block[1] > 1 else 0)
            if self.reserve_abi:
                ctx.vgprs.reserve(0, 1 if t.packed_tid else dims + 1, "workitem_id")

            # -- prologue: kernel arguments
            if self.load_args and self.slots:
                values = self._load_args(abi)
            else:
                values = [ArgRef(s, abi) for s in self.slots]
            self.fn(*values)
            body = list(ctx.statements)
            last = next((s for s in reversed(body) if isinstance(s, Instr)), None)
            if last is None or not (last.mnemonic.startswith("s_endpgm") or last.mnemonic == "s_branch"):
                body.append(Instr("s_endpgm"))

        warns = []
        if self.lint:
            warns = lint_waits(body, t)
            if warns:
                msg = f"{self.name} ({t.name}): possible missing waits:\n" + "\n".join(
                    "  " + str(w) for w in warns)
                if self.lint == "error":
                    raise RuntimeError(msg)
                warnings.warn(msg, stacklevel=3)

        hazard_notes = []
        if self.hazards != "off":
            body, hazard_notes = fix_hazards(body, t, mode=self.hazards)
            if hazard_notes and self.hazards == "warn":
                warnings.warn(f"{self.name} ({t.name}): unresolved hazards:\n" + "\n".join(
                    "  " + n for n in hazard_notes), stacklevel=3)

        counts = _count_registers(body)
        nv = max(counts.get("v", 0), ctx.vgprs.high_water)
        ns = max(counts.get("s", 0), ctx.sgprs.high_water)
        na = max(counts.get("a", 0), ctx.agprs.high_water if t.max_agprs else 0)
        if t.vgpr_msb and self.vgpr_msb == "auto":
            body = lower_vgpr_msb(body)
        elif nv > 256 and not t.vgpr_msb:
            raise ValueError(f"{t.name} has 256 architectural VGPRs; kernel uses {nv}")

        hidden_meta = []
        for kind in sorted(abi.hidden_used, key=lambda k: _HIDDEN[k][0]):
            off, size = _HIDDEN[kind]
            hidden_meta.append({".offset": abi.hidden_base + off, ".size": size,
                                ".value_kind": kind})
        kernarg_size = abi.hidden_base + 24 if hidden_meta else (self.explicit_size + 7) // 8 * 8
        args_meta = []
        for s in self.slots:
            if isinstance(s.spec, Ptr):
                args_meta.append({**_meta_name(s.name), ".offset": s.offset, ".size": 8,
                                  ".value_kind": "global_buffer", ".address_space": "global"})
            else:
                args_meta.append({**_meta_name(s.name), ".offset": s.offset, ".size": s.size,
                                  ".value_kind": "by_value"})
        args_meta += hidden_meta
        if self.metadata_args is not None:
            args_meta = list(self.metadata_args)
        if self.kernarg_size_override is not None:
            kernarg_size = self.kernarg_size_override

        wg_en = (True, True, True) if not t.architected_sgprs else \
            (True, ctx.wg_id_used[1] or ctx.wg_id_used[2], ctx.wg_id_used[1] or ctx.wg_id_used[2])
        k = KernelIR(
            name=self.name, target=t, body=body, kernarg_size=kernarg_size,
            args_meta=args_meta,
            lds_bytes=int(self.descriptor.get("group_segment_fixed_size", ctx.lds_offset)),
            block=self.block,
            next_free_sgpr=ns, next_free_vgpr=nv, num_agpr=na, wg_id_enable=wg_en,
            workitem_id_dims=dims, user_sgpr_count=2, reserve_vcc=True,
            reg_names=list(ctx.reg_names), descriptor_overrides=dict(self.descriptor))
        asm, line_map = emit_kernel(k, loc_comments=self.loc_comments)
        return Built(k, asm, line_map, warns, hazard_notes)

    def _load_args(self, abi: KernelABI):
        from pygcn import gcn
        from pygcn.regs import Reg, sgpr
        t = abi.target
        ndw = (self.explicit_size + 3) // 4
        block = sgpr(ndw, align=4 if ndw >= 4 else (2 if ndw >= 2 else 1), name="kernargs")
        block._owned = False  # lives for the whole kernel
        dw = 0
        widths = t.smem_widths()
        while dw < ndw:
            w = next(w for w in widths if w <= ndw - dw and dw % min(w, 4) == 0)
            gcn.scalar_load(block[dw:dw + w], abi.kernarg_ptr, dw * 4)
            dw += w
        gcn.wait_smem()
        values = []
        for s in self.slots:
            i = s.offset // 4
            n = max(1, s.size // 4)
            dtype = T.u64 if isinstance(s.spec, Ptr) else s.spec.dtype
            values.append(Reg("s", block.index + i, n, dtype, s.name))
        return values

    # -- public API -------------------------------------------------------------
    def asm(self, target=None) -> str:
        """Assembly text for ``target``."""
        return self.build(target).asm

    def hsaco(self, target=None) -> bytes:
        """Assembled + linked HSA code object."""
        from pygcn.assembler import assemble
        b = self.build(target)
        if b._hsaco is None:
            b._hsaco = assemble(b.asm, b.ir.target.name, b.line_map)
        return b._hsaco

    def disasm(self, target=None) -> str:
        from pygcn.assembler import disassemble
        return disassemble(self.hsaco(target), self._target(target).name)

    def resources(self, target=None) -> dict:
        """Register/LDS usage and a waves-per-SIMD occupancy estimate."""
        from pygcn.emitter import total_vgprs
        b = self.build(target)
        k = b.ir
        t = k.target
        vg = total_vgprs(k)
        if t.is_gfx12:
            vg_waves = min(16, 1024 // max(16, -(-vg // 16) * 16))
        else:
            vg_waves = min(8, 512 // max(8, -(-vg // 8) * 8))
        return {"target": t.name, "sgprs": k.next_free_sgpr, "vgprs": k.next_free_vgpr,
                "agprs": k.num_agpr, "total_vgprs": vg, "lds_bytes": k.lds_bytes,
                "wave_size": t.wave_size, "waves_per_simd_vgpr_limit": vg_waves,
                "kernarg_bytes": k.kernarg_size}

    def _function(self, t: Target):
        from pygcn.runtime import Module
        b = self.build(t)
        if b._func is None:
            b._module = Module(self.hsaco(t))
            b._func = b._module.function(self.name)
        return b, b._func

    def pack_args(self, args, t: Target) -> bytes:
        from pygcn.runtime import device_pointer, pack_scalar
        b = self.build(t)
        buf = bytearray(b.ir.kernarg_size)
        for s, v in zip(self.slots, args):
            if isinstance(s.spec, Ptr):
                data = device_pointer(v).to_bytes(8, "little")
            else:
                data = pack_scalar(v, s.spec.dtype)
            buf[s.offset:s.offset + len(data)] = data
        return bytes(buf)

    def __call__(self, *args, grid, target=None, stream=None):
        """Launch. ``grid`` is in workgroups (int, tuple, or callable(*args))."""
        import numpy as np
        from pygcn.runtime import DeviceArray, synchronize
        if len(args) != len(self.slots):
            raise TypeError(f"{self.name} takes {len(self.slots)} arguments, got {len(args)}")
        t = self._target(target)
        if callable(grid):
            grid = grid(*args)
        grid = (grid,) if isinstance(grid, int) else tuple(grid)
        staged = []
        real = []
        for s, a in zip(self.slots, args):
            if isinstance(s.spec, Ptr) and isinstance(a, np.ndarray):
                d = DeviceArray.from_numpy(a)
                staged.append((a, d))
                real.append(d)
            else:
                real.append(a)
        b, f = self._function(t)
        f.launch(grid, self.block, self.pack_args(real, t), stream=stream)
        if staged:
            synchronize()
            for host, dev in staged:
                host[...] = dev.numpy()


def kernel(fn: Callable | None = None, **kwargs) -> Kernel | Callable[[Callable], Kernel]:
    """Decorator: ``@kernel(block=256, target="gfx950")``.

    Options: ``args`` (explicit specs instead of annotations), ``block``,
    ``target`` ("auto", "gfx950", "gfx1250"/"cdna5", ...), ``name``,
    ``load_args`` (default True), ``lint`` (True / False / "error"),
    ``hazards`` ("fix": insert s_nop, "warn", "off"; gfx9 data hazards),
    ``vgpr_msb`` ("auto" / "manual", gfx1250), ``loc_comments`` (annotate the
    asm with Python file:line), ``descriptor`` (override .amdhsa_* fields).
    """
    if fn is not None:
        return Kernel(fn, **kwargs)
    return lambda f: Kernel(f, **kwargs)


_YAML_AMBIGUOUS = {"y", "n", "yes", "no", "true", "false", "on", "off", "null", "~"}


def _meta_name(name: str) -> dict:
    """``.name`` metadata entry, omitted for words LLVM's YAML reader would
    turn into booleans/null (``n``, ``y``, ``on``, ...) even when quoted."""
    if name.lower() in _YAML_AMBIGUOUS or not name.replace("_", "a").isalnum():
        return {}
    return {".name": name}


def _count_registers(body) -> dict[str, int]:
    import re
    hi: dict[str, int] = {}
    for st in body:
        if isinstance(st, Instr):
            for o in st.operands:
                g = base_gpr(o)
                if g is not None:
                    hi[g.kind] = max(hi.get(g.kind, 0), g.index + g.count)
                elif hasattr(o, "text") and isinstance(getattr(o, "text"), str):
                    _scan_text(o.text, hi)
        elif isinstance(st, Raw):
            _scan_text(st.text, hi)
    return hi


def _scan_text(text: str, hi: dict) -> None:
    import re
    for k, a, b, c in re.findall(r"\b([sva])(?:(\d+)|\[(\d+):(\d+)\])", text):
        top = int(a) + 1 if a else int(c) + 1
        hi[k] = max(hi.get(k, 0), top)
