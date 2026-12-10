"""AMDGPU assembly -> pygcn Python (the inverse direction).

Feed it the ``.s`` produced by hipcc / clang (``-S``), Triton (``.amdgcn``),
or anything else in LLVM AMDGPU syntax::

    python -m pygcn.transpile kernel.s > kernel.py

Each kernel becomes an ``@kernel`` function whose body is one ``gcn.*``
call per instruction, with physical registers (``v(5)``, ``s(0, 1)``). The
original ABI is preserved: ``load_args=False``/``reserve_abi=False``,
numeric ``.amdhsa_*`` descriptor fields are passed through
``descriptor=``, and the code-object argument metadata (including hidden
arguments) is reproduced via ``metadata_args=``. Re-emitting the
transpiled kernel therefore yields the *same machine code* - this is what
the round-trip tests check, byte for byte, on hipcc output.

From there you edit it like any other pygcn kernel: replace physical
registers with allocated ones, swap hand-written sequences for macros, etc.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

_REG = re.compile(r"^(v|s|a|ttmp)(\d+)$")
_REG_RANGE = re.compile(r"^(v|s|a|ttmp)\[(\d+):(\d+)\]$")
_INT = re.compile(r"^-?(0x[0-9a-fA-F]+|\d+)$")
_FLOAT = re.compile(r"^-?\d+\.\d*(e[-+]?\d+)?$")
_LABEL_DEF = re.compile(r"^([.$\w]+):\s*(?:;.*)?$")
_IDENT_MOD = re.compile(r"^[a-z_][a-z0-9_]*$")


@dataclass
class ParsedKernel:
    name: str
    body: list[tuple] = field(default_factory=list)   # ("ins", mnem, ops, mods) | ("label", n) | ("raw", text)
    descriptor: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    args: list[dict] = field(default_factory=list)


def _split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


_NO_SPLIT = ("s_waitcnt", "s_delay_alu", "s_sendmsg", "s_setreg", "s_getreg", "s_wait_alu",
             "s_clause")


def parse_instruction(line: str) -> tuple[str, list[str], list[str]]:
    """``'global_load_dword v1, v2, s[0:1] offset:16 glc'`` ->
    ``('global_load_dword', ['v1', 'v2', 's[0:1]'], ['offset:16', 'glc'])``."""
    line = line.strip()
    parts = line.split(None, 1)
    mnem = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    if not rest:
        return mnem, [], []
    if mnem.startswith(_NO_SPLIT):
        return mnem, [rest], []
    ops = _split_top(rest)
    mods: list[str] = []
    if ops:
        # trailing whitespace-separated tokens after the last operand are modifiers
        last = ops[-1]
        toks = _split_ws_top(last)
        ops[-1] = toks[0]
        mods = toks[1:]
        # an instruction whose only "operand" is a modifier (e.g. buffer_wbl2 sc1)
        if len(ops) == 1 and (":" in ops[0] and not ops[0].startswith(("hwreg", "sendmsg"))
                              and _IDENT_MOD.match(ops[0].split(":")[0])):
            mods = [ops[0]] + mods
            ops = []
    return mnem, ops, mods


def _split_ws_top(s: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([|":
            depth += 1 if ch != "|" else 0
        if ch in ")]":
            depth -= 1
        if ch.isspace() and depth == 0:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out or [""]


def _strip_comment(line: str) -> str:
    for c in (";", "//"):
        i = line.find(c)
        if i >= 0:
            line = line[:i]
    return line.rstrip()


def parse(text: str) -> list[ParsedKernel]:
    lines = text.splitlines()
    kernels: dict[str, ParsedKernel] = {}
    order: list[str] = []
    # 1. kernel descriptors
    i = 0
    while i < len(lines):
        l = lines[i].strip()
        m = re.match(r"^\.amdhsa_kernel\s+(\S+)", l)
        if m:
            k = kernels.setdefault(m.group(1), ParsedKernel(m.group(1)))
            if m.group(1) not in order:
                order.append(m.group(1))
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(".end_amdhsa_kernel"):
                f = lines[i].strip().split(None, 1)
                if len(f) == 2 and f[0].startswith(".amdhsa_"):
                    k.descriptor[f[0][len(".amdhsa_"):]] = f[1].strip()
                i += 1
        i += 1
    # 2. metadata (args, workgroup size)
    meta_txt = re.search(r"\.amdgpu_metadata\n(.*?)\.end_amdgpu_metadata", text, re.S)
    if meta_txt:
        _parse_metadata(meta_txt.group(1), kernels)
    # 3. bodies
    for name, k in kernels.items():
        start = None
        for j, l in enumerate(lines):
            if re.match(rf"^{re.escape(name)}:", l.strip()):
                start = j + 1
                break
        if start is None:
            continue
        for l in lines[start:]:
            s = l.strip()
            if s.startswith((".Lfunc_end", ".section", ".amdhsa_kernel", ".rodata")) \
                    or re.match(rf"^\.size\s+{re.escape(name)}\b", s) \
                    or s.startswith(f".L{name}_end"):
                break
            code = _strip_comment(s)
            if not code:
                continue
            m = _LABEL_DEF.match(code)
            if m:
                k.body.append(("label", m.group(1)))
                continue
            if code.startswith("."):
                k.body.append(("raw", code))
                continue
            mn, ops, mods = parse_instruction(code)
            k.body.append(("ins", mn, ops, mods))
    return [kernels[n] for n in order if kernels[n].body]


def _parse_metadata(yaml_text: str, kernels: dict[str, ParsedKernel]) -> None:
    """Small indentation-based reader for the AMDHSA metadata YAML layout.

    Handles both the block style LLVM emits (kernel ``.name`` after ``.args``)
    and the inline ``- {.offset: 0, ...}`` style pygcn emits.
    """
    lines = [l.rstrip() for l in yaml_text.splitlines()]
    items: list[list[str]] = []
    in_kernels = False
    for l in lines:
        if l.startswith("amdhsa.kernels:"):
            in_kernels = True
            continue
        if in_kernels and l and not l.startswith(" "):
            in_kernels = False
        if not in_kernels:
            continue
        if re.match(r"^  - ", l):
            items.append([l])
        elif items:
            items[-1].append(l)
    for item in items:
        top: dict[str, str] = {}
        args: list[dict] = []
        in_args = False
        cur: dict | None = None
        for l in item:
            body = l[4:] if l.startswith("  - ") else l[4:] if l.startswith("    ") else l.strip()
            if l.startswith("  - ") or (l.startswith("    ") and not l.startswith("     ")):
                in_args = False
                key, _, val = body.partition(":")
                key, val = key.strip(), val.strip()
                if key == ".args":
                    in_args = True
                    continue
                top[key] = val
                continue
            if in_args:
                st = l.strip()
                if st.startswith("- {"):
                    d = {}
                    for kv in _split_top(st[3:st.rindex("}")]):
                        kk, _, vv = kv.partition(":")
                        d[kk.strip()] = vv.strip()
                    args.append(d)
                    cur = None
                elif st.startswith("- "):
                    cur = {}
                    args.append(cur)
                    kk, _, vv = st[2:].partition(":")
                    cur[kk.strip()] = vv.strip()
                elif cur is not None and st.startswith("."):
                    kk, _, vv = st.partition(":")
                    cur[kk.strip()] = vv.strip()
        name = top.get(".name", "").strip("'\"")
        if name in kernels:
            kernels[name].meta = top
            kernels[name].args = args


# ---------------------------------------------------------------------------
# Python generation
# ---------------------------------------------------------------------------

def _py_operand(op: str) -> str:
    m = _REG.match(op)
    if m:
        return f"{m.group(1)}({m.group(2)})"
    m = _REG_RANGE.match(op)
    if m:
        return f"{m.group(1)}({m.group(2)}, {m.group(3)})"
    if _INT.match(op):
        neg = op.startswith("-")
        body = op[1:] if neg else op
        return op if not body.startswith("0x") else ("-" if neg else "") + body
    for pre, fn in (("-|", "neg_abs"), ("-", "neg"), ("|", "abs_")):
        if op.startswith(pre) and (fn != "neg" or _REG.match(op[1:]) or _REG_RANGE.match(op[1:])):
            inner = op[len(pre):].rstrip("|") if fn != "neg" else op[1:]
            if _REG.match(inner) or _REG_RANGE.match(inner):
                if fn == "neg_abs":
                    return f"gcn.neg(gcn.abs_({_py_operand(inner)}))"
                return f"gcn.{fn}({_py_operand(inner)})"
    return repr(op)


def _py_mods(mods: list[str]) -> str:
    kw, raw = [], []
    for m in mods:
        if _IDENT_MOD.match(m) and m not in ("lambda", "pass", "class", "def", "if", "or", "and",
                                              "not", "in", "is", "for", "while", "lds"):
            kw.append(f"{m}=True")
            continue
        if ":" in m:
            k, v = m.split(":", 1)
            if _IDENT_MOD.match(k) and _INT.match(v) and not v.startswith("-0") \
                    and not (v.startswith("0x") or v.startswith("-")) and k not in ("lds",):
                kw.append(f"{k}={int(v)}")
                continue
        raw.append(m)
    parts = []
    if raw:
        parts.append(f"mods={raw!r}")
    parts.extend(kw)
    return ", ".join(parts)


_PY_IDENT = re.compile(r"^[A-Za-z_]\w*$")


def to_python(kernels: list[ParsedKernel], target: str, *, header: bool = True) -> str:
    out = []
    if header:
        out += ['"""Transpiled by pygcn.transpile - one gcn.* call per instruction."""',
                "from pygcn import Ptr, Scalar, gcn, kernel",
                "from pygcn.gcn import a, s, ttmp, v",
                "from pygcn.types import u32, u64, i32, f32, b32",
                ""]
    for k in kernels:
        explicit = [a for a in k.args if not a.get(".value_kind", "").startswith("hidden")]
        params = []
        specs = []
        for idx, a in enumerate(explicit):
            pname = a.get(".name", f"arg{idx}").strip("'\"")
            if not _PY_IDENT.match(pname) or pname in params:
                pname = f"arg{idx}"
            params.append(pname)
            if a.get(".value_kind") == "global_buffer":
                specs.append("Ptr()")
            else:
                size = int(a.get(".size", 4))
                specs.append({1: "Scalar(u32)", 2: "Scalar(u32)", 4: "Scalar(u32)",
                              8: "Scalar(u64)"}.get(size, "Scalar(u32)"))
        block = k.meta.get(".reqd_workgroup_size")
        if block:
            bl = tuple(int(x) for x in block.strip("[]").split(","))
        else:
            bl = (int(k.meta.get(".max_flat_workgroup_size", 64)), 1, 1)
        desc = {}
        for f, val in k.descriptor.items():
            if _INT.match(val):
                desc[f] = int(val, 0)
        meta_args = []
        for a in k.args:
            d = {}
            for kk, vv in a.items():
                d[kk] = vv
            meta_args.append(d)
        pyname = re.sub(r"\W", "_", k.name)
        out.append(f"@kernel(")
        out.append(f"    name={k.name!r},")
        out.append(f"    target={target!r},")
        out.append(f"    block={bl!r},")
        out.append(f"    args=[{', '.join(specs)}],")
        out.append("    load_args=False, reserve_abi=False, lint=False, hazards='off',")
        out.append(f"    kernarg_size={int(k.meta.get('.kernarg_segment_size', 0))},")
        out.append(f"    metadata_args={meta_args!r},")
        out.append(f"    descriptor={desc!r},")
        out.append(")")
        out.append(f"def {pyname}({', '.join(params)}):")
        if not k.body:
            out.append("    pass")
        for item in k.body:
            if item[0] == "label":
                out.append(f"    gcn.label({item[1]!r})")
            elif item[0] == "raw":
                out.append(f"    gcn.raw({item[1]!r})")
            else:
                _, mn, ops, mods = item
                args = [_py_operand(o) for o in ops]
                m = _py_mods(mods)
                if m:
                    args.append(m)
                out.append(f"    gcn.inst.{mn}({', '.join(args)})")
        out.append("")
    return "\n".join(out)


def transpile(text: str, target: str) -> str:
    return to_python(parse(text), target)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="AMDGPU assembly -> pygcn Python")
    ap.add_argument("file")
    ap.add_argument("--target", default=None, help="gfx target (default: from .amdgcn_target)")
    ns = ap.parse_args(argv)
    text = open(ns.file).read()
    tgt = ns.target
    if tgt is None:
        m = re.search(r'\.amdgcn_target\s+"[^"]*--(gfx\w+)', text)
        tgt = m.group(1) if m else "gfx950"
    sys.stdout.write(transpile(text, tgt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
