"""Assemble + link with the LLVM AMDGPU toolchain (llvm-mc, ld.lld).

Tool discovery, per target: ``$PYGCN_LLVM_BIN``, ``$ROCM_PATH/llvm/bin``,
``/opt/rocm/llvm/bin``, then ``$PATH``. The first ``llvm-mc`` that
recognises the requested ``-mcpu`` wins, so gfx950 can use ROCm's LLVM while
gfx1250 falls through to a newer upstream build.

Assembler diagnostics are rewritten to point at the Python line that
emitted the offending instruction.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from pygcn.ir import SrcLoc


class AssemblerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Toolchain:
    llvm_mc: str
    ld_lld: str
    objdump: str | None
    version: str


def _candidate_dirs() -> list[str]:
    dirs = []
    if os.environ.get("PYGCN_LLVM_BIN"):
        dirs.append(os.environ["PYGCN_LLVM_BIN"])
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    dirs += [os.path.join(rocm, "llvm", "bin"), "/opt/rocm/llvm/bin"]
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p:
            dirs.append(p)
    seen, out = set(), []
    for d in dirs:
        if d not in seen and os.path.isdir(d):
            seen.add(d)
            out.append(d)
    return out


def _supports(llvm_mc: str, mcpu: str) -> bool:
    try:
        r = subprocess.run([llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}"],
                           input="s_endpgm\n", capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "not a recognized processor" not in r.stderr


@functools.lru_cache(maxsize=None)
def find_toolchain(mcpu: str) -> Toolchain:
    for d in _candidate_dirs():
        mc = os.path.join(d, "llvm-mc")
        if not os.path.exists(mc) or not _supports(mc, mcpu):
            continue
        ld = os.path.join(d, "ld.lld")
        if not os.path.exists(ld):
            ld = shutil.which("ld.lld") or ""
        if not ld:
            continue
        od = os.path.join(d, "llvm-objdump")
        ver = subprocess.run([mc, "--version"], capture_output=True, text=True).stdout
        m = re.search(r"version (\S+)", ver)
        return Toolchain(mc, ld, od if os.path.exists(od) else None, m.group(1) if m else "?")
    raise AssemblerError(
        f"no llvm-mc found that supports -mcpu={mcpu}. Set PYGCN_LLVM_BIN to an LLVM bin "
        f"directory with AMDGPU support for {mcpu}.")


def _cache_dir() -> str:
    d = os.environ.get("PYGCN_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "pygcn"))
    os.makedirs(d, exist_ok=True)
    return d


_DIAG = re.compile(r"^(?P<file>[^:\n]+):(?P<line>\d+):(?P<col>\d+): (?P<kind>error|warning): (?P<msg>.*)$")


def _format_diagnostics(stderr: str, asm: str, line_map: dict[int, SrcLoc]) -> str:
    lines = asm.splitlines()
    out = []
    for l in stderr.splitlines():
        m = _DIAG.match(l)
        if not m:
            continue
        n = int(m.group("line"))
        src = lines[n - 1].strip() if 0 < n <= len(lines) else ""
        loc = line_map.get(n)
        where = f"{loc.file}:{loc.line}" if loc else f"<asm>:{n}"
        out.append(f"{where}: {m.group('kind')}: {m.group('msg')}\n    {src}")
        if loc:
            try:
                with open(loc.file) as f:
                    py = f.read().splitlines()[loc.line - 1].strip()
                out.append(f"    ^ from Python: {py}")
            except OSError:
                pass
    return "\n".join(out) or stderr


def assemble(asm: str, mcpu: str, line_map: dict[int, SrcLoc] | None = None,
             *, use_cache: bool = True) -> bytes:
    """Assemble and link ``asm`` into an HSA code object (.hsaco bytes)."""
    tc = find_toolchain(mcpu)
    key = hashlib.sha256(f"{tc.version}\0{mcpu}\0{asm}".encode()).hexdigest()[:32]
    cached = os.path.join(_cache_dir(), f"{key}.hsaco")
    if use_cache and os.path.exists(cached):
        with open(cached, "rb") as f:
            return f.read()
    with tempfile.TemporaryDirectory(prefix="pygcn_") as td:
        s_path, o_path, h_path = (os.path.join(td, n) for n in ("k.s", "k.o", "k.hsaco"))
        with open(s_path, "w") as f:
            f.write(asm)
        r = subprocess.run([tc.llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}",
                            "-filetype=obj", s_path, "-o", o_path],
                           capture_output=True, text=True)
        if r.returncode != 0 or "error:" in r.stderr:
            raise AssemblerError(
                f"assembly failed ({tc.llvm_mc}):\n" + _format_diagnostics(r.stderr, asm, line_map or {}))
        r = subprocess.run([tc.ld_lld, "-shared", o_path, "-o", h_path],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise AssemblerError(f"link failed: {r.stderr}")
        with open(h_path, "rb") as f:
            data = f.read()
    if use_cache:
        tmp = cached + f".{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, cached)
    return data


def disassemble(hsaco: bytes, mcpu: str) -> str:
    """``llvm-objdump -d`` of a code object (for inspection/tests)."""
    tc = find_toolchain(mcpu)
    if not tc.objdump:
        raise AssemblerError("llvm-objdump not found next to llvm-mc")
    with tempfile.TemporaryDirectory(prefix="pygcn_") as td:
        p = os.path.join(td, "k.hsaco")
        with open(p, "wb") as f:
            f.write(hsaco)
        r = subprocess.run([tc.objdump, "-d", f"--mcpu={mcpu}", p], capture_output=True, text=True)
        if r.returncode != 0:
            raise AssemblerError(r.stderr)
        return r.stdout


def encode_text(hsaco: bytes, mcpu: str) -> list[str]:
    """Instruction lines (mnemonic + operands) from the disassembly."""
    out = []
    for l in disassemble(hsaco, mcpu).splitlines():
        l = l.strip()
        if not l or l.endswith(":") or l.startswith(("Disassembly", "/")) or "file format" in l:
            continue
        l = l.split("//")[0].strip()
        if l:
            out.append(l)
    return out
