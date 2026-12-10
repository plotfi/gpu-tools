"""Assembly with the real LLVM toolchain: examples, error mapping, transpiler round-trip."""

import os
import re
import shutil
import subprocess

import pytest

from conftest import ROOT, needs_toolchain
from pygcn import Ptr, gcn, kernel
from pygcn.assembler import AssemblerError, disassemble, find_toolchain
from pygcn.transpile import parse, parse_instruction, transpile
from pygcn.types import u32


@needs_toolchain("gfx950")
def test_assembler_errors_point_at_python():
    @kernel(block=64, target="gfx950", lint=False)
    def k():
        v = gcn.vgpr()
        gcn.v_mad_u32_u24(v, gcn.v(0), 0x1234, v)    # literal in VOP3: invalid on gfx9
    with pytest.raises(AssemblerError) as ei:
        k.hsaco()
    msg = str(ei.value)
    assert "literal operands are not supported" in msg
    assert "test_toolchain.py:" in msg and "^ from Python: gcn.v_mad_u32_u24" in msg


@pytest.mark.parametrize("target", ["gfx90a", "gfx942", "gfx950", "gfx1250"])
def test_portable_examples_assemble(target):
    pytest.importorskip("numpy")
    from pygcn.assembler import AssemblerError as AE
    try:
        find_toolchain(target)
    except AE:
        pytest.skip(f"no llvm-mc for {target}")
    from portable.rms_norm import build_rms_norm
    from portable.vector_add import build_vector_add
    for k in (build_vector_add(target), build_rms_norm(8, 2048, target=target)):
        blob = k.hsaco(target)
        assert blob[:4] == b"\x7fELF"


@needs_toolchain("gfx950")
def test_gemm_mfma_assembles():
    from gfx950.gemm_mfma import build_gemm
    k = build_gemm(256, 256, 256, target="gfx950")
    dis = disassemble(k.hsaco(), "gfx950")
    assert dis.count("v_mfma_f32_16x16x16_f16") == 16   # 4 per mma() x (2 in loop body + 2 in tail)
    assert "s_cbranch_scc1" in dis


@needs_toolchain("gfx1250")
def test_gemm_wmma_assembles_with_high_vgprs():
    from cdna5.gemm_wmma import build_gemm
    k = build_gemm(256, 256, 256)
    asm = k.asm()
    assert k.resources()["vgprs"] > 256
    assert "s_set_vgpr_msb" in asm
    dis = disassemble(k.hsaco(), "gfx1250")
    assert "v_wmma_f32_16x16x32_f16 v[0:7] /*v[256:263]*/" in dis


def test_parse_instruction():
    assert parse_instruction("global_load_dword v1, v2, s[0:1] offset:16 glc") == \
        ("global_load_dword", ["v1", "v2", "s[0:1]"], ["offset:16", "glc"])
    assert parse_instruction("s_waitcnt vmcnt(0) lgkmcnt(0)") == \
        ("s_waitcnt", ["vmcnt(0) lgkmcnt(0)"], [])
    assert parse_instruction("v_add_f32_dpp v0, v1, v2 quad_perm:[1,0,3,2] row_mask:0xf") == \
        ("v_add_f32_dpp", ["v0", "v1", "v2"], ["quad_perm:[1,0,3,2]", "row_mask:0xf"])
    assert parse_instruction("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 4), 0") == \
        ("s_setreg_imm32_b32", ["hwreg(HW_REG_MODE, 0, 4), 0"], [])
    assert parse_instruction("v_fma_f32 v0, -v1, |v2|, -|v3|")[1] == ["v0", "-v1", "|v2|", "-|v3|"]
    assert parse_instruction("s_endpgm") == ("s_endpgm", [], [])


HIP_SRC = r'''
#include <hip/hip_runtime.h>
extern "C" __global__ void vadd(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
extern "C" __global__ void __launch_bounds__(256) reduce(const float* __restrict__ x, float* out, int n) {
  __shared__ float sm[256];
  int t = threadIdx.x; float s = 0;
  for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) s += x[i];
  sm[t] = s; __syncthreads();
  for (int k = 128; k > 0; k >>= 1) { if (t < k) sm[t] += sm[t + k]; __syncthreads(); }
  if (t == 0) atomicAdd(out, sm[0]);
}
extern "C" __global__ void __launch_bounds__(64) mfma(const _Float16* a, const _Float16* b, float* c) {
  typedef _Float16 h4 __attribute__((ext_vector_type(4)));
  typedef float f4 __attribute__((ext_vector_type(4)));
  int l = threadIdx.x;
  h4 x = ((const h4*)a)[l], y = ((const h4*)b)[l];
  f4 acc = {0, 0, 0, 0};
  acc = __builtin_amdgcn_mfma_f32_16x16x16f16(x, y, acc, 0, 0, 0);
  ((f4*)c)[l] = acc;
}
'''


def _hip_asm(tmp_path, target="gfx950"):
    clang = "/opt/rocm/llvm/bin/clang"
    if not os.path.exists(clang):
        pytest.skip("ROCm clang not available")
    src = tmp_path / "k.hip"
    src.write_text(HIP_SRC)
    out = tmp_path / "k.s"
    r = subprocess.run([clang, "-x", "hip", f"--offload-arch={target}", "--cuda-device-only",
                        "-O3", "-S", "-o", str(out), str(src), "--rocm-path=/opt/rocm"],
                       capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"hipcc failed: {r.stderr[:200]}")
    return out.read_text()


def _kernel_encodings(hsaco: bytes, mcpu: str) -> dict[str, list[str]]:
    out, cur = {}, None
    for l in disassemble(hsaco, mcpu).splitlines():
        m = re.match(r"^[0-9a-f]+ <(\w+)>:", l)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        m = re.search(r"//\s*[0-9a-fA-F]+:\s*(.*)$", l)
        if cur and m:
            out[cur].append(m.group(1).strip())
    return out


@needs_toolchain("gfx950")
def test_transpile_roundtrip_is_machine_code_identical(tmp_path):
    from pygcn.kernel import Kernel
    asm = _hip_asm(tmp_path)
    tc = find_toolchain("gfx950")
    subprocess.run([tc.llvm_mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950", "-filetype=obj",
                    str(tmp_path / "k.s"), "-o", str(tmp_path / "k.o")], check=True)
    subprocess.run([tc.ld_lld, "-shared", str(tmp_path / "k.o"), "-o", str(tmp_path / "k.hsaco")],
                   check=True)
    orig = _kernel_encodings((tmp_path / "k.hsaco").read_bytes(), "gfx950")
    py = transpile(asm, "gfx950")
    ns = {}
    exec(compile(py, "<transpiled>", "exec"), ns)
    kernels = {k.name: k for k in ns.values() if isinstance(k, Kernel)}
    assert set(kernels) == {"vadd", "reduce", "mfma"}
    for name, k in kernels.items():
        new = _kernel_encodings(k.hsaco(), "gfx950")[name]
        assert new == orig[name][:len(new)], name      # original has trailing s_code_end padding
        assert len(new) > 10
