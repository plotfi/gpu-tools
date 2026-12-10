# pygcn

> Write AMD GPU assembly kernels in Python. One call = one instruction.

`pygcn` is a Python DSL for hand-written AMDGPU (GCN/CDNA) assembly, in the
spirit of pyptx: no optimizer, no autotuner, no IR between your
Python function and the instructions it emits. Unlike PTX, GCN assembly is
the real machine ISA - physical registers, software-managed wait counters,
un-interlocked hazards, an EXEC mask instead of predication - so pygcn adds the
plumbing that `ptxas` would otherwise do for you, and keeps all of it visible
in `kernel.asm()`.

| Target | Arch | Wave | Status |
| --- | --- | --- | --- |
| `gfx950` | CDNA4 (MI350/MI355X) | 64 | runs; all tests on hardware |
| `gfx942` | CDNA3 (MI300) | 64 | assembles; same code paths as gfx950 |
| `gfx90a` | CDNA2 (MI200) | 64 | assembles |
| `gfx1250` | CDNA5 | 32 | assembles + links with LLVM's gfx1250 backend; **not run on silicon** |

```python
from pygcn import kernel, gcn, Ptr
from pygcn.types import f32, u32

@kernel(block=256, target="gfx950")          # or "gfx1250", or "auto"
def vector_add(a: Ptr, b: Ptr, c: Ptr, n: u32):
    gid = gcn.thread_id() + gcn.workgroup_id() * 256    # s_mul_i32 + v_add_u32
    with gcn.if_(gid < n):                              # v_cmp + EXEC masking
        off = gid * 4                                   # v_lshlrev_b32
        x, y = gcn.vgpr(dtype=f32), gcn.vgpr(dtype=f32)
        gcn.global_load(x, a, off)                      # global_load_dword / _b32
        gcn.global_load(y, b, off)
        gcn.wait_vmem()                                 # s_waitcnt vmcnt(0) / s_wait_loadcnt 0
        gcn.global_store(c, off, x + y)                 # v_add_f32 + global_store

print(vector_add.asm())          # the exact assembly, incl. descriptor + metadata
vector_add(a, b, c, n, grid=(n + 255) // 256)   # numpy arrays or DeviceArrays
```

## Prior art

As far as I know, nothing does exactly this for AMD. The closest projects are:

* **Tensile / rocisa** (hipBLASLt): Python code that emits GCN assembly, but
  it's an internal GEMM-kernel generator, not a general kernel DSL.
* **CLRX**: a GCN assembler with a macro language. It's C++, not Python, and
  doesn't launch kernels.
* Triton's AMD backend, Wave / TKW, TileLang, HipKittens: higher-level
  languages that hide the ISA.

## What the DSL does for you

**Instructions.** Any attribute that looks like a mnemonic emits exactly that
instruction: `gcn.v_mfma_f32_16x16x16_f16(acc, a, b, acc)`,
`gcn.ds_bpermute_b32(d, addr, v)`, `gcn.s_waitcnt("vmcnt(0)")`. Python
values become operands (`-v` / `abs(v)` are source modifiers) and keyword
arguments become modifiers (`offset=16`, `glc=True`,
`quad_perm=[1,0,3,2]`). Typos fail at trace time against a per-target
mnemonic database generated from the LLVM AMDGPU backend:
``v_ad_f32 is not a gfx950 instruction; did you mean: v_add_f32?``.

**Registers.** These are physical registers, allocated deterministically
(first-fit, with gfx90a+ tuple alignment). Pin them with `at=`, and free them
with scopes:

```python
acc = gcn.agpr(16)                 # MFMA accumulators (CDNA gfx9)
frag = gcn.vgpr(4)                 # v[8:11]
big = gcn.vgpr(128, at=256)        # pin (gfx1250 high VGPRs)
with gcn.scope():                  # freed on exit
    t = gcn.sgpr()
```

The high-water marks fill in `.amdhsa_next_free_{s,v}gpr` and
`accum_offset`. `kernel.resources()` reports the counts and an occupancy
estimate.

**ABI.** The kernarg pointer, workgroup IDs (SGPRs on gfx9, `ttmp9`/`ttmp7`
on gfx1250), and packed work-item IDs are handled for you. By default the
arguments are loaded into SGPRs with coalesced `s_load_dwordx8/x4/x2` and a
single wait. The `.amdhsa_kernel` descriptor and code-object v5 metadata are
generated from the trace.

**Operator sugar.** Each operator emits one instruction and picks the
`s_`/`v_` form and `_u32`/`_i32`/`_f32` suffix from the operands. `t * 8`
becomes a shift. `t < n` becomes `v_cmp_lt_u32_e64` into a lane mask, while
scalar compares go to SCC. gfx9's VOP3 literal restriction is handled by
operand placement or by materializing the constant.

**Control flow.** `with gcn.if_(mask):` / `gcn.else_()` lower to EXEC
masking (`s_and_saveexec`, `s_xor`, `s_cbranch_execz`, restore).
`gcn.if_(scc_cond)` lowers to a uniform branch. `gcn.for_range(0, n)` and
`gcn.loop()` are SGPR-uniform loops. Python `for` unrolls at trace time.

**Portable macros.** One source can target both ISAs: `global_load/store`,
`scalar_load`, `lds_load/store`, `wait(load=, ds=, km=)` (which becomes
`s_waitcnt` or the split `s_wait_*cnt`), `barrier` (`s_barrier` or
`s_barrier_signal`/`wait`), `wave_reduce`, `lane_id`, `wave_id`,
`buffer_rsrc`, `ptr_add`, and `num_workgroups`. Compare
`examples/portable/*.py` built for gfx950 and gfx1250.

**Safety passes** run after tracing, and their results show up in the asm:

* **Hazards** (gfx9). GCN doesn't interlock several data dependencies. For
  example, `v_readfirstlane_b32 s5, v2; v_mov_b32 v3, s5` reads a stale `s5`
  on gfx950; pygcn's test suite reproduces this on hardware. The pass ports
  LLVM's `GCNHazardRecognizer` rules (VALU→SGPR→VALU/VMEM, readlane, EXEC,
  DPP, M0, trans, MFMA RAW/WAW/WAR) and inserts `s_nop`, covering loop
  back-edges. MFMA rules use LLVM's worst-case pass counts. On **gfx1250**
  it inserts `v_nop` for the WMMA software hazards.
  Options: `hazards="fix" | "warn" | "off"`.
* **Missing-wait lint.** A register touched while a load may still be writing
  it gets a warning with both Python lines (`lint="error"` makes it fatal).
  It models in-order vmcnt/loadcnt and out-of-order SMEM.
* **gfx1250 high VGPRs.** CDNA5 can address 1024 VGPRs, but instructions
  encode only 8 bits. `llvm-mc` rejects `v300`. pygcn rewrites the operands
  and inserts `s_set_vgpr_msb` using the same conventions as LLVM's
  `AMDGPULowerVGPREncoding`: mode 0 at labels and branches, folding into
  don't-care slots, hoisting above waits, and the setreg(MODE) `s_nop`.
  LLVM's own disassembler confirms the result in the tests.

**Errors point at Python.** Assembler diagnostics are mapped back to the line
that emitted the instruction:

```
/path/kernel.py:12: error: literal operands are not supported
    v_mad_u32_u24 v1, s2, 0x100, v0
    ^ from Python: gcn.v_mad_u32_u24(gid, wg, 256, tid)
```

**Transpiler.** It reads AMDGPU assembly from hipcc, clang, or Triton and
writes a pygcn kernel, one `gcn.*` call per instruction, keeping the
original ABI:

```bash
python -m pygcn.transpile kernel.s > kernel.py
```

Re-emitting the transpiled kernels gives **byte-identical machine code**. The
test suite checks this on hipcc output and runs the transpiled kernels.

**Runtime.** It uses HIP through ctypes, with no PyTorch or JAX needed:
`DeviceArray`, `Timer`, and launching with numpy arrays (copied in and out)
or with device pointers. Objects with `data_ptr()` are accepted, but the
torch path isn't tested yet.

## Examples

* `examples/portable/vector_add.py`: the basics.
* `examples/portable/rms_norm.py`: `dwordx4` loads, `wave_reduce`, LDS
  partials, barrier. Runs on gfx950 at about 3.8 TB/s for 2048×8192 f32 and
  also assembles for gfx1250.
* `examples/gfx950/gemm_mfma.py`: fp16 GEMM, `C = A @ W.T`.
  `v_mfma_f32_16x16x16_f16` with AGPR accumulators, a 2×2 wave grid,
  register double-buffering, and an SGPR K-loop. Correct from 64³ to 4096³.
  About 63 TFLOPS at 4096³ on MI355X; it's a teaching kernel with no LDS.
* `examples/cdna5/gemm_wmma.py`: the same GEMM for gfx1250, using
  `v_wmma_f32_16x16x32_f16`, 64×64 wave tiles, and 384 VGPRs. Accumulators
  are pinned at v256+, so the MSB pass needs only 11 mode switches.
  It assembles but hasn't been run on silicon.

## Toolchain

You need `llvm-mc` and `ld.lld` with AMDGPU support. pygcn searches, per
target: `$PYGCN_LLVM_BIN`, `$ROCM_PATH/llvm/bin`, `/opt/rocm/llvm/bin`, then
`$PATH`, and uses the first `llvm-mc` that accepts the `-mcpu`. ROCm 7.0
doesn't know gfx1250, so point `PYGCN_LLVM_BIN` at a recent upstream
build:

```bash
cmake -G Ninja ../llvm-project/llvm -DLLVM_TARGETS_TO_BUILD=AMDGPU \
      -DLLVM_ENABLE_PROJECTS=lld -DCMAKE_BUILD_TYPE=Release
ninja llvm-mc llvm-objdump lld
```

Regenerate the mnemonic database from an llvm-project checkout:

```bash
python tools/gen_isa_db.py --llvm-project ../llvm-project --llvm-bin ../llvm-build/bin \
    gfx908 gfx90a gfx942 gfx950 gfx1250
```

## Tests

```bash
pip install pytest numpy
cd pygcn && pytest -q            # 52 tests; GPU tests skip when no AMD GPU is present
```

## Limitations / next steps

* gfx1250 has only been checked against LLVM's assembler and disassembler. Nothing has run on CDNA5 hardware.
* See [NOTES.md](NOTES.md) for design notes, context, and the full TODO list.
* MFMA hazard padding is conservative (worst-case pass counts). An exact
  table needs LLVM's per-opcode latency model.
* The lint scans linearly and doesn't follow branches.
* Not implemented yet: scratch/spilling, kernarg preloading, DPP-based
  reductions, TDM/async-LDS helpers for gfx1250 (the raw instructions work),
  torch/JAX integration, and LDS-staged GEMMs.
