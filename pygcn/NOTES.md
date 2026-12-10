# pygcn: design notes, context, and TODO

These are working notes for picking pygcn up again. They cover why it exists,
how it is put together, what has been verified, the AMDGPU gotchas that cost
debugging time, and the open work. User-facing documentation is in
[README.md](README.md).

## Origin and goals

pygcn is an AMDGPU assembly DSL modeled on **pyptx**, a Python DSL for PTX.
The shared principle is **one Python call = one instruction**: no optimizer,
no scheduler, and no IR between the user's function and the emitted
assembly. Nothing quite like it existed for AMD. The nearest projects:

* Tensile / rocisa: Python that emits GCN assembly, but only for
  hipBLASLt's GEMM kernels.
* CLRX: a C++ macro assembler.
* Triton (AMD), Wave/TKW, TileLang, HipKittens: higher-level languages that
  hide the ISA.

PTX has virtual registers and `ptxas` behind it; GCN assembly doesn't. pygcn
therefore takes on the jobs `ptxas` would otherwise do, and keeps each one
visible in `kernel.asm()`:

* physical register allocation
* the kernel ABI, descriptor, and code-object-v5 metadata
* EXEC-mask control flow
* wait counters (by lint, not insertion)
* un-interlocked hazards
* gfx1250's high-VGPR encoding

## Targets

| Target | Arch | Wave | Notes |
| --- | --- | --- | --- |
| gfx908 | CDNA1 | 64 | ISA database only |
| gfx90a | CDNA2 | 64 | assembles |
| gfx942 | CDNA3 | 64 | assembles; same code paths as gfx950 |
| gfx950 | CDNA4 (MI350/MI355X) | 64 | **all tests run on hardware** |
| gfx1250 | CDNA5 | 32 | assembles and links with upstream LLVM; **never run** |

How gfx1250 differs from gfx9, as reflected in `target.py` and the macros.
The source of truth is upstream LLVM (`GCNFeatures.td`,
`FeatureISAVersion12_50`).

* **Waves:** wave32 only; the EXEC and VCC masks are 32-bit.
* **Instruction names:** gfx12 spellings (`_b32` memory suffixes,
  `v_add_nc_u32`, `s_and_not1_saveexec_b32`, ...).
* **Wait counters:** split into `s_wait_loadcnt` / `storecnt` / `dscnt` /
  `kmcnt` / `xcnt` / `asynccnt` / `tensorcnt` instead of `s_waitcnt
  vmcnt/lgkmcnt`.
* **Barriers:** `s_barrier_signal -1` + `s_barrier_wait -1` instead of
  `s_barrier`.
* **Matrix ops:** WMMA/SWMMAC instead of MFMA, and no AGPRs.
* **Workgroup IDs:** architected SGPRs. X is `ttmp9`; Y and Z are the low and
  high halves of `ttmp7` (see `AMDGPULegalizerInfo`).
* **High VGPRs:** up to 1024, but instructions encode only 8 bits.
  `s_set_vgpr_msb` provides the high bits (see "Passes" below).
* **Buffer descriptor (V#):** 57-bit base and 45-bit `num_records` (see
  `AMDGPULegalizerInfo::legalizePointerAsRsrcIntrin`).
* **Hazards:** ordinary data hazards are interlocked
  (`FeatureNoDataDepHazard`), but WMMA co-execution hazards are not.

## Architecture (file map)

```
pygcn/
  target.py     Target dataclass + TARGETS table; per-target mnemonic helpers
                (mem_suffix, v_add_u32, exec_reg, ...); detect_target via amdgpu-arch
  types.py      DType (f16/bf16/f32/f64/i*/u*/b32/b64) for operator sugar
  ir.py         Operands (GPR, Special, Imm, LabelRef, Mod, RawOp) and
                statements (Instr, Label, Comment, Raw) with SrcLoc
  _trace.py     TraceContext (statement list, register files, labels, scopes,
                if-stack, LDS offset, derived-value cache); RegisterFile
                first-fit allocator with tuple alignment
  regs.py       Reg handles: views reg[i], reg[a:b], .lo/.hi; -reg/abs(reg)
                modifiers; operator sugar (+ - * << & | ^ < == ...) that emits
                exactly one instruction (or materializes a literal on gfx9 VOP3)
  ops.py        emit(), operand/modifier formatting, mnemonic emitters
  isa.py        per-target mnemonic database check (isa_db/*.txt) with
                "did you mean" suggestions; PYGCN_NO_ISA_CHECK=1 bypass
  gcn.py        the user namespace: any mnemonic attribute -> emitter; physical
                views v()/s()/a()/ttmp(); IDs; portable memory/wait/barrier
                macros; buffer_rsrc; if_/else_/loop/for_range; wave_reduce
  kernel.py     @kernel decorator: arg specs (Ptr/Scalar), kernarg layout,
                ABI register reservation, coalesced arg prologue, then the pass
                pipeline: lint -> hazards -> count registers -> VGPR-MSB
                lowering -> metadata. Also asm()/hsaco()/disasm()/resources()
                and launching.
  emitter.py    .amdhsa_kernel descriptor fields + code object v5 metadata YAML
  assembler.py  find_toolchain (PYGCN_LLVM_BIN, ROCm, PATH; probes -mcpu);
                llvm-mc + ld.lld with an on-disk cache; diagnostics mapped
                back to the Python line that emitted the instruction
  runtime.py    HIP via ctypes: DeviceArray, Module/Function.launch, Timer
  transpile.py  asm -> pygcn source (python -m pygcn.transpile file.s)
  passes/
    lint.py     missing-wait lint (vm/lgkm on gfx9, split counters on gfx12;
                SMEM treated as out-of-order)
    hazards.py  hazard recognizer + s_nop/v_nop insertion (fixed point over
                branches/back-edges)
    vgpr_msb.py gfx1250 s_set_vgpr_msb lowering
tools/gen_isa_db.py   regenerates isa_db from llvm/test/MC/AMDGPU + Disassembler tests
examples/portable/    vector_add, rms_norm (both targets)
examples/gfx950/      MFMA GEMM
examples/cdna5/       WMMA GEMM with >256 VGPRs
tests/                test_dsl, test_passes, test_toolchain, test_gpu
```

### Passes

**Hazards (`passes/hazards.py`).** gfx9 rules are ported from LLVM's
`GCNHazardRecognizer`:

| Hazard | Wait states |
| --- | --- |
| VALU writes SGPR → VMEM reads it | 5 |
| VALU writes SGPR → v_readlane/v_writelane lane select | 4 |
| gfx940+ "VDecCoExec": VALU writes SGPR → VALU reads it | 2 |
| gfx940+ "VDecCoExec": EXEC write → readlane | 4 |
| gfx940+ "VDecCoExec": VGPR → readlane | 1 |
| DPP | 2 / 5 |
| v_div_fmas | 4 |
| M0 | 1 |
| transcendental | 1 |
| wide store | 1 |
| VALU (VGPR or AGPR) → MFMA | 2 |
| EXEC → MFMA | 4 |
| MFMA, worst case | 20 on gfx950 / 19 on gfx942 |
| MFMA srcC partial overlap | 18 / 17 |
| same-MFMA srcC chain | 0 (2 for 4x4) |
| MFMA WAR | 15 |

gfx1250 uses only the WMMA co-execution table, counted in **VALU
instructions**: `s_nop` doesn't count, so `v_nop` is inserted. The
instruction sequence is iterated to a fixed point, so history merges at
labels and loop back-edges are covered.

**VGPR MSB (`passes/vgpr_msb.py`)** follows the conventions of LLVM's
`AMDGPULowerVGPREncoding`:

* **Encoding:** the immediate is `new | old << 8`, where
  `mode = src0 | src1<<2 | src2<<4 | dst<<6`.
* **Boundaries:** the mode is 0 at every label and branch.
* **Folding:** slots an instruction doesn't use are don't-care, so a later
  requirement can fold into the previous `s_set_vgpr_msb`. This matters
  because each one implicitly waits for XCNT==0.
* **Hoisting:** a new `s_set_vgpr_msb` is hoisted above directly preceding
  waits, barriers, and `s_delay_alu`.
* **setreg workaround:** an `s_nop 0` is inserted after
  `s_setreg_imm32_b32 hwreg(HW_REG_MODE...)`.
* **Rejected:** high VGPRs inside `s_clause`, in VOPD/VIMAGE, or next to a
  hand-written `s_set_vgpr_msb` are errors.
* **Test oracle:** tip-of-tree `llvm-objdump` prints `v44 /*v300*/`, which
  the tests use to check this pass independently.

**Lint (`passes/lint.py`)** is a linear scan. It warns when an instruction
touches a register that has a load still pending, and the message includes
both Python source lines.

## Environment used during development

* 8x MI355X (gfx950), ROCm 7.0.2. Other jobs share the box, and GPU 3 is
  often busy.
* ROCm 7.0.2's `llvm-mc` (LLVM 20) does **not** know gfx1250. gfx1250 was
  built and tested with a tip-of-tree llvm-project build:
  ```bash
  cmake -G Ninja ../llvm-project/llvm -DLLVM_TARGETS_TO_BUILD=AMDGPU \
        -DLLVM_ENABLE_PROJECTS=lld -DCMAKE_BUILD_TYPE=Release
  ninja llvm-mc llvm-objdump lld
  export PYGCN_LLVM_BIN=$PWD/bin
  ```
  `tests/conftest.py` also detects an `llvm-build/bin` that sits next to the
  pygcn checkout or next to its parent.
* Python: a venv with `numpy`, `pytest`. Run `pytest -q` from this directory.
  All 52 tests pass on the MI355X box; GPU tests skip without a GPU, and
  toolchain tests skip without a suitable `llvm-mc`.

## What has been verified

* **On MI355X:**
  * vector add, if/else, loops, LDS, `wave_reduce`, hidden args
    (`num_workgroups`), and the MFMA 16x16x16 f16 lane layout.
  * Hazard regression test: `readfirstlane` followed by a VALU reading the
    SGPR.
* **GEMM** (`examples/gfx950/gemm_mfma.py`): correct from 64³ to 4096³, about
  **63 TFLOPS** at 4096³. That's a small fraction of peak; it's a teaching
  kernel with no LDS staging.
* **RMSNorm:** about **3.8 TB/s** on 2048×8192 f32.
* **Transpiler:** hipcc output → pygcn → re-assembled gives byte-identical
  machine code for 3 kernels, and the transpiled kernels run correctly.
* **gfx1250:** all examples assemble and link. LLVM's disassembler confirms
  the MSB lowering, and the WMMA GEMM disassembles as expected. **Never run on
  hardware.**

MFMA 16x16x16 f16 layout, verified on hardware:

* A: lane `l` holds `A[l%16, 4*(l//16)+j]`.
* B: lane `l` holds `B[4*(l//16)+j, l%16]`.
* D: lane `l` holds `D[4*(l//16)+i, l%16]`.

## Gotchas (each cost real debugging time)

* **gfx950 stale SGPR:** `v_readfirstlane_b32 sX` followed immediately by a
  VALU that reads `sX` gets stale data (LLVM's "VDecCoExec" hazard, which
  needs 2 wait states). This showed up as wrong reduction results; the
  hazard pass fixes it.
* **Arg names that YAML reads as booleans:** LLVM's AMDHSA metadata reader
  parses `.name: n` (also y/yes/no/on/off/true/false/null/~) as a bool even
  when quoted, which gives "invalid HSA metadata". `kernel._meta_name` omits
  those names.
* **LDS size at dispatch:** it comes from the metadata's
  `.group_segment_fixed_size`, not from the descriptor. The transpiler
  initially produced 0 there, and the transpiled reduction gave wrong results.
* **Hidden kernargs:** HIP fills them even when launching through
  `HIP_LAUNCH_PARAM_BUFFER_POINTER`.
* **gfx9 VOP3 literals:** VOP3 can't take literals on gfx9. The operator
  sugar moves them into a register first, while raw instruction calls get an
  assembler error that points at the Python line.
* **Truthiness of `Reg`:** `Reg.__bool__` raises, so internal code must test
  `x is not None`, never `x or y`.
* **ISA database false positives:** an earlier database missed valid
  mnemonics such as `v_lshlrev_b64`. Sampling more MC tests and adding
  Disassembler CHECK lines fixed that.

## TODO (prioritized)

### Correctness

1. **gfx1250 WMMA hazard counts should come from LLVM's latency
   categories.** `hazards._wmma_class` guesses the class from the mnemonic:
   9/8 for names containing `iu8`/`f8f6f4`, otherwise 5/4; SWMMAC is 5/4 for
   iu8, otherwise 3/2. LLVM (`checkWMMACoexecutionHazards`,
   `getWMMAHazardInstInCategory`) instead picks the row from each opcode's
   scheduling latency:

   | Latency | Category | WMMA→WMMA / WMMA→VALU |
   | --- | --- | --- |
   | 4 | 6 | 2 / 1 |
   | 8 | 0 (WMMA) or 2 (SWMMAC) | 5 / 4 or 3 / 2 |
   | 16 | 1 (WMMA) or 3 (SWMMAC) | 9 / 8 or 5 / 4 |

   The gfx1251-style "lowest rate" parts add categories 4 and 5 (up to
   17 / 16). The name heuristic can **under-pad** any latency-16 op whose name
   lacks `iu8`/`f8f6f4`; the 128-deep fp8 and fp4 variants are likely
   cases. Fix: generate a mnemonic → latency table from LLVM's sched model,
   via `llvm-tblgen` or `llvm-mca -mcpu=gfx1250 --instruction-info`, and
   check it in next to `isa_db`. Also check the register-overlap rules
   (`hasWMMAToWMMARegOverlap`, `hasWMMAToVALURegOverlap`) against
   `_required_gfx12`.
2. **Run gfx1250 on hardware** once it's available: the portable tests, the
   WMMA GEMM numerics, and the `ttmp` workgroup IDs.
3. **Exact MFMA hazards:** the padding uses LLVM's worst-case pass counts.
   An exact table needs LLVM's per-opcode MFMA pass counts, which would
   remove the over-padding (perf, not correctness).
4. **Branch-aware lint:** it is linear today. It should merge pending-load
   state at labels like the hazard pass does, so it neither misses waits
   across branches nor raises false positives.

### Features

5. **LDS-staged GEMM** for gfx950: global → LDS (or `buffer_load ... lds`),
   `ds_read_b64_tr_b16`, software pipelining, larger tiles. The goal is a
   kernel that's actually competitive, as a showcase.
6. **gfx1250 data-movement helpers:** TDM (`tensor_load_to_lds`), async
   LDS loads, and cluster barriers. The raw instructions already work; this
   is macros plus wait-counter and lint modeling (`asynccnt`, `tensorcnt`).
7. **Kernarg preloading** (`.amdhsa_user_sgpr_kernarg_preload_length`) on
   gfx942+.
8. **DPP / `v_permlane*` reductions** as an alternative to the
   `ds_bpermute` butterfly in `wave_reduce`.
9. **Scratch / spilling:** at least an explicit `gcn.scratch_*` API with the
   private-segment ABI set up.
10. **torch / JAX interop:** `device_pointer()` accepts `data_ptr()` and
   `__cuda_array_interface__`, but neither path has been tested. Also launch
   on the framework's current stream.
11. **ISA database for more targets** (gfx11/gfx12 RDNA) if wanted.
    `tools/gen_isa_db.py` already supports any `-mcpu`.

### Infrastructure

12. **CI:** GitHub Actions running `tests/test_dsl.py` and
    `tests/test_passes.py` (pure Python). The toolchain tests need an LLVM
    with AMDGPU (either a ROCm container or a cached upstream build).
13. **Packaging:** `pyproject.toml` builds a wheel; publishing to PyPI is
    not set up.

## Ground rules for future changes

* Keep "one call = one instruction". Passes may *insert* nops, waits (lint
  only warns), and `s_set_vgpr_msb`, but never reorder or rewrite the user's
  instructions.
* Cite public sources (upstream LLVM, public AMD ISA guides) in comments.
* When adding a hazard or encoding rule, add a test that checks against an
  LLVM oracle (disassembler annotation, `llvm-mc` acceptance) where one
  exists.
