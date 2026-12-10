"""Target descriptions.

Everything that differs between AMD GPU generations and that the DSL needs
to know about lives here: wave size, register file shape, how the hardware
hands the kernel its workgroup / work-item IDs, which wait-counter
instructions exist, and the mnemonic spelling of the common memory ops.

Two ISA families are modeled:

* ``gfx9``  - GCN-derived CDNA1-4 (gfx908, gfx90a, gfx942, gfx950).
  wave64, ``s_waitcnt vmcnt/lgkmcnt``, MFMA + AGPRs, ``global_load_dword``.
* ``gfx12`` - CDNA5 / gfx1250 (GFX12.5). wave32 only, split
  ``s_wait_{load,store,ds,km,x,async,tensor}cnt`` counters, WMMA (no AGPRs),
  up to 1024 VGPRs addressed via ``s_set_vgpr_msb``, architected SGPRs
  (workgroup IDs in TTMP7/TTMP9), ``global_load_b32``.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Target:
    name: str                      # e.g. "gfx950"
    family: str                    # "gfx9" | "gfx12"
    wave_size: int                 # 64 | 32
    max_sgprs: int                 # addressable SGPRs (excluding VCC etc.)
    max_vgprs: int                 # architectural VGPRs addressable
    max_agprs: int = 0             # accumulation VGPRs (gfx908+ CDNA gfx9)
    unified_vgpr_file: bool = False  # gfx90a+: AGPRs live after VGPRs, needs accum_offset
    packed_tid: bool = False       # work-item IDs packed into v0 (10 bits each)
    architected_sgprs: bool = False  # workgroup IDs in TTMP registers, not user SGPRs
    vgpr_msb: bool = False         # VGPRs >= 256 reachable only through s_set_vgpr_msb
    max_lds: int = 65536
    vgpr_alloc_granule: int = 8
    features: frozenset[str] = field(default_factory=frozenset)

    # ------------------------------------------------------------------
    @property
    def triple(self) -> str:
        return "amdgcn-amd-amdhsa"

    @property
    def is_gfx9(self) -> bool:
        return self.family == "gfx9"

    @property
    def is_gfx12(self) -> bool:
        return self.family == "gfx12"

    @property
    def lane_mask_sgprs(self) -> int:
        """SGPRs needed to hold one lane mask (EXEC/VCC-sized value)."""
        return 2 if self.wave_size == 64 else 1

    @property
    def exec_reg(self) -> str:
        return "exec" if self.wave_size == 64 else "exec_lo"

    @property
    def vcc_reg(self) -> str:
        return "vcc" if self.wave_size == 64 else "vcc_lo"

    @property
    def mask_suffix(self) -> str:
        """``_b64`` or ``_b32`` for SALU ops on lane masks."""
        return "_b64" if self.wave_size == 64 else "_b32"

    def has(self, feature: str) -> bool:
        return feature in self.features

    # -- mnemonic spelling for portable macros ----------------------------
    def mem_suffix(self, dwords: int) -> str:
        """Size suffix for global/buffer/scratch/flat loads & stores."""
        if self.is_gfx12:
            return {1: "b32", 2: "b64", 3: "b96", 4: "b128"}[dwords]
        return {1: "dword", 2: "dwordx2", 3: "dwordx3", 4: "dwordx4"}[dwords]

    def smem_suffix(self, dwords: int) -> str:
        if self.is_gfx12:
            return {1: "b32", 2: "b64", 3: "b96", 4: "b128", 8: "b256", 16: "b512"}[dwords]
        return {1: "dword", 2: "dwordx2", 4: "dwordx4", 8: "dwordx8", 16: "dwordx16"}[dwords]

    def smem_widths(self) -> tuple[int, ...]:
        return (16, 8, 4, 2, 1)

    def ds_suffix(self, dwords: int) -> tuple[str, str]:
        """(load mnemonic, store mnemonic) for an N-dword LDS access."""
        if self.is_gfx12:
            s = {1: "b32", 2: "b64", 3: "b96", 4: "b128"}[dwords]
            return f"ds_load_{s}", f"ds_store_{s}"
        s = {1: "b32", 2: "b64", 3: "b96", 4: "b128"}[dwords]
        return f"ds_read_{s}", f"ds_write_{s}"

    @property
    def v_add_u32(self) -> str:
        """No-carry 32-bit VALU integer add."""
        return "v_add_nc_u32" if self.is_gfx12 else "v_add_u32"

    @property
    def v_sub_u32(self) -> str:
        return "v_sub_nc_u32" if self.is_gfx12 else "v_sub_u32"

    @property
    def v_subrev_u32(self) -> str:
        return "v_subrev_nc_u32" if self.is_gfx12 else "v_subrev_u32"


_GFX9_COMMON = dict(family="gfx9", wave_size=64, max_sgprs=102, max_vgprs=256)

TARGETS: dict[str, Target] = {
    "gfx908": Target("gfx908", **_GFX9_COMMON, max_agprs=256,
                     features=frozenset({"mfma", "agpr"})),
    "gfx90a": Target("gfx90a", **_GFX9_COMMON, max_agprs=256, unified_vgpr_file=True,
                     packed_tid=True, features=frozenset({"mfma", "agpr", "fp64_mfma"})),
    "gfx942": Target("gfx942", **_GFX9_COMMON, max_agprs=256, unified_vgpr_file=True,
                     packed_tid=True,
                     features=frozenset({"mfma", "agpr", "fp64_mfma", "fp8", "sc_bits"})),
    "gfx950": Target("gfx950", **_GFX9_COMMON, max_agprs=256, unified_vgpr_file=True,
                     packed_tid=True, max_lds=163840,
                     features=frozenset({"mfma", "agpr", "fp64_mfma", "fp8", "sc_bits",
                                         "mfma_f8f6f4", "ds_read_tr"})),
    # CDNA5. See LLVM GCNFeatures.td FeatureISAVersion12_50.
    "gfx1250": Target("gfx1250", family="gfx12", wave_size=32, max_sgprs=106,
                      max_vgprs=1024, packed_tid=True, architected_sgprs=True,
                      vgpr_msb=True, max_lds=327680, vgpr_alloc_granule=16,
                      features=frozenset({"wmma", "tdm", "async_lds", "clusters",
                                          "vgpr_msb", "split_waitcnt", "scope_bits"})),
}
TARGETS["cdna5"] = TARGETS["gfx1250"]
TARGETS["cdna4"] = TARGETS["gfx950"]
TARGETS["cdna3"] = TARGETS["gfx942"]


def get_target(name: str | Target) -> Target:
    if isinstance(name, Target):
        return name
    if name == "auto":
        return get_target(detect_target())
    base = name.split(":")[0]  # strip ":sramecc+:xnack-"
    try:
        return TARGETS[base]
    except KeyError:
        raise ValueError(
            f"unknown target {name!r}; known: {sorted(k for k in TARGETS if k.startswith('gfx'))}"
        ) from None


@functools.lru_cache(maxsize=1)
def detect_target() -> str:
    """Return the gfx name of the first visible GPU (``amdgpu-arch``)."""
    env = os.environ.get("PYGCN_TARGET")
    if env:
        return env
    candidates = [shutil.which("amdgpu-arch"), "/opt/rocm/llvm/bin/amdgpu-arch"]
    for exe in candidates:
        if exe and os.path.exists(exe):
            try:
                out = subprocess.run([exe], capture_output=True, text=True, timeout=30).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            names = [l.strip() for l in out.splitlines() if l.strip().startswith("gfx")]
            if names:
                return names[0]
    raise RuntimeError("target='auto' but no AMD GPU detected; pass target='gfx950' etc.")
