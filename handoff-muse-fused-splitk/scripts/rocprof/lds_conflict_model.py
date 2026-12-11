"""Bank-conflict model of the TLX split-K loop's LDS reads (gfx950), to pinpoint which operand / layout conflicts.

A padded shared layout ``with_bases([(512, 16)], bases, shape)``: element offset bit i <-> tensor coordinate bases[i]
(XOR-combined), then 16 pad elements after every 512. The MFMA operand read (``local_load`` -> 16x16x32 bf16 dot
operand) is one ds_read_b128 per lane: lane l reads row/col ``l % 16`` of the operand, K chunk ``l // 16`` (8 bf16).
LDS: 64 banks x 4 B; a b128 read is served in phases of PHASE lanes; conflict = max distinct dwords per bank - 1.
    python3 lds_conflict_model.py
"""

import sys

sys.path.insert(0, "/home/plotfi/tmp-utlx-tests.ofHRpp_part2/sglang-muse-setup/muse-sglang-mi355x/sglang-muse-utlx39/python")


def wg_bases(shape, contiguous_dim):  # copy of tlx_ops mm gfx950._wg_swizzled_offset_bases
    def basis(dim, bit):
        return [1 << bit, 0] if dim == 0 else [0, 1 << bit]

    free_dim = 1 - contiguous_dim
    cb = int(shape[contiguous_dim]).bit_length() - 1
    fb = int(shape[free_dim]).bit_length() - 1
    return [basis(contiguous_dim, b) for b in range(cb)] + [basis(free_dim, b) for b in range(4, fb)] + [
        basis(free_dim, b) for b in range(min(4, fb))
    ]


def splitk_bases(shape, contiguous_dim):
    """Proposed: 16-byte K vector, then the operand row bits 0-2 (8 consecutive MFMA lanes -> 8 different 16-byte bank
    groups), then the rest of K, then the remaining row bits."""

    def basis(dim, bit):
        return [1 << bit, 0] if dim == 0 else [0, 1 << bit]

    free_dim = 1 - contiguous_dim
    cb = int(shape[contiguous_dim]).bit_length() - 1
    fb = int(shape[free_dim]).bit_length() - 1
    return (
        [basis(contiguous_dim, b) for b in range(3)]
        + [basis(free_dim, b) for b in range(min(3, fb))]
        + [basis(contiguous_dim, b) for b in range(3, cb)]
        + [basis(free_dim, b) for b in range(3, fb)]
    )


def offsets(bases, shape, interval=512, pad=16):
    """coordinate -> padded element offset."""
    m = {}
    for off in range(shape[0] * shape[1]):
        r = c = 0
        for i, (dr, dc) in enumerate(bases):
            if off >> i & 1:
                r ^= dr
                c ^= dc
        m[(r, c)] = off + pad * (off // interval)
    assert len(m) == shape[0] * shape[1]
    return m


def conflicts(bases, shape, contiguous_dim, phase, banks=64):
    """Extra LDS cycles (sum over phases of max-ways - 1) for reading the whole operand once (16-row slabs x K chunks
    of 32), and the per-instruction worst ways."""
    off = offsets(bases, shape)
    K = shape[contiguous_dim]
    F = shape[1 - contiguous_dim]
    extra, worst, instrs = 0, 1, 0
    for f0 in range(0, F, 16):
        for k0 in range(0, K, 32):
            instrs += 1
            addr = []
            for lane in range(64):
                f, k = f0 + lane % 16, k0 + (lane // 16) * 8
                coord = (f, k) if contiguous_dim == 1 else (k, f)
                addr.append(off[coord] * 2)  # bytes, bf16
            for p in range(0, 64, phase):
                per_bank = {}
                for a in addr[p:p + phase]:
                    for d in range(4):  # 16 B = 4 dwords
                        dw = a // 4 + d
                        per_bank.setdefault(dw % banks, set()).add(dw)
                ways = max(len(s) for s in per_bank.values())
                extra += ways - 1
                worst = max(worst, ways)
    return extra, worst, instrs


TILES = {
    "mm kernel A [128,64] (calibration)": ((128, 64), 1),
    "mm kernel B [64,128] (calibration)": ((64, 128), 0),
    "QKV A [16,128]": ((16, 128), 1),
    "QKV A [32,128]": ((32, 128), 1),
    "QKV B [128,64]": ((128, 64), 0),
    "joint A [16,64]": ((16, 64), 1),
    "joint B [64,64]": ((64, 64), 0),
}
for phase in (8, 16):
    print(f"--- {phase}-lane phases: extra cycles / instr (worst ways)   current wg bases  ->  proposed")
    for name, (shape, cd) in TILES.items():
        e0, w0, n = conflicts(wg_bases(shape, cd), shape, cd, phase)
        e1, w1, _ = conflicts(splitk_bases(shape, cd), shape, cd, phase)
        print(f"  {name:36} {e0 / n:5.2f} ({w0}-way)  ->  {e1 / n:5.2f} ({w1}-way)")
