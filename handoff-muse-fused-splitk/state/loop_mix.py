"""Instruction mix of the MFMA loops in an AMDGCN dump: finds each backward branch whose body contains MFMAs and
prints per-loop counts by class, plus the per-K-element normalisation.   python3 loop_mix.py NAME=FILE.amdgcn ..."""

import collections
import re
import sys

CLASSES = [
    ("mfma", r"^v_mfma"),
    ("lds-dma load", r"^(buffer|global)_load\S*.*\blds\b"),
    ("global/buffer load", r"^(buffer|global)_load"),
    ("ds_read", r"^ds_read"),
    ("ds_write", r"^ds_write"),
    ("s_waitcnt", r"^s_waitcnt"),
    ("s_barrier", r"^s_barrier"),
    ("sched/setprio", r"^(s_setprio|s_sched|s_nop)"),
    ("salu", r"^s_"),
    ("valu", r"^v_"),
]


def loops(path):
    lines = [l.strip() for l in open(path)]
    labels = {l[:-1]: i for i, l in enumerate(lines) if re.match(r"^\.?L\w+:$", l)}
    out = []
    for i, l in enumerate(lines):
        m = re.match(r"^s_cbranch_\w+\s+(\.?L\w+)", l) or re.match(r"^s_branch\s+(\.?L\w+)", l)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            body = [x for x in lines[labels[m.group(1)] + 1 : i + 1] if x and not x.startswith((";", ".", "L"))]
            if any(x.startswith("v_mfma") for x in body):
                out.append(body)
    return out


for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    for n, body in enumerate(loops(path)):
        c = collections.Counter()
        for ins in body:
            op = ins.split()[0]
            for cls, rx in CLASSES:
                if re.match(rx, ins):
                    c[cls] += 1
                    break
            else:
                c["other"] += 1
        waits = collections.Counter(re.sub(r"\s+", " ", x) for x in body if x.startswith("s_waitcnt"))
        print(f"== {name} loop {n}: {len(body)} instrs  " + "  ".join(f"{k} {c[k]}" for k, _ in CLASSES + [("other", 0)] if c[k]))
        print("   waits: " + "; ".join(f"{w} x{k}" for w, k in waits.most_common(6)))
