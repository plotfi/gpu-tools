"""Why a rank arrives late at a stalled collective (rp_region_ab.sh run with all 8 ranks traced). For the N biggest
collective stalls: entry / exit of every rank, the latest entrant, that rank's GPU-idle gap right before its entry
(no kernel on any queue), and the HIP API calls of that process overlapping the gap (host blocked in hipGraphLaunch
vs. host not calling at all).   python3 rp_why_late.py RUN_DIR [N]"""

import csv
import glob
import os
import re
import sys

COLL = ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter")
run = sys.argv[1].rstrip("/")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
pid_rank = {
    pid: int(tp)
    for line in open(run + ".server.log", errors="replace")
    for tp, pid in re.findall(r"TP(\d+)\S* EP\d+ PID(\d+)", line)
}
rank_pid = {r: p for p, r in pid_rank.items()}


def load(path, cols):
    out = []
    if not os.path.exists(path):
        return out
    try:
        for r in csv.DictReader(open(path, errors="replace")):
            out.append(tuple(r[c] for c in cols))
    except (csv.Error, TypeError, KeyError):
        pass
    return out


K = {}
for kt in glob.glob(f"{run}/*_kernel_trace.csv"):
    pid = os.path.basename(kt).split("_")[0]
    if pid in pid_rank:
        rows = load(kt, ("Start_Timestamp", "End_Timestamp", "Kernel_Name", "Queue_Id"))
        K[pid_rank[pid]] = sorted((int(a), int(b), n, q) for a, b, n, q in rows if a.isdigit() and b.isdigit())
print(f"ranks traced: {sorted(K)}")
ref = max(K, key=lambda r: len(K[r]))
colls = {r: [e for e in k if any(s in e[2] for s in COLL)] for r, k in K.items()}
big = sorted(colls[ref], key=lambda e: e[0] - e[1])[:N]
API = {}
for b in sorted(big):
    per = {}
    for r, cs in colls.items():
        ov = [c for c in cs if c[0] < b[1] and c[1] > b[0]]
        if ov:
            per[r] = max(ov, key=lambda c: min(c[1], b[1]) - max(c[0], b[0]))
    t0 = min(c[0] for c in per.values())
    late = max(per, key=lambda r: per[r][0])
    print(f"\n--- {(b[1] - b[0]) / 1e6:.0f} ms {b[2][:45]}  (t=0: first entry)")
    print("  " + "  ".join(f"TP{r}:{(c[0] - t0) / 1e6:+.1f}..{(c[1] - t0) / 1e6:+.1f}" for r, c in sorted(per.items())))
    missing = sorted(set(range(8)) - set(per))
    if missing:
        print(f"  no overlapping collective on {missing} (untraced or not yet launched)")
    k = K[late]
    entry = per[late][0]
    # largest GPU-idle gap (no kernel on any queue) in the 3 s before the late rank's entry
    i = next(j for j, e in enumerate(k) if e[0] >= entry)
    j0 = i
    while j0 > 0 and k[j0 - 1][0] > entry - 3_000_000_000:
        j0 -= 1
    busy, gap0, gap1, after = k[j0][1], entry, entry, k[i]
    for e in k[j0 + 1:i + 1]:
        if e[0] - busy > gap1 - gap0:
            gap0, gap1, after = busy, e[0], e
        busy = max(busy, e[1])
    print(f"  latest entrant TP{late}: entered {(entry - t0) / 1e6:+.1f} ms; largest GPU-idle gap in the 3 s before: "
          f"{(gap1 - gap0) / 1e6:.1f} ms ({(gap0 - t0) / 1e6:+.1f}..{(gap1 - t0) / 1e6:+.1f}), next kernel {after[2][:40]} q{after[3]}")
    entry = gap1
    if late not in API:
        API[late] = sorted(
            (int(a), int(b_), f, t)
            for a, b_, f, t in load(
                f"{run}/{rank_pid[late]}_hip_api_trace.csv", ("Start_Timestamp", "End_Timestamp", "Function", "Thread_Id")
            )
            if a.isdigit() and b_.isdigit()
        )
    api = API[late]
    if not api:
        print("  (no HIP API trace for this rank)")
        continue
    ov = [a for a in api if a[0] < entry and a[1] > gap0]
    longest = sorted(ov, key=lambda a: a[0] - a[1])[:5]
    print(f"  HIP calls overlapping the idle gap: {len(ov)}; longest: "
          + ", ".join(f"{a[2]} {(a[1] - a[0]) / 1e6:.1f} ms (tid {a[3]}, {(a[0] - t0) / 1e6:+.1f}..{(a[1] - t0) / 1e6:+.1f})" for a in longest))
    # host silence: largest interval with no HIP call in flight during the gap
    calls = sorted((max(a[0], gap0), min(a[1], entry)) for a in ov)
    cur, silent = gap0, 0
    for s, e in calls:
        silent = max(silent, s - cur)
        cur = max(cur, e)
    silent = max(silent, entry - cur)
    print(f"  longest stretch of the gap with no HIP call in flight: {silent / 1e6:.1f} ms")
