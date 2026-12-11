"""For the N biggest collective stalls of an rp_region_ab.sh run: per rank, the stalled collective's name / start / end
(relative to the earliest start) and the kernel that ran just before it.   python3 rp_stall_detail.py RUN_DIR [N]"""
import csv, glob, os, re, sys
COLL = ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter")
run = sys.argv[1].rstrip("/"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
pid_rank = {pid: int(tp) for line in open(run + ".server.log", errors="replace")
            for tp, pid in re.findall(r"TP(\d+)\S* EP\d+ PID(\d+)", line)}
K = {}
for kt in glob.glob(f"{run}/*_kernel_trace.csv"):
    pid = os.path.basename(kt).split("_")[0]
    if pid not in pid_rank: continue
    k = []
    try:
        for r in csv.DictReader(open(kt, errors="replace")):
            k.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"], r["Queue_Id"]))
    except (csv.Error, TypeError, ValueError): pass
    k.sort(); K[pid_rank[pid]] = k
ref = min(K, key=lambda r: -len(K[r]))
big = sorted((e for e in K[ref] if any(s in e[2] for s in COLL)), key=lambda e: e[0] - e[1])[:N]
for b in sorted(big):
    print(f"--- stall on TP{ref}: {(b[1] - b[0]) / 1e6:.0f} ms, {b[2][:60]}")
    rows = []
    for rank, k in sorted(K.items()):
        # this rank's collective overlapping the reference stall the most
        cand = [e for e in k if any(s in e[2] for s in COLL) and e[0] < b[1] and e[1] > b[0]]
        if not cand: rows.append(f"  TP{rank}: no overlapping collective"); continue
        c = max(cand, key=lambda e: min(e[1], b[1]) - max(e[0], b[0]))
        i = k.index(c)
        prev = [e for e in k[max(0, i - 50):i] if e[3] == c[3]][-1:] or [None]
        p = prev[0]
        rows.append(f"  TP{rank}: q{c[3]} start {(c[0] - b[0]) / 1e6:+9.1f} end {(c[1] - b[0]) / 1e6:+9.1f} ms  {c[2][:40]:40} "
                    f"prev(same queue) {p[2][:45] if p else '-'} ended {(p[1] - b[0]) / 1e6 if p else 0:+9.1f}")
    print("\n".join(rows))
