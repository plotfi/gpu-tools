"""What else ran on each rank while the biggest collective stalls were in flight (kernels on other queues overlapping
the stalled collective), plus the stalled collective's grid.   python3 rp_concurrent.py RUN_DIR [N]"""
import collections, csv, glob, os, re, sys
COLL = ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter")
run = sys.argv[1].rstrip("/"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
pid_rank = {pid: int(tp) for line in open(run + ".server.log", errors="replace")
            for tp, pid in re.findall(r"TP(\d+)\S* EP\d+ PID(\d+)", line)}
K = {}
for kt in glob.glob(f"{run}/*_kernel_trace.csv"):
    pid = os.path.basename(kt).split("_")[0]
    if pid not in pid_rank: continue
    k = []
    try:
        for r in csv.DictReader(open(kt, errors="replace")):
            k.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"], r["Queue_Id"], r["Grid_Size"] if "Grid_Size" in r else r.get("Grid_Size_X"), r.get("Workgroup_Size_X")))
    except (csv.Error, TypeError, ValueError): pass
    k.sort(); K[pid_rank[pid]] = k
for rank, k in sorted(K.items()):
    big = sorted((e for e in k if any(s in e[2] for s in COLL)), key=lambda e: e[0] - e[1])[:N]
    for b in big:
        over = [e for e in k if e[3] != b[3] and e[0] < b[1] and e[1] > b[0]]
        c = collections.Counter((e[3], e[2][:50]) for e in over)
        longest = max(over, key=lambda e: e[1] - e[0], default=None)
        print(f"TP{rank} stall {(b[1]-b[0])/1e6:6.0f} ms q{b[3]} grid {b[4]} wg {b[5]}: {len(over)} kernels on other queues; "
              f"longest {((longest[1]-longest[0])/1e6) if longest else 0:.1f} ms {longest[2][:50] if longest else ''} q{longest[3] if longest else ''}; "
              f"top {c.most_common(3)}")
