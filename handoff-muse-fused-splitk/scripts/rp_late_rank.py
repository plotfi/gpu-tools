"""For a rank that entered a stalled collective late: its kernels (all queues) in the window before the late entry,
with idle gaps, to tell a slow kernel from an idle GPU (host not submitting).
    python3 rp_late_rank.py RUN_DIR RANK MIN_STALL_MS"""
import csv, glob, os, re, sys
COLL = ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter")
run, RANK, MIN = sys.argv[1].rstrip("/"), int(sys.argv[2]), float(sys.argv[3])
pid_rank = {pid: int(tp) for line in open(run + ".server.log", errors="replace")
            for tp, pid in re.findall(r"TP(\d+)\S* EP\d+ PID(\d+)", line)}
pid = [p for p, r in pid_rank.items() if r == RANK][0]
k = []
try:
    for r in csv.DictReader(open(f"{run}/{pid}_kernel_trace.csv", errors="replace")):
        k.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"], r["Queue_Id"]))
except (csv.Error, TypeError, ValueError): pass
k.sort()
api = []
p = f"{run}/{pid}_hip_api_trace.csv"
if os.path.exists(p):
    try:
        for r in csv.DictReader(open(p, errors="replace")):
            api.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Function"], r["Thread_Id"]))
    except (csv.Error, TypeError, ValueError, KeyError): pass
# biggest idle gaps (no kernel running on any queue) in the whole trace, and what precedes / follows them
busy_end, gaps = k[0][1], []
for i in range(1, len(k)):
    if k[i][0] - busy_end > MIN * 1e6:
        gaps.append((k[i][0] - busy_end, busy_end, i))
    busy_end = max(busy_end, k[i][1])
print(f"TP{RANK}: {len(k)} kernels, {len(gaps)} GPU-idle gaps > {MIN} ms; hip api records {len(api)}")
for g, t0, i in sorted(gaps, reverse=True)[:6]:
    before, after = k[i - 1], k[i]
    calls = sorted(((e - s) / 1e6, f, th) for s, e, f, th in api if s < t0 + g and e > t0)[-3:]
    print(f"  idle {g / 1e6:7.1f} ms: after {before[2][:45]} (q{before[3]}) -> next {after[2][:45]} (q{after[3]}); "
          f"longest overlapping HIP calls {[(round(d, 1), f) for d, f, _ in calls]}")
