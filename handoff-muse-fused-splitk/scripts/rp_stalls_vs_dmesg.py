"""Line up collective stalls (> MIN ms, from one rank's rocprofv3 kernel trace; monotonic ns) with amdgpu/KFD kernel
log events (dmesg raw timestamps, s since boot ~ CLOCK_MONOTONIC).   python3 rp_stalls_vs_dmesg.py MIN_MS RUN_DIR..."""
import csv, glob, os, re, subprocess, sys
COLL = ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter")
MIN = float(sys.argv[1])
ev = []
for line in subprocess.run(["dmesg"], capture_output=True, text=True).stdout.splitlines():
    m = re.match(r"\[\s*(\d+\.\d+)\]\s+(.*)", line)
    if m and re.search(r"amdgpu|kfd|KFD", m.group(2)):
        ev.append((float(m.group(1)), re.sub(r"0x[0-9a-f]+", "ADDR", m.group(2))[:90]))
for run in sys.argv[2:]:
    run = run.rstrip("/")
    kts = sorted(glob.glob(f"{run}/*_kernel_trace.csv"), key=os.path.getsize, reverse=True)
    k = []
    try:
        for r in csv.DictReader(open(kts[0], errors="replace")):
            if any(s in r["Kernel_Name"] for s in COLL):
                k.append((int(r["Start_Timestamp"]) / 1e9, int(r["End_Timestamp"]) / 1e9))
    except (csv.Error, TypeError, ValueError): pass
    wins = [tuple(int(x) / 1e9 for x in l.split()[1:]) for l in open(run + ".windows")]
    print(f"== {run.rsplit('/', 2)[-2]}/{run.rsplit('/', 1)[-1]} ({os.path.basename(kts[0]).split('_')[0]})")
    for w, (a, b) in enumerate(wins):
        stalls = [(s, e) for s, e in k if a <= s <= b and (e - s) * 1e3 > MIN]
        evs = [(t, m) for t, m in ev if a - 2 <= t <= b + 2]
        print(f"  req{w + 1} [{a:.1f} .. {b:.1f}]: {len(stalls)} stalls > {MIN} ms, {len(evs)} kernel-log events")
        for s, e in stalls:
            near = [t for t, _ in evs if s - 0.5 <= t <= e + 0.5]
            print(f"    stall {s:.3f}..{e:.3f} ({(e - s) * 1e3:.0f} ms): {len(near)} events within +-0.5 s "
                  f"{[round(t - s, 3) for t in near[:6]]}")
        if evs and not stalls:
            print(f"    events at {sorted(set(round(t, 1) for t, _ in evs))}")
