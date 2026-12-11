"""Collective-stall statistics of an rp_region_ab.sh run (rocprofv3 CSVs, one set per process), per rank and traced
request: span, joint calls, collective time in calls > 1 ms, worst calls; slowest hipGraphLaunch calls; KFD events.
    python3 rp_stalls.py RUN_DIR [RUN_DIR...]        (RUN_DIR = $PROF_DIR/rp_region_<tag>/<i>_<cfg>)"""

import collections
import csv
import glob
import os
import re
import sys

COLL = ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter")
GAP_NS = 1_500_000_000  # collection is paused >= 2 s between traced requests


def ranks(run):
    """pid -> TP rank from the server log ('TP3 EP3 PID12345')."""
    m = {}
    for line in open(run + ".server.log", errors="replace"):
        for tp, pid in re.findall(r"TP(\d+)\S* EP\d+ PID(\d+)", line):
            m[pid] = int(tp)
    return m


def windows(ts):
    """Split sorted start timestamps into request windows at collection gaps."""
    out, start, prev = [], ts[0], ts[0]
    for t in ts[1:]:
        if t - prev > GAP_NS:
            out.append((start, prev))
            start = t
        prev = t
    out.append((start, prev))
    return out


def rows(path):
    if not os.path.exists(path):
        return
    yield from csv.DictReader(open(path, errors="replace"))


def main(run):
    pid_rank = ranks(run)
    print(f"== {run}")
    for kt in sorted(glob.glob(f"{run}/*_kernel_trace.csv")):
        pid = os.path.basename(kt).split("_")[0]
        if pid not in pid_rank:
            continue
        rank = pid_rank[pid]
        k = []
        try:
            for r in rows(kt):
                k.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
        except (csv.Error, TypeError, ValueError):
            pass  # truncated last line
        k.sort(key=lambda e: e[0])
        if not k:
            continue
        api = []
        try:
            for r in rows(f"{run}/{pid}_hip_api_trace.csv"):
                if r["Function"] == "hipGraphLaunch":
                    api.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
        except (csv.Error, TypeError, ValueError, KeyError):
            pass
        kfd = list(rows(f"{run}/{pid}_kfd_event_trace.csv")) + list(rows(f"{run}/{pid}_kfd_trace.csv"))
        wins = (
            [tuple(map(int, l.split()[1:])) for l in open(run + ".windows")]
            if os.path.exists(run + ".windows")
            else windows([e[0] for e in k])
        )
        for w, (a, b) in enumerate(wins):
            ks = [e for e in k if a <= e[0] <= b]
            if len(ks) < 10000:  # truncated trace / stray dispatches
                print(f"TP{rank} w{w}: only {len(ks)} kernels (truncated trace)")
                continue
            span = (max(e[1] for e in ks) - ks[0][0]) / 1e6
            joint = sum("_joint_fused" in e[2] or "joint_router" in e[2] for e in ks)
            coll = [(e[1] - e[0]) / 1e6 for e in ks if any(s in e[2] for s in COLL)]
            long_ = [d for d in coll if d > 1]
            gl = sorted(((e - s) / 1e6 for s, e in api if a <= s <= b), reverse=True)
            print(
                f"TP{rank} w{w}: span {span / 1e3:5.1f} s, joint {joint:6d}, {span * 1e3 / max(joint, 1):4.0f} us/joint, "
                f"coll {sum(coll) / 1e3:5.2f} s, >1ms {sum(long_) / 1e3:5.2f} s in {len(long_):4d}, >100ms "
                f"{sum(d > 100 for d in coll):3d}, top {[round(d) for d in sorted(coll, reverse=True)[:4]]} ms; "
                f"hipGraphLaunch n={len(gl)} top {[round(d, 1) for d in gl[:3]]} ms"
            )
        if kfd:
            print(f"  TP{rank} KFD events: {collections.Counter(r.get('Kind', r.get('Operation', '?')) for r in kfd)}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d.rstrip("/"))
