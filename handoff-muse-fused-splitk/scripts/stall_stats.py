"""Collective-stall statistics of one profiled run (rank 0 trace): span, steps, and time collectives spend in calls
longer than 1 ms.   python3 stall_stats.py TRACE_DIR"""

import glob
import gzip
import json
import sys

d = sys.argv[1]
f = sorted(glob.glob(f"{d}/*TP-0-*.trace.json.gz"))[0]
ev = json.load(gzip.open(f))["traceEvents"]
k = sorted(
    (e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"),
    key=lambda e: e["ts"],
)
span = (k[-1]["ts"] + k[-1]["dur"] - k[0]["ts"]) / 1e3
coll = [
    e
    for e in k
    if any(s in e["name"] for s in ("cross_device_reduce", "ar_ll", "nccl", "allgather_vec", "reduce_scatter"))
]
steps = sum("_joint_fused" in e["name"] for e in k)
long_ = [e["dur"] for e in coll if e["dur"] > 1000]
big = sorted((e["dur"] for e in coll), reverse=True)[:5]
print(
    f"{d.rsplit('/', 1)[-1]}: span {span:.0f} ms, joint calls {steps}, span/step {span * 1e3 / max(steps, 1):.0f} us, "
    f"collective time {sum(e['dur'] for e in coll) / 1e3:.0f} ms of which {sum(long_) / 1e3:.0f} ms in {len(long_)} calls "
    f">1 ms; top 5 calls (ms) {[round(x / 1e3) for x in big]}"
)
