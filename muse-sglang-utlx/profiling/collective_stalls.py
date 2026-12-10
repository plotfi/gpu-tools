#!/usr/bin/env python3
"""Separate real all-reduce cost from stalls in a trace.

An all-reduce kernel spins until every rank arrives, so its GPU time includes waiting. A few
multi-second calls can make "comm" dominate the kernel inventory while the typical call is ~10 us.
This prints, for one rank, the duration distribution of each collective kernel, how much of its
time is in calls over --stall-ms, and the list of those stalls.

    python -I collective_stalls.py TRACE_DIR [--rank 0] [--stall-ms 5]

If every rank shows the same stalls at the same time with no GPU idle gap, no rank was late:
the GPUs were held up from outside the server (another process, a daemon, the fabric).
"""
import argparse
import glob
import gzip
import json
import re

# aiter / RCCL collectives, plus the TLX ones from sglang/kernels/tlx_ops/kernels/{allreduce,collectives}.
COLLECTIVE = re.compile(r"cross_device_reduce|ar_ll_|allgather|all_gather|reduce_scatter|nccl|rccl|quick_?ar|"
                        r"_one_stage_kernel|_two_stage_kernel|_one_shot_kernel|_two_shot_kernel|_pull_kernel", re.I)


def short(name):
    for pat in ("cross_device_reduce_2stage", "ar_ll_gfx9", "allgather_vec", "reduce_scatter_split_first_dim",
                "_reduce_scatter_kernel", "ncclDevKernel", "_one_stage_kernel", "_two_stage_kernel",
                "_one_shot_kernel", "_two_shot_kernel", "_pull_kernel"):
        if pat in name:
            return pat
    return name[:40]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dir")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--stall-ms", type=float, default=5.0)
    args = ap.parse_args()

    paths = glob.glob(f"{args.trace_dir}/*-TP-{args.rank}-*.trace.json.gz")
    if not paths:
        raise SystemExit(f"no TP-{args.rank} trace in {args.trace_dir}")
    kernels = [e for e in json.load(gzip.open(paths[0]))["traceEvents"]
               if e.get("ph") == "X" and e.get("cat") == "kernel"]
    t0 = min(e["ts"] for e in kernels)
    span = max(e["ts"] + e["dur"] for e in kernels) - t0
    stall_us = args.stall_ms * 1e3

    by_name = {}
    for e in kernels:
        if COLLECTIVE.search(e["name"]):
            by_name.setdefault(short(e["name"]), []).append(e)

    print(f"TP{args.rank}: trace span {span / 1e6:.1f} s")
    print(f"{'collective':28s} {'calls':>7s} {'p50_us':>7s} {'p99_us':>7s} {'total_s':>8s} {'stalls':>7s} {'in_stalls_s':>11s}")
    stalls = []
    for name, evs in sorted(by_name.items(), key=lambda kv: -sum(e["dur"] for e in kv[1])):
        ds = sorted(e["dur"] for e in evs)
        big = [e for e in evs if e["dur"] > stall_us]
        stalls += big
        print(f"{name:28s} {len(ds):7d} {ds[len(ds) // 2]:7.0f} {ds[int(0.99 * (len(ds) - 1))]:7.0f} "
              f"{sum(ds) / 1e6:8.2f} {len(big):7d} {sum(e['dur'] for e in big) / 1e6:11.2f}")

    total = sum(e["dur"] for evs in by_name.values() for e in evs)
    lost = sum(e["dur"] for e in stalls)
    print(f"\ncollectives {total / 1e6:.2f} s, of which {lost / 1e6:.2f} s in {len(stalls)} calls over {args.stall_ms:g} ms")
    print(f"without those calls: {(total - lost) / 1e6:.2f} s collectives, span would be ~{(span - lost) / 1e6:.1f} s")
    if stalls:
        print(f"\nstalls over {args.stall_ms:g} ms (compare the times across ranks with --rank):")
        for e in sorted(stalls, key=lambda e: e["ts"]):
            print(f"  t={(e['ts'] - t0) / 1e6:8.3f} s  {e['dur'] / 1e3:9.1f} ms  {short(e['name'])}")


if __name__ == "__main__":
    main()
