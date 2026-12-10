#!/usr/bin/env python3
"""Merge per-rank kernel inventories (kernels-TP<r>.csv from kernel_inventory.py --rank <r>) into one
deduplicated kernel list, most expensive first: GPU time and launches summed over ranks.

  merge_ranks.py /tmp/muse-prof/run/per_rank [--csv merged.csv] [--top 100] [--width 90]
"""
import argparse
import collections
import csv
import glob
import os
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="directory holding kernels-TP*.csv")
    ap.add_argument("--csv", help="default: <dir>/kernels-all-ranks.csv")
    ap.add_argument("--top", type=int, default=100, help="rows to print (0 = all)")
    ap.add_argument("--width", type=int, default=90)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "kernels-TP*.csv")),
                   key=lambda f: int(re.search(r"TP(\d+)", f).group(1)))
    if not files:
        raise SystemExit(f"no kernels-TP*.csv in {args.dir}")

    merged = {}
    for f in files:
        rank = int(re.search(r"TP(\d+)", f).group(1))
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                m = merged.setdefault(r["kernel"], {
                    "backend": r["backend"], "defined_at": r.get("defined_at", ""),
                    "launched_by": r.get("python_frame") or r.get("launched_by_op", ""),
                    "calls": 0, "total_ms": 0.0, "ranks": {}})
                m["calls"] += int(r["calls"])
                m["total_ms"] += float(r["total_ms"])
                m["ranks"][rank] = float(r["total_ms"])
                if not m["launched_by"]:
                    m["launched_by"] = r.get("python_frame") or r.get("launched_by_op", "")

    total = sum(m["total_ms"] for m in merged.values()) or 1.0
    rows = sorted(merged.items(), key=lambda kv: -kv[1]["total_ms"])
    nranks = len(files)

    by_backend = collections.defaultdict(lambda: [0, 0.0])
    for _, m in rows:
        by_backend[m["backend"]][0] += 1
        by_backend[m["backend"]][1] += m["total_ms"]
    print(f"\n{len(rows)} distinct kernels across {nranks} ranks, "
          f"{sum(m['calls'] for _, m in rows)} launches, {total / 1000:.2f} s GPU time (summed over ranks)\n")
    print(f"{'backend':<16}{'kernels':>8}{'%time':>8}")
    for b, (n, t) in sorted(by_backend.items(), key=lambda kv: -kv[1][1]):
        print(f"{b:<16}{n:>8}{100 * t / total:>7.1f}%")

    print(f"\n{'rank':>4} {'%time':>6} {'cum%':>6} {'total_ms':>10} {'ms/rank':>9} {'calls':>8} {'avg_us':>8}  "
          f"{'backend':<15} kernel  @ definition")
    cum = 0.0
    for i, (name, m) in enumerate(rows[:args.top or None], 1):
        pct = 100 * m["total_ms"] / total
        cum += pct
        short = name if len(name) <= args.width else name[:args.width - 3] + "..."
        where = f"  @ {m['defined_at']}" if m["defined_at"] else ""
        print(f"{i:>4} {pct:>5.2f}% {cum:>5.1f}% {m['total_ms']:>10.2f} {m['total_ms'] / nranks:>9.2f} "
              f"{m['calls']:>8} {1000 * m['total_ms'] / m['calls']:>8.1f}  {m['backend']:<15} {short}{where}")

    out = args.csv or os.path.join(args.dir, "kernels-all-ranks.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank_by_time", "kernel", "backend", "pct", "total_ms_all_ranks", "ms_per_rank", "calls",
                    "avg_us", "num_ranks", "defined_at", "launched_by"]
                   + [f"TP{r}_ms" for r in range(nranks)])
        for i, (name, m) in enumerate(rows, 1):
            w.writerow([i, name, m["backend"], f"{100 * m['total_ms'] / total:.3f}", f"{m['total_ms']:.3f}",
                        f"{m['total_ms'] / nranks:.3f}", m["calls"], f"{1000 * m['total_ms'] / m['calls']:.2f}",
                        len(m["ranks"]), m["defined_at"], m["launched_by"]]
                       + [f"{m['ranks'].get(r, 0):.3f}" for r in range(nranks)])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
