#!/usr/bin/env python3
"""Merge per-scenario kernel inventories (<root>/<scenario>/kernels-TP0.csv from stress_suite.sh)
into one table: every distinct kernel, which scenarios launched it, and its peak share of GPU time.
Kernels seen in only one scenario are the ones a single benchmark would have missed.

  kernel_union.py /tmp/muse-prof/stress-XXXX [--csv union.csv] [--width 80]
"""
import argparse
import csv
import glob
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--csv", help="default: <root>/union.csv")
    ap.add_argument("--width", type=int, default=80)
    args = ap.parse_args()

    kernels, scenarios = {}, []
    for path in sorted(glob.glob(os.path.join(args.root, "*", "kernels-TP0.csv"))):
        scen = os.path.basename(os.path.dirname(path))
        scenarios.append(scen)
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                k = kernels.setdefault(r["kernel"], {
                    "backend": r["backend"], "defined_at": r.get("defined_at", ""),
                    "scenarios": {}, "total_ms": 0.0})
                k["scenarios"][scen] = float(r["pct"])
                k["total_ms"] += float(r["total_ms"])
    if not kernels:
        raise SystemExit(f"no */kernels-TP0.csv under {args.root}")

    rows = sorted(kernels.items(), key=lambda kv: -max(kv[1]["scenarios"].values()))
    print(f"\n{len(kernels)} distinct kernels across {len(scenarios)} scenarios: {', '.join(scenarios)}\n")
    print(f"{'peak%':>6} {'#scen':>5}  {'backend':<15} kernel  [scenarios]  @ definition")
    for name, k in rows:
        peak = max(k["scenarios"].values())
        short = name if len(name) <= args.width else name[:args.width - 3] + "..."
        where = f"  @ {k['defined_at']}" if k["defined_at"] else ""
        scen = ",".join(sorted(k["scenarios"], key=lambda s: -k["scenarios"][s]))
        print(f"{peak:>5.1f}% {len(k['scenarios']):>5}  {k['backend']:<15} {short}  [{scen}]{where}")

    only = [n for n, k in rows if len(k["scenarios"]) == 1]
    print(f"\n{len(only)} kernels appeared in exactly one scenario")

    out = args.csv or os.path.join(args.root, "union.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kernel", "backend", "defined_at", "peak_pct", "num_scenarios", "total_ms"] + scenarios)
        for name, k in rows:
            w.writerow([name, k["backend"], k["defined_at"], f"{max(k['scenarios'].values()):.2f}",
                        len(k["scenarios"]), f"{k['total_ms']:.3f}"]
                       + [f"{k['scenarios'].get(s, 0):.2f}" for s in scenarios])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
