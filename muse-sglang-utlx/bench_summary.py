#!/usr/bin/env python3
"""Summarize bench_shahnameh results by label (e.g. baseline vs tlx): median and range of TTFT, decode tok/s, total.

    bench_summary.py RESULTS.jsonl [--label A --label B ...]
"""
import argparse
import collections
import json
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--label", action="append", help="only these labels (default: all, in file order)")
    args = ap.parse_args()

    by_label = collections.OrderedDict()
    with open(args.results, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                by_label.setdefault(r.get("label", ""), []).append(r)
    labels = args.label or list(by_label)

    def stat(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return "-"
        return f"{statistics.median(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"

    print(f"{'label':14s} {'n':>3s}  {'ttft s, median (range)':24s} {'decode tok/s':24s} {'total s':24s} completion")
    for lab in labels:
        rows = by_label.get(lab, [])
        comp = [r["completion_tokens"] for r in rows if r.get("completion_tokens")]
        print(f"{lab:14s} {len(rows):3d}  {stat(rows, 'ttft_s'):24s} {stat(rows, 'decode_tok_per_s'):24s} "
              f"{stat(rows, 'total_s'):24s} {statistics.median(comp) if comp else '-'}")


if __name__ == "__main__":
    main()
