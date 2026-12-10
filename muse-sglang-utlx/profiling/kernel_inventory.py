#!/usr/bin/env python3
"""Build a GPU kernel inventory from an SGLang torch-profiler trace or a rocprofv3 kernel trace.

For every distinct kernel: backend (aiter / CK / hipBLASLt / FlyDSL / Triton / ATen / RCCL ...),
call count, total + average GPU time, share of GPU time, and (torch traces only) the CPU op and
Python frame that launched it -- i.e. where to hook a TLX replacement.

Usage:
  kernel_inventory.py /tmp/sglang-prof/<id>/            # dir of torch traces (*.trace.json.gz)
  kernel_inventory.py trace.json.gz --rank 0 --top 60
  kernel_inventory.py rocprof-out/                       # dir containing *kernel_trace.csv
  kernel_inventory.py ... --csv inventory.csv            # full table to CSV
  kernel_inventory.py run/ --attribute-from <SGLANG_TORCH_PROFILER_DIR>/graph_capture_profile
      # graph-replayed kernels carry no launch site; borrow it (by kernel name) from the CUDA-graph
      # capture traces written by --enable-profile-cuda-graph + SGLANG_GRAPH_BATCH_CAPTURE=1
"""
import argparse
import collections
import csv
import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import zlib

BACKEND_RULES = [
    ("comm", re.compile(r"nccl|rccl|all_?reduce|allgather|all_gather|reduce_scatter|"
                        r"cross_device|ar_ll_|custom_ar|quick_?ar|mori|dispatch_kernel|combine_kernel", re.I)),
    ("flydsl", re.compile(r"flydsl", re.I)),
    ("hipblaslt", re.compile(r"^Cijk_|Tensile|hipblaslt", re.I)),
    ("ck", re.compile(r"\bck::|ck_tile|kernel_gemm_xdl|device_gemm|\bck_", re.I)),
    ("aiter", re.compile(r"aiter|^_ZN5aiter|fmoe|fmha|mla_|_asm_|paged_attention", re.I)),
    ("triton-inductor", re.compile(r"^triton_(poi|red|per|tem|mm)_", re.I)),
    ("triton", re.compile(r"_triton$", re.I)),
    ("sgl-kernel", re.compile(r"sgl_kernel|sgl_hip|sglang::|flashinfer", re.I)),
    ("aten", re.compile(r"at::native|\bat::|c10::|elementwise_kernel|\breduce_kernel|"
                        r"vectorized_|unrolled_elementwise|index_elementwise|CatArray|"
                        r"radixSort|cub::|rocprim::|softmax_warp|layer_norm|sort_", re.I)),
]


def load_jit_names(triton_dirs, flydsl_dirs):
    """Kernel names from the Triton / FlyDSL on-disk caches, for exact backend attribution."""
    names = {}
    for d in triton_dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "*", "*.json")):
            try:
                with open(f) as fh:
                    n = json.load(fh).get("name")
                if n:
                    names[n] = "triton"
            except Exception:
                pass
    pat = re.compile(rb'kernel_metadata<"([A-Za-z0-9_.$]+)"')
    for d in flydsl_dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "*", "*.pkl")):
            try:
                with open(f, "rb") as fh:
                    for m in pat.finditer(fh.read()):
                        names[m.group(1).decode()] = "flydsl"
            except Exception:
                pass
    return names


PY_DEF = re.compile(r"^[ \t]*def[ \t]+(\w+)[ \t]*\(", re.M)
# FlyDSL names kernels with string literals: @flyc.kernel(name="..."), or a computed "..._flydsl".
PY_KERNEL_NAME = re.compile(r"""["'](\w+_flydsl)["']""")
CXX_GLOBAL = re.compile(r"__global__[\s\w()]*?\bvoid\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(\w+)\s*\(")
SRC_EXT = (".py", ".cu", ".cuh", ".hip", ".cpp", ".cc", ".h", ".hpp")


def build_source_index(roots):
    """function name -> [path:line] for Python defs and __global__ kernels; JIT-decorated defs first."""
    index = collections.defaultdict(list)
    for root in roots:
        for dirpath, dirnames, files in os.walk(os.path.expanduser(root)):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "build", "tests", "test")]
            for fn in files:
                if not fn.endswith(SRC_EXT):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    with open(path, errors="replace") as fh:
                        text = fh.read()
                except OSError:
                    continue
                if fn.endswith(".py"):
                    for m in PY_KERNEL_NAME.finditer(text):
                        index[m.group(1)].insert(0, f"{path}:{text.count(chr(10), 0, m.start()) + 1}")
                for m in (PY_DEF if fn.endswith(".py") else CXX_GLOBAL).finditer(text):
                    line = text.count("\n", 0, m.start()) + 1
                    before = text[max(0, m.start() - 300):m.start()]
                    jit = fn.endswith(".py") and re.search(r"@\w*\.?(jit|kernel|autotune)", before) is not None
                    index[m.group(1)].insert(0 if jit or not fn.endswith(".py") else len(index[m.group(1)]),
                                             f"{path}:{line}")
    return index


def kernel_base_name(pretty):
    n = re.sub(r"^void\s+", "", pretty)
    n = re.split(r"[<(]", n, 1)[0]
    # ROCm traces name kernels by their code-object descriptor symbol, "<name>.kd".
    return re.sub(r"\.kd$", "", n.split("::")[-1].strip())


def find_definition(pretty, index):
    if not index:
        return ""
    base = kernel_base_name(pretty)
    if base.startswith("triton_"):  # torch.compile/inductor kernel: lives in the inductor cache
        return "<inductor generated>"
    parts = base.split("_")
    # Triton appends constexpr specializations (e.g. _BLOCK_SIZE_M_64_...): trim tokens until a def matches.
    for k in range(len(parts), 0, -1):
        cand = "_".join(parts[:k])
        if len(cand) < 6:
            break
        if cand in index:
            where = sorted(set(index[cand]), key=index[cand].index)
            return short_path(where[0]) + (f" (+{len(where) - 1} other defs)" if len(where) > 1 else "")
    return ""


def classify(name, jit_names):
    name = re.sub(r"\.kd$", "", name)
    base = re.split(r"[<(\s]", name.replace("void ", "", 1), 1)[0]
    if base in jit_names:
        return jit_names[base]
    for backend, rx in BACKEND_RULES:
        if rx.search(name):
            return backend
    # Unmangled, template-free, namespace-free names are almost always Triton kernels.
    if re.fullmatch(r"_?[A-Za-z][A-Za-z0-9_]*", name):
        return "triton?"
    return "other"


def demangle(names):
    names = list(names)
    # llvm-cxxfilt first: binutils c++filt here can't demangle DF16b (std::bfloat16_t).
    cxxfilt = shutil.which("llvm-cxxfilt") or shutil.which("/opt/rocm/llvm/bin/llvm-cxxfilt") or \
        shutil.which("c++filt")
    if not cxxfilt or not any(n.startswith("_Z") for n in names):
        return {n: n for n in names}
    out = subprocess.run([cxxfilt], input="\n".join(names), capture_output=True, text=True).stdout
    return dict(zip(names, out.splitlines())) if out else {n: n for n in names}


def open_any(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def load_trace_events(path):
    try:
        with open_any(path) as fh:
            return json.load(fh)["traceEvents"]
    except (EOFError, OSError, ValueError) as err:
        print(f"# {path}: {err!r}; salvaging complete events from truncated trace", file=sys.stderr)
    # Truncated export (e.g. server killed mid-write): inflate what's there, ignoring the CRC,
    # cut after the last complete top-level event and close the array.
    if path.endswith(".gz"):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        chunks = []
        with open(path, "rb") as fh:
            while block := fh.read(1 << 24):
                try:
                    chunks.append(d.decompress(block))
                except zlib.error:
                    break
        text = b"".join(chunks).decode("utf-8", "replace")
    else:
        with open(path) as fh:
            text = fh.read()
    start = text.index('"traceEvents"')
    cut = text.rfind("\n  },", start)
    if cut < 0:
        return []
    return json.loads(text[text.index("[", start):cut + 4] + "]")


# --------------------------------------------------------------------------- torch traces
USER_FRAME = re.compile(r"(sglang|aiter|flydsl|triton_kernels|tlx)/", re.I)
LIB_FRAME = re.compile(r"^<built-in|^torch/|/torch/|^triton/|/triton/|^threading\.py|^runpy\.py|^contextlib\.py")


# Model/layer code that owns a launch, as opposed to generic wrappers (aiter/jit/core.py, custom-op glue).
SITE_FRAME = re.compile(r"sglang/srt/(models|layers)/|sglang/kernels/")


def short_path(frame):
    return re.sub(r"^.*?/(sglang-muse/python/sglang|aiter/aiter|aiter/csrc|site-packages/flydsl)/",
                  lambda m: m.group(1).split("/")[-1] + "/" if "csrc" not in m.group(1) else "aiter/csrc/", frame)


def launch_site(pyframes):
    """'innermost sglang/aiter frame  <  owning model/layer frame' for an innermost-first stack."""
    inner = next((f for f in pyframes if USER_FRAME.search(f)), "") or \
        next((f for f in pyframes if not LIB_FRAME.search(f)), "")
    site = next((f for f in pyframes if SITE_FRAME.search(f)), "")
    if site and inner and site != inner:
        return f"{short_path(inner)}  <  {short_path(site)}"
    return short_path(site or inner)


def parse_torch_trace(path, launches_only=False):
    """Kernel rows from a torch trace. launches_only: emit one row per kernel *launch call* instead
    (name from args.kernel, no GPU time) -- CUDA-graph capture traces have launches but no kernel
    events, since captured kernels don't execute."""
    events = load_trace_events(path)

    kernels, launches = [], {}
    per_thread = collections.defaultdict(list)
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(e)
        elif cat in ("cpu_op", "python_function", "user_annotation") or "runtime" in cat or "driver" in cat:
            per_thread[(e["pid"], e["tid"])].append(e)

    # Sweep each CPU thread with an interval stack so every launch API call learns its
    # innermost enclosing aten op and innermost sglang/aiter Python frame.
    for evs in per_thread.values():
        evs.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
        stack = []
        for e in evs:
            while stack and stack[-1]["ts"] + stack[-1].get("dur", 0) <= e["ts"]:
                stack.pop()
            cat = e.get("cat", "")
            if "runtime" in cat or "driver" in cat:
                corr = e.get("args", {}).get("correlation")
                if corr is None:
                    continue
                op = next((s["name"] for s in reversed(stack) if s["cat"] == "cpu_op"), "")
                pyframes = [s["name"] for s in reversed(stack) if s["cat"] == "python_function"]
                frame = launch_site(pyframes)
                ann = next((s["name"] for s in reversed(stack) if s["cat"] == "user_annotation"), "")
                launches[corr] = (e["name"], op, frame, ann, e.get("args", {}).get("kernel"))
            else:
                stack.append(e)

    if launches_only:
        return [{"name": kname, "dur": 0.0, "op": op, "frame": frame, "annotation": ann,
                 "grid": "", "block": ""}
                for _, op, frame, ann, kname in launches.values() if kname]

    rows = []
    for k in kernels:
        args = k.get("args", {})
        api, op, frame, ann, _ = launches.get(args.get("correlation"), ("", "", "", "", None))
        graph = "Graph" in api
        if graph:
            op, frame = "", ""
        rows.append({
            "graph": graph,
            "name": k["name"] if k["cat"] == "kernel" else f'[{k["cat"]}] {k["name"]}',
            "dur": float(k.get("dur", 0)),
            "op": op, "frame": frame, "annotation": ann,
            "grid": str(args.get("grid", "")), "block": str(args.get("block", "")),
        })
    return rows


# --------------------------------------------------------------------------- rocprofv3 CSV
def parse_rocprof_csv(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            g = {k.lower(): v for k, v in r.items()}
            dur = (int(g["end_timestamp"]) - int(g["start_timestamp"])) / 1000.0  # ns -> us
            rows.append({
                "name": g.get("kernel_name", "?"), "dur": dur, "op": "", "frame": "", "annotation": "",
                "grid": "x".join(g.get(f"grid_size_{a}", "") for a in "xyz"),
                "block": "x".join(g.get(f"workgroup_size_{a}", "") for a in "xyz"),
                "vgpr": g.get("arch_vgpr_count", g.get("vgpr_count", "")),
                "agpr": g.get("accum_vgpr_count", ""),
                "lds": g.get("lds_block_size", g.get("group_segment_size", "")),
                "scratch": g.get("scratch_size", g.get("private_segment_size", "")),
                "device": g.get("agent_id", g.get("gpu_id", "")),
            })
    return rows


# --------------------------------------------------------------------------- report
def find_inputs(paths, rank):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "*kernel_trace.csv"), recursive=True)
            files += [f for f in glob.glob(os.path.join(p, "**", "*.json*"), recursive=True)
                      if re.search(r"\.json(\.gz)?$", f) and "config" not in os.path.basename(f)]
        else:
            files.append(p)
    if rank is not None:
        torch_files = [f for f in files if not f.endswith(".csv")]
        ranked = [f for f in torch_files if re.search(rf"(TP|rank)[-_]?{rank}\b", f)]
        if ranked:
            files = ranked + [f for f in files if f.endswith(".csv")]
    return sorted(set(files))


def summarize(rows, jit_names, src_index=None):
    agg = {}
    for r in rows:
        a = agg.setdefault(r["name"], {"calls": 0, "graph_calls": 0, "dur": 0.0, "ops": collections.Counter(),
                                       "frames": collections.Counter(), "shapes": collections.Counter(),
                                       "res": ""})
        a["calls"] += 1
        a["graph_calls"] += r.get("graph", False)
        a["dur"] += r["dur"]
        if r["op"]:
            a["ops"][r["op"]] += 1
        if r["frame"]:
            a["frames"][r["frame"]] += 1
        a["shapes"][f'g={r["grid"]} b={r["block"]}'] += 1
        if r.get("vgpr"):
            a["res"] = f'vgpr={r["vgpr"]} agpr={r.get("agpr", "")} lds={r["lds"]} scratch={r["scratch"]}'
    pretty = demangle(agg)
    total = sum(a["dur"] for a in agg.values()) or 1.0
    out = []
    for name, a in sorted(agg.items(), key=lambda kv: -kv[1]["dur"]):
        out.append({
            "backend": classify(pretty[name], jit_names),
            "kernel": pretty[name],
            "calls": a["calls"],
            "graph_calls": a["graph_calls"],
            "total_ms": a["dur"] / 1000.0,
            "pct": 100.0 * a["dur"] / total,
            "avg_us": a["dur"] / a["calls"],
            "launched_by_op": a["ops"].most_common(1)[0][0] if a["ops"] else "",
            "python_frame": a["frames"].most_common(1)[0][0] if a["frames"] else "",
            "top_launch_cfg": a["shapes"].most_common(1)[0][0],
            "resources": a["res"],
            "defined_at": find_definition(pretty[name], src_index),
        })
    return out, total


def attribute_from_capture(rows, capture_files):
    sites = collections.defaultdict(collections.Counter)
    for f in capture_files:
        print(f"# attribution from {f}", file=sys.stderr)
        for r in parse_torch_trace(f, launches_only=True):
            if r["op"] or r["frame"]:
                sites[r["name"]][(r["op"], r["frame"])] += 1
    filled = 0
    for r in rows:
        if not r["op"] and not r["frame"] and r["name"] in sites:
            op, frame = sites[r["name"]].most_common(1)[0][0]
            r["op"], r["frame"] = op, frame and frame + " [capture]"
            filled += 1
    print(f"# attributed {filled} launches from {len(capture_files)} capture traces", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="torch trace(s), rocprofv3 *kernel_trace.csv, or dirs")
    ap.add_argument("--rank", type=int, default=0, help="TP rank file to use from a trace dir (-1 = all)")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--width", type=int, default=90, help="truncate kernel names in the console table")
    ap.add_argument("--csv", help="write the full inventory here")
    # sglang points TRITON_CACHE_DIR at ~/.cache/sglang/triton for the server processes.
    ap.add_argument("--triton-cache", action="append",
                    default=[os.environ.get("TRITON_CACHE_DIR", "~/.triton/cache"), "~/.cache/sglang/triton"])
    ap.add_argument("--flydsl-cache", action="append", default=["~/.flydsl/cache"])
    bundle = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--source-root", action="append", default=None,
                    help="source trees searched for kernel definitions (default: bundle's sglang-muse, aiter, flydsl)")
    ap.add_argument("--attribute-from", nargs="+", default=[],
                    help="graph-capture trace(s)/dir used to fill in launch sites of graph-replayed kernels")
    args = ap.parse_args()

    files = find_inputs(args.inputs, None if args.rank < 0 else args.rank)
    if not files:
        sys.exit("no trace files found")
    rows = []
    for f in files:
        print(f"# reading {f}", file=sys.stderr)
        rows += parse_rocprof_csv(f) if f.endswith(".csv") else parse_torch_trace(f)
    if not rows:
        sys.exit("no GPU kernel events found (torch writes GPU events last, so a truncated trace "
                 "loses all of them -- re-capture and let the export finish)")

    if args.attribute_from:
        attribute_from_capture(rows, find_inputs(args.attribute_from, None if args.rank < 0 else args.rank))

    roots = args.source_root
    if roots is None:
        roots = [os.path.join(bundle, "sglang-muse/python/sglang"), os.path.join(bundle, "aiter/aiter"),
                 os.path.join(bundle, "aiter/csrc")]
        roots += glob.glob(os.path.join(bundle, "sglang-rocm-venv/lib64/python3*/site-packages/flydsl"))
    src_index = build_source_index([r for r in roots if os.path.isdir(r)])
    jit_names = load_jit_names(args.triton_cache, args.flydsl_cache)
    # Kernels defined in SGLang's vendored fbtriton TLX ops (sglang/kernels/tlx_ops) run through uTLX.
    # Its collectives (SGLANG_USE_TLX_ALLREDUCE, SGLANG_USE_TLX_SP_COLLECTIVES) are "tlx-comm": TLX code, but
    # their time is mostly waiting for the slowest rank, like any all-reduce.
    for fn, where in src_index.items():
        if any("/tlx_ops/" in w for w in where):
            tlx_comm = any("/tlx_ops/kernels/allreduce/" in w or "/tlx_ops/kernels/collectives/" in w for w in where)
            jit_names[fn] = "tlx-comm" if tlx_comm else "tlx"
    inv, total_us = summarize(rows, jit_names, src_index)

    by_backend = collections.defaultdict(lambda: [0, 0.0])
    for r in inv:
        by_backend[r["backend"]][0] += 1
        by_backend[r["backend"]][1] += r["pct"]
    print(f"\n{len(inv)} distinct kernels, {sum(r['calls'] for r in inv)} launches, "
          f"{total_us / 1000:.1f} ms GPU time\n")
    print(f"{'backend':<16}{'kernels':>8}{'%time':>8}")
    for b, (n, p) in sorted(by_backend.items(), key=lambda kv: -kv[1][1]):
        print(f"{b:<16}{n:>8}{p:>7.1f}%")

    print(f"\n{'%time':>6} {'total_ms':>9} {'calls':>7} {'avg_us':>8}  {'backend':<15} kernel  <-  launched by")
    for r in inv[:args.top]:
        name = r["kernel"] if len(r["kernel"]) <= args.width else r["kernel"][:args.width - 3] + "..."
        src = r["python_frame"] or r["launched_by_op"] or ("<hip graph replay only>" if r["graph_calls"] else "")
        if r["defined_at"]:
            src = f"{src}  @ {r['defined_at']}" if src else f"@ {r['defined_at']}"
        print(f"{r['pct']:>5.1f}% {r['total_ms']:>9.2f} {r['calls']:>7} {r['avg_us']:>8.1f}  "
              f"{r['backend']:<15} {name}" + (f"  <-  {src}" if src else ""))

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(inv[0].keys()))
            w.writeheader()
            w.writerows(inv)
        print(f"\nwrote {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
