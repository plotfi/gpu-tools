"""Per-dispatch mean of each counter for the 10 (site, rows, loop) configs of pmc_driver.py, from rocprofv3 passes."""
import collections, csv, glob, sys
ORDER = ['qkv m=8 triton', 'qkv m=8 tlx', 'joint m=8 triton', 'joint m=8 tlx', 'qkv m=16 triton', 'qkv m=16 tlx',
         'joint m=16 triton', 'joint m=16 tlx', 'qkv m=32 triton', 'qkv m=32 tlx']
vals = collections.defaultdict(lambda: collections.defaultdict(list))
res = {}
for f in sorted(sum((glob.glob(f"{d}/pass_*/pmc_counter_collection.csv") for d in sys.argv[1:]), [])):
    rows = list(csv.DictReader(open(f)))
    kids = list(dict.fromkeys(r["Kernel_Id"] for r in rows))
    assert len(kids) == len(ORDER), (f, len(kids))
    lab = dict(zip(kids, ORDER))
    for r in rows:
        vals[lab[r["Kernel_Id"]]][r["Counter_Name"]].append(float(r["Counter_Value"]))
        res[lab[r["Kernel_Id"]]] = (r["Grid_Size"], r["Workgroup_Size"], r["VGPR_Count"], r["Accum_VGPR_Count"], r["SGPR_Count"], r["LDS_Block_Size"])
cnames = list(dict.fromkeys(c for v in vals.values() for c in v))
print(f"{'counter':28}" + "".join(f"{o.replace(' m=', '').replace('triton','T').replace('tlx','X'):>12}" for o in ORDER))
print(f"{'grid/wg/vgpr/agpr':28}" + "".join(f"{'/'.join(res[o][:4]):>12}" for o in ORDER))
for c in cnames:
    print(f"{c:28}" + "".join(f"{sum(vals[o][c]) / len(vals[o][c]):12.4g}" for o in ORDER))
