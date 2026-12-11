import gzip, json, glob, sys
WIN=None
res={}
for tp in range(8):
    f=sorted(glob.glob(f"shahnameh_full_run2/*TP-{tp}-*.trace.json.gz"))[0]
    ev=json.load(gzip.open(f))["traceEvents"]
    k=sorted((e for e in ev if e.get("ph")=="X" and e.get("cat")=="kernel"), key=lambda e:e["ts"])
    if WIN is None:
        big=max(k,key=lambda e:e["dur"]); WIN=(big["ts"], big["ts"]+big["dur"]); print("window", WIN, big["dur"]/1e3,"ms on TP",tp)
    # biggest idle gap overlapping window
    best=(0,None,None)
    for a,b in zip(k,k[1:]):
        g=b["ts"]-(a["ts"]+a["dur"])
        if g>best[0] and a["ts"]+a["dur"]<WIN[1] and b["ts"]>WIN[0]: best=(g,a,b)
    inwin=[e for e in k if e["ts"]<WIN[1] and e["ts"]+e["dur"]>WIN[0] and e["dur"]>50000]
    print(f"TP{tp}: biggest gap {best[0]/1e3:.1f}ms after {best[1]['name'][:30] if best[1] else None} before {best[2]['name'][:30] if best[2] else None}; long kernels in window: {[(e['name'][:24], round(e['dur']/1e3)) for e in inwin]}")
    if best[0]>100000:
        g0=best[1]["ts"]+best[1]["dur"]; g1=best[2]["ts"]
        cpu=[e for e in ev if e.get("ph")=="X" and e.get("cat")!="kernel" and e["ts"]<g1 and e["ts"]+e.get("dur",0)>g0 and e.get("dur",0)>0.3*(g1-g0)]
        cpu.sort(key=lambda e:-e["dur"])
        for e in cpu[:25]: print(f'    {e.get("cat"):18} {e["dur"]/1e3:9.1f}ms {e["name"][:150]}')
    del ev,k
