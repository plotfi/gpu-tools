import gzip, json, glob, sys
run=sys.argv[1]
K={}
for tp in range(8):
    f=sorted(glob.glob(f"shahnameh_full_run{run}/*TP-{tp}-*.trace.json.gz"))[0]
    ev=json.load(gzip.open(f))["traceEvents"]
    K[tp]=[(e["ts"],e["dur"],e["name"][:22]) for e in ev if e.get("ph")=="X" and e.get("cat")=="kernel" and e["dur"]>20000]
    del ev
allst=sorted((d,ts,tp,n) for tp in K for ts,d,n in K[tp])[::-1]
done=[]
for d,ts,tp,n in allst:
    if any(abs(ts-t)<5e6 for t in done): continue
    done.append(ts)
    row=[]
    for r in range(8):
        hits=[(n2,round(d2/1e3)) for t2,d2,n2 in K[r] if t2<ts+d and t2+d2>ts]
        row.append(f"TP{r}:{'+'.join(f'{x[0][9:17] if x[0].startswith(chr(95)+chr(90)) else x[0][:8]}{x[1]}' for x in hits) or '-'}")
    print(f"{d/1e3:7.0f}ms  "+"  ".join(row))
    if len(done)>=8: break
