import sys, torch, triton, triton.language as tl
if "--tlx" in sys.argv:
    import triton.language.extra.tlx  # noqa: F401

@triton.jit
def _spin_probe(flags, out, NGPUS: tl.constexpr):
    lanes = tl.arange(0, NGPUS)
    while tl.min(tl.load(flags + lanes, cache_modifier=".cv", volatile=True), axis=0) < 1:
        pass
    tl.store(out + lanes, lanes)

f = torch.zeros(8, dtype=torch.int32, device="cuda")
k = _spin_probe.warmup(f, f, NGPUS=8, grid=(1,))
ttgir = k.asm["ttgir"]
kept = "scf.while" in ttgir and "isVolatile = true" in ttgir
print("triton", triton.__version__, "| spin loop kept:", kept)
print(ttgir[:3000]) if "-v" in sys.argv else None
for l in ttgir.splitlines():
    if "load" in l or "while" in l:
        print("   ", " ".join(l.split())[:150])
