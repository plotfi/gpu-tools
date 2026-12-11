"""muse_verify_tlx (vendored tlx.ops paged decode, now ops/attention/tlx_paged_attn_decode.py) vs an fp32 reference."""
import torch

from sglang.kernels.ops.attention import muse_verify_tlx as mv

QL, GQA, D, PAGE = 8, 8, 64, 16


def case(ctxs, kvh=2, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    bs = len(ctxs)
    maxp = max((c + PAGE - 1) // PAGE for c in ctxs)
    npages = bs * maxp + 3
    k = (torch.randn(npages, PAGE, kvh, D, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    v = (torch.randn(npages, PAGE, kvh, D, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    perm = torch.randperm(npages, device="cuda", generator=g)[: bs * maxp].view(bs, maxp).to(torch.int32)
    q = torch.randn(bs * QL, kvh * GQA, D, device="cuda", generator=g).to(torch.bfloat16)
    seqused = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    kd = torch.tensor([0.7], device="cuda")
    vd = torch.tensor([1.3], device="cuda")
    scale = D**-0.5
    assert mv.available() and mv.applies(q, k, v, perm)
    out = torch.empty_like(q)
    mv.muse_verify_tlx(q, k, v, out, seqused, perm, scale, kd, vd)
    ref = torch.empty(out.shape, dtype=torch.float32, device="cuda")
    for b, c in enumerate(ctxs):
        pages = perm[b, : (c + PAGE - 1) // PAGE].long()
        kk = k[pages].float().reshape(-1, kvh, D)[:c] * kd
        vv = v[pages].float().reshape(-1, kvh, D)[:c] * vd
        qq = q[b * QL : (b + 1) * QL].float().view(QL, kvh, GQA, D)
        s = torch.einsum("qhgd,khd->hgqk", qq, kk) * scale
        pos = torch.arange(c, device="cuda")
        limit = c - QL + torch.arange(QL, device="cuda")
        s = s.masked_fill(pos[None, :] > limit[:, None], float("-inf"))
        o = torch.einsum("hgqk,khd->qhgd", s.softmax(-1), vv)
        ref[b * QL : (b + 1) * QL] = o.reshape(QL, kvh * GQA, D)
    err = ((out.float() - ref).norm() / ref.norm()).item()
    ok = err < 1e-2 and not out.isnan().any().item()
    print(f"ctxs={ctxs}: relL2 vs fp32 {err:.2e} {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    results = [case([300]), case([4096, 77, 1000], seed=1), case([32768, 8, 20000, 513], seed=2)]
    print("PASS" if all(results) else "FAIL")
