"""Check the FlyDSL Muse MoE kernel (MUSE_MOE_BACKEND=flydsl) against the Triton backend on one GPU.

Run from outside the checkouts: cd /tmp && HIP_VISIBLE_DEVICES=0 python <bundle>/test_muse_moe_flydsl.py
"""

import torch
from sglang.srt.rocm_muse_spark.muse_moe_flydsl import muse_moe_flydsl
from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

torch.manual_seed(0)
dev = "cuda"
E, K, I, H, topk = 16, 1024, 512, 1024, 4
w13 = (torch.randn(E, 2 * I, K, device=dev) * 0.02).bfloat16()
w2 = (torch.randn(E, H, I, device=dev) * 0.02).bfloat16()
g = torch.randn(H, device=dev).bfloat16() * 0.1
for M in (1, 4, 37, 256, 2048):
    x = torch.randn(M, K, device=dev).bfloat16()
    ids = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(M)]).int()
    sc = torch.rand(M, topk, device=dev)
    a = muse_moe_flydsl(x, sc, ids, w13, w2, 0, g, post_norm_gain=1.0)
    b = muse_moe_triton(x, sc, ids, w13, w2, 0, g, post_norm_gain=1.0)
    torch.cuda.synchronize()
    err = (a.float() - b.float()).abs().max().item() / b.float().abs().max().item()
    print(
        f"M={M:5d} rel max err flydsl vs triton = {err:.2e}",
        "OK" if err < 2e-2 else "MISMATCH",
    )
