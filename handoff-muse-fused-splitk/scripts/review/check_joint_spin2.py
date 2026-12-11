import re, sys, torch, triton
from sglang.kernels.ops.moe import joint_router_pooler_topk_fused as J
print("triton", triton.__version__, "| TLX:", J.tlx_splitk_partial is not None)
m = 8
x = torch.randn(m, 8192, device="cuda", dtype=torch.bfloat16)
packed = (torch.randn(4608, 8192, device="cuda") * 0.02).to(torch.bfloat16)
J.joint_router_pooler_topk_fused(x, packed, torch.randn(256, device="cuda") * 0.1, torch.randn(4096, device="cuda").to(torch.bfloat16), 1.7, 2.5, 1e-6, None, use_tlx=False)
torch.cuda.synchronize()
for dev in J._joint_fused_kernel.device_caches.values():
    for c in dev[0].values():
        lines = c.asm["ttgir"].splitlines()
        for i, l in enumerate(lines):
            if "scf.while" in l:
                body = lines[i:i + 8]
                print("---- scf.while")
                for b in body:
                    if any(t in b for t in ("load", "while", "condition", "cmpi")):
                        print("   ", re.sub(r"\s+", " ", b.strip())[:170])
