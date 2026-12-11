"""Review item 3: TLX fallbacks only on a missing TLX, not on a broken SGLang import. Arg: 'utlx' or 'stale'."""
import sys
import torch  # noqa: F401  (before triton / uTLX)

mode = sys.argv[1]
if mode == "stale":
    # A stale SGLang module path inside the TLX import chain (what sglang.kernels.tlx_ops became after #52743).
    sys.modules["sglang.kernels.ops.gemm.tlx_mm"] = None
    sys.modules["sglang.kernels.ops.attention.tlx_paged_attn_decode"] = None
    from sglang.kernels.ops.gemm import splitk_tile
    from sglang.kernels.ops.attention import muse_verify_tlx
    for name, fn in (("splitk_tile.tlx_available", splitk_tile.tlx_available), ("muse_verify_tlx.available", muse_verify_tlx.available)):
        try:
            print(name, "->", fn(), "(SILENT FALLBACK)")
        except ImportError as e:
            print(name, "-> raises", type(e).__name__, e)
    for mod in ("sglang.kernels.ops.attention.qkv_proj_qk_norm_rope_cache_fused", "sglang.kernels.ops.moe.joint_router_pooler_topk_fused", "sglang.srt.layers.attention.aiter_backend"):
        try:
            __import__(mod)
            print(mod, "-> imported (SILENT FALLBACK)")
        except ImportError as e:
            print(mod, "-> raises", type(e).__name__, e)
else:
    from sglang.kernels.ops.gemm import splitk_tile
    from sglang.kernels.ops.attention import muse_verify_tlx, qkv_proj_qk_norm_rope_cache_fused as q
    from sglang.kernels.ops.moe import joint_router_pooler_topk_fused as j
    from sglang.srt.layers.attention import aiter_backend as ab
    print("tlx_available", splitk_tile.tlx_available(), "| verify available", muse_verify_tlx.available(),
          "| qkv loop", q.tlx_splitk_partial is not None, "| joint loop", j.tlx_splitk_partial is not None,
          "| extend", ab.muse_extend_tlx is not None)
