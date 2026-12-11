"""TEMPORARY debug (not for commit): compare each fused split-K call against the two-launch reference (eager only)."""
import logging
import os

import torch

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_DEBUG_SPLITK_SHADOW") == "1"
_stats = {"qkv": [0, 0], "joint": [0, 0]}


def _same(a, b):
    if a is None or b is None:
        return a is b
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.element_size() == 1:
        return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    return torch.equal(a, b)


def _report(site, ok, desc):
    s = _stats[site]
    s[0] += 1
    if not ok:
        s[1] += 1
        logger.warning("SPLITK SHADOW MISMATCH %s #%d: %s", site, s[1], desc)
    if s[0] % 2000 == 0:
        logger.warning("SPLITK SHADOW %s: %d calls, %d mismatches", site, s[0], s[1])


def check_qkv(fused_fn, ref_fn, args, kwargs):
    x, weight, positions, cos_sin, cache_k, cache_v, locations, mapping = args[:8]
    if torch.cuda.is_current_stream_capturing():
        return fused_fn(*args, **kwargs)
    ref = ref_fn(*args, **kwargs)
    slots = locations.clone()
    if mapping is not None:
        slots = torch.where(slots >= 0, mapping[slots.clamp(min=0)], slots)
    valid = slots >= 0
    rk = cache_k[slots[valid]].clone()
    rv = cache_v[slots[valid]].clone()
    got = fused_fn(*args, **kwargs)
    ok = all(_same(r, o) for r, o in zip(ref, got)) and _same(rk, cache_k[slots[valid]]) and _same(rv, cache_v[slots[valid]])
    _report("qkv", ok, f"M={x.shape[0]} N={weight.shape[0]} heads={kwargs.get('num_heads')}/{kwargs.get('num_kv_heads')} "
            f"map={mapping is not None} stream={torch.cuda.current_stream().cuda_stream}")
    return got


def check_joint(fused_fn, ref_fn, x, packed, bias, norm, multiplier, scale, eps, quant_out):
    if torch.cuda.is_current_stream_capturing():
        return fused_fn(x, packed, bias, norm, multiplier, scale, eps, quant_out)
    rq = None if quant_out is None else (torch.empty_like(quant_out[0]), torch.empty_like(quant_out[1]))
    ref = ref_fn(x, packed, bias, norm, multiplier, scale, eps, rq)
    got = fused_fn(x, packed, bias, norm, multiplier, scale, eps, quant_out)
    ok = all(_same(r, o) for r, o in zip(ref, got))
    if quant_out is not None:
        ok = ok and _same(rq[0], quant_out[0]) and _same(rq[1], quant_out[1])
    _report("joint", ok, f"M={x.shape[0]} quant={quant_out is not None} mult={multiplier} scale={scale}")
    return got
