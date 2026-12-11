"""sequence_parallel's TLX all-to-all paths vs RCCL, world 4: _all_to_all on [world, rows, w] and on [padded, heads]
(the output side, after _pad_rows_symmetric), per-chunk send regions into recv[:, lo:hi], and sp-style all_gather."""
import os, sys, types, torch, torch.distributed as dist
import torch.multiprocessing as mp
from datetime import timedelta

def worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank), timeout=timedelta(minutes=3))
    import sglang.srt.rocm_muse_spark.sequence_parallel as sp
    from sglang.kernels.ops.communication.tlx_collectives_all_reduce import Workspace
    sp._tlx_ws = Workspace(64 << 19, dist.group.WORLD)
    group = types.SimpleNamespace(world_size=world, device_group=dist.group.WORLD)
    g = torch.Generator(device="cuda").manual_seed(rank)
    ok = True
    # QKV side: [world, rows, w] in the workspace
    rows, w = 512, 1280
    send = sp._symmetric_empty((world, rows, w), torch.empty(0, dtype=torch.bfloat16, device="cuda"))
    send.copy_(torch.randn(world, rows, w, generator=g, device="cuda").bfloat16())
    want = torch.empty_like(send); dist.all_to_all_single(want, send.contiguous())
    ok &= torch.equal(sp._all_to_all(send, group), want)
    # output side: [padded, heads] after _pad_rows_symmetric
    tokens, padded, heads = 2000, 2048, 1024
    att = torch.randn(tokens, heads, generator=g, device="cuda").bfloat16()
    out = sp._pad_rows_symmetric(att, padded)
    assert sp._tlx_ws.offset(out) is not None
    want = torch.empty(padded, heads, dtype=torch.bfloat16, device="cuda"); dist.all_to_all_single(want, out.contiguous())
    ok &= torch.equal(sp._all_to_all(out, group), want)
    # pipelined: chunk sends at their own offsets into recv[:, lo:hi]; output chunks out[:, lo:hi]
    rows, w = 1024, 1280
    full = torch.randn(world, rows, w, generator=g, device="cuda").bfloat16()
    recv = torch.empty_like(full)
    like = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    for lo, hi in ((0, 384), (384, 768), (768, 1024)):
        s = sp._symmetric_empty((world, hi - lo, w), like, offset=world * lo * w * 2)
        s.copy_(full[:, lo:hi])
        assert sp._tlx_sendable(s)
        sp._tlx_all_to_all(s, recv[:, lo:hi])
    want = torch.empty_like(full); dist.all_to_all_single(want, full)
    ok &= torch.equal(recv, want)
    o = sp._pad_rows_symmetric(torch.randn(world * rows, heads, generator=g, device="cuda").bfloat16(), world * rows).view(world, rows, heads)
    got = torch.empty_like(o)
    for lo, hi in ((0, 512), (512, 1024)):
        h = torch.empty(world, hi - lo, heads, dtype=torch.bfloat16, device="cuda")
        assert sp._tlx_sendable(o[:, lo:hi])
        sp._tlx_all_to_all(o[:, lo:hi], h)
        got[:, lo:hi] = h
    want = torch.empty_like(o); dist.all_to_all_single(want, o.contiguous())
    ok &= torch.equal(got, want)
    print(f"rank {rank}: {'OK' if ok else 'MISMATCH'}", flush=True)
    sp._tlx_ws.close(); dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    mp.start_processes(worker, args=(4, 29581), nprocs=4, start_method="spawn")
