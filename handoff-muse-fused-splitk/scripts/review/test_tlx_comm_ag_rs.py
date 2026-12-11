"""ops/communication/tlx all_gather / reduce_scatter / all_to_all vs RCCL, world 4."""
import os, torch, torch.distributed as dist, torch.multiprocessing as mp
from datetime import timedelta

def worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank), timeout=timedelta(minutes=3))
    from sglang.kernels.ops.communication import tlx as tc
    ws = tc.make_workspace(16 << 19, dist.group.WORLD)
    g = torch.Generator(device="cuda").manual_seed(rank)
    ok = True
    x = ws.input(world * 256 * 512, dtype=torch.bfloat16).view(world * 256, 512)
    x.copy_(torch.randn(world * 256, 512, generator=g, device="cuda").bfloat16())
    # reduce_scatter (fp32 sum: compare with tolerance against RCCL)
    out = torch.empty(256, 512, dtype=torch.bfloat16, device="cuda")
    tc.reduce_scatter(x, ws, out)
    want = torch.empty_like(out); dist.reduce_scatter_tensor(want, x.float().contiguous().bfloat16())
    ref = torch.empty(256, 512, dtype=torch.float32, device="cuda"); dist.reduce_scatter_tensor(ref, x.float().contiguous())
    ok &= (out.float() - ref).abs().max().item() <= 2**-6 * ref.abs().max().item()
    # all_gather (exact)
    shard = x[:256]
    out = torch.empty(world * 256, 512, dtype=torch.bfloat16, device="cuda")
    tc.all_gather(shard, ws, out)
    want = torch.empty_like(out); dist.all_gather_into_tensor(want, shard.contiguous())
    ok &= torch.equal(out, want)
    # all_to_all (exact)
    a = x.view(world, 256, 512)
    out = torch.empty_like(a)
    tc.all_to_all(a, ws, out)
    want = torch.empty_like(a); dist.all_to_all_single(want, a.contiguous())
    ok &= torch.equal(out, want)
    torch.cuda.synchronize(); dist.barrier()
    print(f"rank {rank}: {'OK' if ok else 'MISMATCH'}", flush=True)
    ws.close(); dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__":
    mp.start_processes(worker, args=(4, 29583), nprocs=4, start_method="spawn")
