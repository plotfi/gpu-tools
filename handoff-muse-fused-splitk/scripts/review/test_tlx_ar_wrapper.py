"""srt TlxAllReduce (now on ops/communication/tlx.all_reduce) vs an fp32 rank-order sum, eager and under graph replay."""
import os, socket, torch, torch.distributed as dist, torch.multiprocessing as mp

def worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), SGLANG_USE_TLX_ALLREDUCE="1")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from sglang.srt.distributed.device_communicators.tlx_all_reduce import maybe_create_tlx_all_reduce
    comm = maybe_create_tlx_all_reduce(dist.group.WORLD, torch.device("cuda", rank), world)
    assert comm is not None
    ok = True
    for t, h in [(1, 4096), (8, 4096), (8, 8192)]:
        xs = torch.randn(world, t, h, generator=torch.Generator(device="cuda").manual_seed(t * h), device="cuda").bfloat16()
        ref = xs[0].float()
        for p in range(1, world):
            ref = ref + xs[p].float()
        ref = ref.bfloat16()
        x = xs[rank].clone()
        assert comm.should_all_reduce(x)
        ok &= torch.equal(comm.all_reduce(x), ref)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            comm.all_reduce(x); torch.cuda.synchronize(); dist.barrier()
            with torch.cuda.graph(g, stream=s):
                y = comm.all_reduce(x)
        for _ in range(5):
            x.copy_(xs[rank]); g.replay()
        torch.cuda.synchronize()
        ok &= torch.equal(y, ref)
    assert not comm.should_all_reduce(torch.empty(1 << 20, dtype=torch.bfloat16, device="cuda"))
    dist.barrier()
    print(f"rank {rank}: {'OK' if ok else 'FAIL'}", flush=True)
    dist.barrier()

if __name__ == "__main__":
    s = socket.socket(); s.bind(("", 0)); port = s.getsockname()[1]; s.close()
    world = torch.cuda.device_count()
    mp.spawn(worker, args=(world, port), nprocs=world)
