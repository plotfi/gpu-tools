"""Is the TLX one-stage all-reduce's barrier spin loop in the compiled kernel? Fresh process, empty Triton cache.
Arg --tlx imports triton.language.extra.tlx first (as a server with other TLX flags on would)."""
import os, socket, sys, torch, torch.distributed as dist, torch.multiprocessing as mp

def worker(rank, world, port, imp):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), SGLANG_USE_TLX_ALLREDUCE="1")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    if imp:
        import triton.language.extra.tlx  # noqa: F401
    from sglang.srt.distributed.device_communicators.tlx_all_reduce import maybe_create_tlx_all_reduce
    from sglang.kernels.ops.communication import tlx_allreduce as K
    comm = maybe_create_tlx_all_reduce(dist.group.WORLD, torch.device("cuda", rank), world)
    wrong = 0
    for i in range(40):
        xs = torch.randn(world, 8, 4096, generator=torch.Generator(device="cuda").manual_seed(i), device="cuda").bfloat16()
        ref = xs[0].float()
        for p in range(1, world):
            ref = ref + xs[p].float()
        wrong += not torch.equal(comm.all_reduce(xs[rank].clone()), ref.bfloat16())
    torch.cuda.synchronize()
    if rank == 0:
        ttgir = [c for d in K._one_stage_kernel.device_caches.values() for c in d[0].values()][0].asm["ttgir"]
        print(f"tlx imported: {'triton.language.extra.tlx' in sys.modules} | barrier loop in TTGIR: "
              f"{'scf.while' in ttgir and 'isVolatile = true' in ttgir}", flush=True)
    dist.barrier()
    print(f"rank {rank}: {wrong}/40 wrong", flush=True)
    dist.barrier()

if __name__ == "__main__":
    s = socket.socket(); s.bind(("", 0)); port = s.getsockname()[1]; s.close()
    mp.spawn(worker, args=(torch.cuda.device_count(), port, "--tlx" in sys.argv), nprocs=torch.cuda.device_count())
