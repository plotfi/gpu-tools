"""Kernels executed on the local AMD GPU (skipped when none is present)."""

import numpy as np
import pytest

from pygcn import Ptr, gcn, kernel
from pygcn.types import f32, u32


def test_vector_add(gpu):
    from portable.vector_add import build_vector_add
    k = build_vector_add(gpu)
    n = 100_001
    a, b = np.random.rand(n).astype(np.float32), np.random.rand(n).astype(np.float32)
    c = np.zeros_like(a)
    k(a, b, c, n, grid=(n + 255) // 256)
    assert np.array_equal(c, a + b)


def test_if_else_and_scalar_loop(gpu):
    @kernel(block=64, target=gpu)
    def k(out: Ptr, n: u32):
        gid = gcn.thread_id() + gcn.workgroup_id() * 64
        v = gcn.vgpr(dtype=u32)
        with gcn.if_((gid & 1) == 0):
            gcn.v_lshlrev_b32(v, 1, gid)
        with gcn.else_():
            gcn.v_mov_b32(v, 7)
        acc = gcn.sgpr(dtype=u32)
        gcn.s_mov_b32(acc, 0)
        with gcn.for_range(0, n) as i:
            acc += i
        v += acc
        gcn.global_store(out, gid * 4, v)

    out = np.zeros(256, np.uint32)
    k(out, 10, grid=4)
    i = np.arange(256)
    assert np.array_equal(out, np.where(i % 2 == 0, 2 * i, 7) + 45)


def test_wave_reduce_lds_and_hidden_args(gpu):
    @kernel(block=256, target=gpu)
    def k(x: Ptr, out: Ptr, nwg: Ptr):
        tid = gcn.thread_id()
        wg = gcn.workgroup_id()
        v = gcn.vgpr(dtype=f32)
        gcn.global_load(v, x, (tid + wg * 256) * 4)
        gcn.wait_vmem()
        gcn.wave_reduce(v, "add")
        waves = 256 // gcn.target().wave_size
        part = gcn.lds_alloc(4 * waves)
        with gcn.if_(gcn.lane_id() == 0):
            a = gcn.vgpr()
            gcn.v_mov_b32(a, gcn.wave_id())
            a <<= 2
            gcn.lds_store(a, v, offset=part.offset)
        gcn.sync_lds()
        with gcn.if_(tid == 0):
            z = gcn.vgpr()
            gcn.v_mov_b32(z, 0)
            s = gcn.vgpr(dtype=f32)
            gcn.v_mov_b32(s, 0)
            p = gcn.vgpr()
            for w in range(waves):
                gcn.lds_load(p, z, offset=part.offset + 4 * w)
                gcn.wait_lds()
                gcn.v_add_f32(s, s, p)
            o = gcn.vgpr()
            gcn.v_mov_b32(o, wg)
            o <<= 2
            gcn.global_store(out, o, s)
            nv = gcn.vgpr()
            gcn.v_mov_b32(nv, gcn.num_workgroups())
            gcn.global_store(nwg, o, nv)

    x = np.random.rand(8 * 256).astype(np.float32)
    out, nwg = np.zeros(8, np.float32), np.zeros(8, np.uint32)
    k(x, out, nwg, grid=8)
    assert np.allclose(out, x.reshape(8, 256).sum(1), rtol=1e-5)
    assert (nwg == 8).all()


def test_readfirstlane_hazard_regression(gpu):
    """Without the hazard pass this returns stale SGPR data on gfx950."""
    def run(hazards):
        @kernel(block=256, target=gpu, hazards=hazards, lint=False)
        def k(y: Ptr):
            lds = gcn.lds_alloc(16)
            w = gcn.vgpr()
            gcn.v_mov_b32(w, gcn.wave_id())
            a = w * 4
            with gcn.if_(gcn.lane_id() == 0):
                gcn.lds_store(a, w)
            gcn.sync_lds()
            with gcn.if_(gcn.thread_id() == 0):
                z = gcn.vgpr()
                gcn.v_mov_b32(z, 0)
                p = gcn.vgpr(4)
                gcn.lds_load(p, z)
                gcn.wait_lds()
                gcn.global_store(y, z, p)
        y = np.zeros(4, np.uint32)
        k(y, grid=1)
        return y
    assert list(run("fix")) == [0, 1, 2, 3]


def test_mfma_layout(gpu):
    if gpu not in ("gfx942", "gfx950", "gfx90a"):
        pytest.skip("MFMA test needs CDNA2+")

    @kernel(block=64, target=gpu)
    def mm(ap: Ptr, bp: Ptr, cp: Ptr):
        lane = gcn.thread_id()
        a, b, acc, c = gcn.vgpr(2), gcn.vgpr(2), gcn.agpr(4), gcn.vgpr(4)
        gcn.global_load(a, ap, lane * 8)
        gcn.global_load(b, bp, lane * 8)
        for i in range(4):
            gcn.v_accvgpr_write_b32(acc[i], 0)
        gcn.wait_vmem()
        gcn.v_mfma_f32_16x16x16_f16(acc, a, b, acc)
        gcn.mov(c, acc)
        gcn.global_store(cp, lane * 16, c)

    A = np.random.randn(16, 16).astype(np.float16)
    B = np.random.randn(16, 16).astype(np.float16)
    l = np.arange(64)
    ap = np.stack([A[l % 16, 4 * (l // 16) + j] for j in range(4)], 1)
    bp = np.stack([B[4 * (l // 16) + j, l % 16] for j in range(4)], 1)
    c = np.zeros((64, 4), np.float32)
    mm(ap, bp, c, grid=1)
    D = np.zeros((16, 16), np.float32)
    for ll in range(64):
        for r in range(4):
            D[4 * (ll // 16) + r, ll % 16] = c[ll, r]
    assert np.allclose(D, A.astype(np.float32) @ B.astype(np.float32), atol=1e-2)


@pytest.mark.parametrize("shape", [(64, 64, 32), (128, 192, 256), (512, 256, 1024)])
def test_gemm_mfma(gpu, shape):
    if gpu not in ("gfx942", "gfx950"):
        pytest.skip("example targets gfx942/gfx950")
    from gfx950.gemm_mfma import build_gemm
    from pygcn.runtime import DeviceArray
    M, N, K = shape
    k = build_gemm(M, N, K, target=gpu)
    A = (np.random.randn(M, K) * 0.5).astype(np.float16)
    W = (np.random.randn(N, K) * 0.5).astype(np.float16)
    dC = DeviceArray.zeros((M, N), np.float32)
    k(DeviceArray.from_numpy(A), DeviceArray.from_numpy(W), dC, grid=(N // 64, M // 64))
    ref = A.astype(np.float32) @ W.astype(np.float32).T
    assert np.allclose(dC.numpy(), ref, rtol=1e-3, atol=1e-2)


def test_rms_norm(gpu):
    from portable.rms_norm import build_rms_norm, reference
    B, N = 16, 2048
    k = build_rms_norm(B, N, target=gpu)
    x = np.random.randn(B, N).astype(np.float32)
    w = np.random.randn(N).astype(np.float32)
    y = np.zeros_like(x)
    k(x, w, y, grid=B)
    assert np.allclose(y, reference(x, w), atol=1e-4)


def test_transpiled_hip_kernels_run(gpu, tmp_path):
    from test_toolchain import _hip_asm
    from pygcn.transpile import transpile
    asm = _hip_asm(tmp_path, gpu)
    ns = {}
    exec(transpile(asm, gpu), ns)
    n = 5000
    a, b = np.random.rand(n).astype(np.float32), np.random.rand(n).astype(np.float32)
    c = np.zeros(n, np.float32)
    ns["vadd"](a, b, c, n, grid=(n + 1023) // 1024)
    assert np.allclose(c, a + b)
    x = np.random.rand(1 << 16).astype(np.float32)
    out = np.zeros(1, np.float32)
    ns["reduce"](x, out, x.size, grid=32)
    assert np.isclose(out[0], x.sum(), rtol=1e-4)
