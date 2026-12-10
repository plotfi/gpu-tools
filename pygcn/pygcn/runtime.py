"""Minimal HIP runtime binding (ctypes) - no PyTorch/JAX required.

Provides device buffers, code-object loading and kernel launch. Kernel
arguments are packed into a kernarg buffer exactly as described by the
code object metadata and passed with ``HIP_LAUNCH_PARAM_BUFFER_POINTER``.
"""

from __future__ import annotations

import ctypes
import os
import struct
from typing import Any

_hip = None

hipMemcpyHostToDevice = 1
hipMemcpyDeviceToHost = 2
hipMemcpyDeviceToDevice = 3


class HipError(RuntimeError):
    pass


def hip() -> ctypes.CDLL:
    global _hip
    if _hip is None:
        rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
        last = None
        for name in (os.path.join(rocm, "lib", "libamdhip64.so"), "libamdhip64.so"):
            try:
                _hip = ctypes.CDLL(name)
                break
            except OSError as e:
                last = e
        else:
            raise HipError(f"cannot load libamdhip64.so: {last}")
        _hip.hipGetErrorString.restype = ctypes.c_char_p
        _hip.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _hip.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                             ctypes.c_void_p]
    return _hip


def check(err: int, what: str = "") -> None:
    if err != 0:
        msg = hip().hipGetErrorString(err).decode()
        raise HipError(f"{what}: {msg} ({err})")


def available() -> bool:
    try:
        n = ctypes.c_int(0)
        return hip().hipGetDeviceCount(ctypes.byref(n)) == 0 and n.value > 0
    except HipError:
        return False


def synchronize() -> None:
    check(hip().hipDeviceSynchronize(), "hipDeviceSynchronize")


class DeviceArray:
    """A device allocation with a numpy-style shape/dtype."""

    def __init__(self, shape, dtype) -> None:
        import numpy as np
        self.shape = tuple(shape) if isinstance(shape, (tuple, list)) else (int(shape),)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        p = ctypes.c_void_p()
        check(hip().hipMalloc(ctypes.byref(p), ctypes.c_size_t(max(self.nbytes, 1))), "hipMalloc")
        self.ptr = p.value

    @classmethod
    def from_numpy(cls, a) -> "DeviceArray":
        import numpy as np
        a = np.ascontiguousarray(a)
        d = cls(a.shape, a.dtype)
        check(hip().hipMemcpy(ctypes.c_void_p(d.ptr), a.ctypes.data_as(ctypes.c_void_p),
                              ctypes.c_size_t(a.nbytes), hipMemcpyHostToDevice), "hipMemcpy H2D")
        return d

    @classmethod
    def zeros(cls, shape, dtype) -> "DeviceArray":
        d = cls(shape, dtype)
        check(hip().hipMemset(ctypes.c_void_p(d.ptr), 0, ctypes.c_size_t(d.nbytes)), "hipMemset")
        return d

    def copy_from(self, a) -> None:
        import numpy as np
        a = np.ascontiguousarray(a, dtype=self.dtype)
        assert a.nbytes == self.nbytes
        check(hip().hipMemcpy(ctypes.c_void_p(self.ptr), a.ctypes.data_as(ctypes.c_void_p),
                              ctypes.c_size_t(a.nbytes), hipMemcpyHostToDevice), "hipMemcpy H2D")

    def numpy(self):
        import numpy as np
        out = np.empty(self.shape, self.dtype)
        synchronize()
        check(hip().hipMemcpy(out.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(self.ptr),
                              ctypes.c_size_t(self.nbytes), hipMemcpyDeviceToHost), "hipMemcpy D2H")
        return out

    def free(self) -> None:
        if getattr(self, "ptr", None):
            try:
                hip().hipFree(ctypes.c_void_p(self.ptr))
            except Exception:
                pass
            self.ptr = None

    def __del__(self) -> None:
        self.free()

    def __repr__(self) -> str:
        return f"DeviceArray(shape={self.shape}, dtype={self.dtype}, ptr=0x{self.ptr or 0:x})"


class Module:
    def __init__(self, hsaco: bytes) -> None:
        self._data = ctypes.create_string_buffer(hsaco, len(hsaco))
        m = ctypes.c_void_p()
        check(hip().hipModuleLoadData(ctypes.byref(m), self._data), "hipModuleLoadData")
        self.handle = m

    def function(self, name: str) -> "Function":
        f = ctypes.c_void_p()
        check(hip().hipModuleGetFunction(ctypes.byref(f), self.handle, name.encode()),
              f"hipModuleGetFunction({name})")
        return Function(f, self)


_HIP_LAUNCH_PARAM_BUFFER_POINTER = 0x01
_HIP_LAUNCH_PARAM_BUFFER_SIZE = 0x02
_HIP_LAUNCH_PARAM_END = 0x03


class Function:
    def __init__(self, handle: ctypes.c_void_p, module: Module) -> None:
        self.handle = handle
        self.module = module

    def launch(self, grid, block, kernarg: bytes, *, lds_bytes: int = 0, stream=None) -> None:
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        buf = ctypes.create_string_buffer(kernarg, max(len(kernarg), 8))
        size = ctypes.c_size_t(len(kernarg))
        extra = (ctypes.c_void_p * 5)(
            _HIP_LAUNCH_PARAM_BUFFER_POINTER, ctypes.addressof(buf),
            _HIP_LAUNCH_PARAM_BUFFER_SIZE, ctypes.addressof(size),
            _HIP_LAUNCH_PARAM_END)
        check(hip().hipModuleLaunchKernel(self.handle, g[0], g[1], g[2], b[0], b[1], b[2],
                                          lds_bytes, stream, None, extra),
              "hipModuleLaunchKernel")


def device_pointer(x: Any) -> int:
    """Device address of a DeviceArray / torch tensor / int / __cuda_array_interface__."""
    if isinstance(x, DeviceArray):
        return x.ptr
    if isinstance(x, int):
        return x
    if hasattr(x, "data_ptr"):
        return int(x.data_ptr())
    cai = getattr(x, "__cuda_array_interface__", None)
    if cai is not None:
        return int(cai["data"][0])
    raise TypeError(f"cannot get a device pointer from {type(x).__name__}")


def pack_scalar(value: Any, dtype) -> bytes:
    fmt = {"f32": "<f", "f64": "<d", "i32": "<i", "u32": "<I", "i64": "<q", "u64": "<Q",
           "b32": "<I", "b64": "<Q", "f16": "<e", "i16": "<h", "u16": "<H"}[dtype.name]
    return struct.pack(fmt, value)


class Timer:
    """GPU event timer: ``with Timer() as t: ...; t.ms``."""

    def __enter__(self):
        self.start, self.stop = ctypes.c_void_p(), ctypes.c_void_p()
        check(hip().hipEventCreate(ctypes.byref(self.start)), "hipEventCreate")
        check(hip().hipEventCreate(ctypes.byref(self.stop)), "hipEventCreate")
        check(hip().hipEventRecord(self.start, None), "hipEventRecord")
        return self

    def __exit__(self, *exc):
        check(hip().hipEventRecord(self.stop, None), "hipEventRecord")
        check(hip().hipEventSynchronize(self.stop), "hipEventSynchronize")
        ms = ctypes.c_float()
        check(hip().hipEventElapsedTime(ctypes.byref(ms), self.start, self.stop), "elapsed")
        self.ms = ms.value
        hip().hipEventDestroy(self.start)
        hip().hipEventDestroy(self.stop)
        return False
