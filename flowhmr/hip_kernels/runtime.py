"""In-process HIPRTC compiler, .hsaco disk cache, and zero-overhead ctypes launcher."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import torch


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CACHE_DIR = _REPO_ROOT / ".cache" / "hip-kernels"
_COMPILE_LOCK = Lock()
_HAS_HIP = bool(getattr(torch.version, "hip", None))
_ARCH_CACHE: dict[int, str] = {}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def current_hip_arch(device=None) -> str:
    if not _HAS_HIP:
        return ""
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return ""
        idx = torch.cuda.current_device() if dev.index is None else dev.index
    arch = _ARCH_CACHE.get(idx)
    if arch is None:
        props = torch.cuda.get_device_properties(idx)
        arch = str(getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
        _ARCH_CACHE[idx] = arch
    return arch


def hip_kernels_enabled(device=None) -> bool:
    if not getattr(torch.version, "hip", None):
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    if not _parse_bool_env("FLOWHMR_HIP_KERNELS", True):
        return False
    try:
        _load_hip_libs()
    except Exception:
        return False
    return bool(current_hip_arch(device))


def hip_fp8_enabled(device=None) -> bool:
    if not hip_kernels_enabled(device):
        return False
    if not _parse_bool_env("FLOWHMR_FP8", True):
        return False
    arch = current_hip_arch(device)
    # RDNA4 (gfx1200 / gfx1201) has native OCP float8_e4m3fn WMMA + cvt hardware.
    return arch.startswith("gfx120")


@lru_cache(maxsize=1)
def _load_hip_libs():
    import _rocm_sdk_core

    bin_dir = Path(_rocm_sdk_core.__file__).resolve().parent / "bin"
    hip_dll = None
    hiprtc_dll = None
    for candidate in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
        path = bin_dir / candidate
        if path.is_file():
            hip_dll = path
            break
    for path in sorted(bin_dir.glob("hiprtc*.dll")):
        if "builtins" not in path.name.lower():
            hiprtc_dll = path
            break
    if hip_dll is None or hiprtc_dll is None:
        raise FileNotFoundError(f"ROCm HIP / HIPRTC DLLs not found in {bin_dir}")

    hip = ctypes.CDLL(str(hip_dll))
    hiprtc = ctypes.CDLL(str(hiprtc_dll))

    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    hip.hipModuleLoadData.restype = ctypes.c_int
    hip.hipModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    hip.hipModuleGetFunction.restype = ctypes.c_int
    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,  # function
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,  # grid
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,  # block
        ctypes.c_uint32,  # sharedMemBytes
        ctypes.c_void_p,  # stream
        ctypes.c_void_p,  # kernelParams
        ctypes.c_void_p,  # extra
    ]
    hip.hipModuleLaunchKernel.restype = ctypes.c_int
    hip.hipMemsetD32Async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    hip.hipMemsetD32Async.restype = ctypes.c_int

    hiprtc.hiprtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    hiprtc.hiprtcCreateProgram.restype = ctypes.c_int
    hiprtc.hiprtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    hiprtc.hiprtcCompileProgram.restype = ctypes.c_int
    hiprtc.hiprtcGetProgramLogSize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    hiprtc.hiprtcGetProgramLogSize.restype = ctypes.c_int
    hiprtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    hiprtc.hiprtcGetProgramLog.restype = ctypes.c_int
    hiprtc.hiprtcGetCodeSize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    hiprtc.hiprtcGetCodeSize.restype = ctypes.c_int
    hiprtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    hiprtc.hiprtcGetCode.restype = ctypes.c_int
    hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    hiprtc.hiprtcDestroyProgram.restype = ctypes.c_int

    return hip, hiprtc


def memset_zero_u32_async(tensor: torch.Tensor, stream_ptr: int) -> None:
    hip, _ = _load_hip_libs()
    rc = hip.hipMemsetD32Async(
        ctypes.c_void_p(tensor.data_ptr()),
        0,
        tensor.numel(),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"hipMemsetD32Async failed with error code {rc}")


def _compile_hsaco(source_bytes: bytes, arch: str) -> bytes:
    _, hiprtc = _load_hip_libs()
    prog = ctypes.c_void_p()
    rc = hiprtc.hiprtcCreateProgram(ctypes.byref(prog), source_bytes, b"kernels.hip", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"hiprtcCreateProgram failed: {rc}")
    try:
        arch_flag = f"--offload-arch={arch}".encode("utf-8")
        opts = (ctypes.c_char_p * 3)(arch_flag, b"-O3", b"-ffast-math")
        rc_comp = hiprtc.hiprtcCompileProgram(prog, 3, opts)
        if rc_comp != 0:
            log_sz = ctypes.c_size_t()
            hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            hiprtc.hiprtcGetProgramLog(prog, log_buf)
            raise RuntimeError(
                f"HIPRTC compile failed ({rc_comp}) for {arch}:\n{log_buf.value.decode('utf-8', 'replace')}"
            )
        code_sz = ctypes.c_size_t()
        hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
        code = (ctypes.c_char * code_sz.value)()
        hiprtc.hiprtcGetCode(prog, code)
        return bytes(code)
    finally:
        hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))


class HipKernelModule:
    """Compiled HIP kernel bundle with per-function handle cache."""

    def __init__(self, source: str, arch: str):
        self.arch = arch
        source_bytes = source.encode("utf-8")
        digest = hashlib.sha256(f"{arch}\0".encode("utf-8") + source_bytes).hexdigest()[:16]
        cache_path = _CACHE_DIR / f"{arch}_{digest}.hsaco"

        with _COMPILE_LOCK:
            if cache_path.is_file():
                hsaco = cache_path.read_bytes()
            else:
                hsaco = _compile_hsaco(source_bytes, arch)
                try:
                    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile(dir=_CACHE_DIR, delete=False) as tmp:
                        tmp.write(hsaco)
                        tmp_path = Path(tmp.name)
                    tmp_path.replace(cache_path)
                except OSError:
                    pass

        self._hip, _ = _load_hip_libs()
        self._hsaco_buf = ctypes.create_string_buffer(hsaco)
        self._module = ctypes.c_void_p()
        rc = self._hip.hipModuleLoadData(ctypes.byref(self._module), self._hsaco_buf)
        if rc != 0:
            raise RuntimeError(f"hipModuleLoadData failed: {rc}")
        self._funcs: dict[str, ctypes.c_void_p] = {}
        self._launch = self._hip.hipModuleLaunchKernel

    def function(self, name: str) -> ctypes.c_void_p:
        fn = self._funcs.get(name)
        if fn is None:
            fn = ctypes.c_void_p()
            rc = self._hip.hipModuleGetFunction(ctypes.byref(fn), self._module, name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"hipModuleGetFunction({name!r}) failed: {rc}")
            self._funcs[name] = fn
        return fn

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        stream_ptr: int,
        params_array,
        shared_mem: int = 0,
    ) -> None:
        fn = self._funcs.get(name)
        if fn is None:
            fn = self.function(name)
        rc = self._launch(
            fn,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            shared_mem,
            stream_ptr,
            params_array,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel({name!r}) failed: {rc}")
