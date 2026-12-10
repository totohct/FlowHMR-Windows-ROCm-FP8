"""Memory headroom and live WDDM VRAM overflow reported by Windows for the current process."""

import ctypes as ct
from ctypes import wintypes as wt
from uuid import UUID


class _MemoryStatus(ct.Structure):
    _fields_ = [("length", wt.DWORD), ("load", wt.DWORD)] + [
        (name, ct.c_uint64) for name in (
            "total_physical", "available_physical", "commit_limit", "available_commit",
            "total_virtual", "available_virtual", "available_extended_virtual",
        )
    ]


def system_memory():
    status = _MemoryStatus()
    status.length = ct.sizeof(status)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return min(status.available_physical, status.available_commit), status.total_physical


class _Luid(ct.Structure):
    _fields_ = [("low", wt.DWORD), ("high", wt.LONG)]


class _AdapterDesc1(ct.Structure):
    _fields_ = [
        ("description", ct.c_wchar * 128),
        ("vendor_id", wt.UINT),
        ("device_id", wt.UINT),
        ("subsys_id", wt.UINT),
        ("revision", wt.UINT),
        ("dedicated_video_memory", ct.c_size_t),
        ("dedicated_system_memory", ct.c_size_t),
        ("shared_system_memory", ct.c_size_t),
        ("adapter_luid", _Luid),
        ("flags", wt.UINT),
    ]


class _VideoMemory(ct.Structure):
    _fields_ = [
        ("budget", ct.c_uint64), ("usage", ct.c_uint64),
        ("available_reservation", ct.c_uint64), ("reservation", ct.c_uint64),
    ]


def _method(interface, slot, result, *arguments):
    vtable = ct.cast(interface, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(result, ct.c_void_p, *arguments)(vtable[slot])


def _release(interface):
    if interface:
        _method(interface, 2, wt.ULONG)(interface)  # IUnknown::Release


def _gpu_luid(ordinal, hip):
    luid = _Luid()
    nodes = wt.UINT()
    if hip:
        # Use the HIP library PyTorch has already initialized in this process.
        get_module = ct.windll.kernel32.GetModuleHandleW
        get_module.argtypes = [wt.LPCWSTR]
        get_module.restype = wt.HMODULE
        for name in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
            if handle := get_module(name):
                get_luid = getattr(ct.CDLL(name, handle=handle), "hipDeviceGetLuid", None)
                if get_luid is not None:
                    break
        else:
            raise OSError("hipDeviceGetLuid is unavailable")
        device = ordinal
    else:
        driver = ct.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        device = ct.c_int()
        if driver.cuDeviceGet(ct.byref(device), ordinal):
            raise OSError("CUDA device is unavailable")
        get_luid = driver.cuDeviceGetLuid
    get_luid.argtypes = [ct.POINTER(_Luid), ct.POINTER(wt.UINT), ct.c_int]
    get_luid.restype = ct.c_int
    if get_luid(ct.byref(luid), ct.byref(nodes), device) or not nodes.value:
        raise OSError("GPU has no DXGI adapter identifier")
    return luid, (nodes.value & -nodes.value).bit_length() - 1


def _norm_gpu_name(text: str) -> str:
    s = (text or "").lower()
    for token in ("(tm)", "(r)", "amd ", "nvidia ", "geforce "):
        s = s.replace(token, " ")
    return " ".join(s.split())


def _match_dxgi_adapter(dxgi, ordinal, hip):
    """Fallback adapter lookup via IDXGIFactory1::EnumAdapters1 when hipDeviceGetLuid is absent."""
    import torch

    props = torch.cuda.get_device_properties(ordinal)
    target_name = _norm_gpu_name(getattr(props, "name", ""))
    target_mem = int(getattr(props, "total_memory", 0) or 0)
    target_vendor = 0x1002 if hip else 0x10DE

    iid_factory1 = ct.create_string_buffer(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    iid_adapter3 = ct.create_string_buffer(UUID("645967a4-1392-4310-a798-8053ce3e93fd").bytes_le)
    factory = ct.c_void_p()
    create = dxgi.CreateDXGIFactory1
    create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    create.restype = ct.c_int32
    if create(iid_factory1, ct.byref(factory)) < 0:
        raise OSError("Cannot create IDXGIFactory1")

    enum_adapters1 = _method(factory, 12, ct.c_int32, wt.UINT, ct.POINTER(ct.c_void_p))
    candidates = []
    try:
        idx = 0
        while True:
            a1 = ct.c_void_p()
            if enum_adapters1(factory, idx, ct.byref(a1)) < 0:
                break
            idx += 1
            desc = _AdapterDesc1()
            hr_desc = _method(a1, 10, ct.c_int32, ct.POINTER(_AdapterDesc1))(a1, ct.byref(desc))
            if hr_desc < 0 or (desc.flags & 2):  # Skip DXGI_ADAPTER_FLAG_SOFTWARE
                _release(a1)
                continue
            cand_name = _norm_gpu_name(desc.description)
            vendor_match = 1 if desc.vendor_id == target_vendor else 0
            exact_name = 1 if (target_name and cand_name == target_name) else 0
            substr_name = 1 if (target_name and (target_name in cand_name or cand_name in target_name)) else 0
            mem_diff = abs(int(desc.dedicated_video_memory) - target_mem)
            candidates.append(((vendor_match, exact_name, substr_name, -mem_diff), a1))

        if not candidates:
            raise OSError("No hardware DXGI adapters found")
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_a1 = candidates[0][1]
        for _, other in candidates[1:]:
            _release(other)

        a3 = ct.c_void_p()
        try:
            hr_qi = _method(best_a1, 0, ct.c_int32, ct.c_void_p, ct.POINTER(ct.c_void_p))(
                best_a1, iid_adapter3, ct.byref(a3)
            )
            if hr_qi < 0 or not a3.value:
                raise OSError("Adapter does not support IDXGIAdapter3")
        finally:
            _release(best_a1)
        return a3, 0
    finally:
        _release(factory)


class VideoMemoryBudget:
    """Query the WDDM local + non-local budget/usage for the exact CUDA/HIP adapter in use."""

    def __init__(self, ordinal, hip):
        dxgi = ct.WinDLL("dxgi.dll", winmode=0x800)
        self.adapter = ct.c_void_p()
        self.node = 0
        try:
            luid, self.node = _gpu_luid(ordinal, hip)
            factory_iid = ct.create_string_buffer(UUID("1bc6ea02-ef36-464f-bf0c-21ca39e5168a").bytes_le)
            adapter_iid = ct.create_string_buffer(UUID("645967a4-1392-4310-a798-8053ce3e93fd").bytes_le)
            factory = ct.c_void_p()
            create = dxgi.CreateDXGIFactory1
            create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
            create.restype = ct.c_int32
            if create(factory_iid, ct.byref(factory)) < 0:
                raise OSError("Cannot create a DXGI factory")
            try:
                lookup = _method(factory, 26, ct.c_int32, _Luid, ct.c_void_p, ct.POINTER(ct.c_void_p))
                if lookup(factory, luid, adapter_iid, ct.byref(self.adapter)) < 0:
                    raise OSError("Cannot match the compute device to a DXGI adapter")
            finally:
                _release(factory)
        except OSError:
            self.adapter, self.node = _match_dxgi_adapter(dxgi, ordinal, hip)
        self.query = _method(self.adapter, 14, ct.c_int32, wt.UINT, ct.c_int, ct.POINTER(_VideoMemory))

    def local(self):
        info = _VideoMemory()
        if self.query(self.adapter, self.node, 0, ct.byref(info)) < 0 or not info.budget:
            return None
        return int(info.budget), int(info.usage)

    def non_local(self):
        info = _VideoMemory()
        if self.query(self.adapter, self.node, 1, ct.byref(info)) < 0:
            return None
        return int(info.budget), int(info.usage)

    def memory_info(self):
        loc = self.local()
        if loc is None:
            return None
        nl = self.non_local()
        local_budget, local_usage = loc
        nl_budget, nl_usage = nl if nl is not None else (0, 0)
        return {
            "local_budget": local_budget,
            "local_usage": local_usage,
            "local_overflow": max(0, local_usage - local_budget),
            "non_local_budget": nl_budget,
            "non_local_usage": nl_usage,
        }

    def close(self):
        if getattr(self, "adapter", None):
            _release(self.adapter)
            self.adapter = None
