"""Live VRAM usage and WDDM/shared-memory overflow measurement across inference stages."""

from __future__ import annotations

from contextlib import contextmanager, suppress
import sys
import threading
import time
from typing import Dict, Optional

import torch


MIB = 1024 ** 2


class VRAMOverflowMonitor:
    """Measure PyTorch VRAM allocations, WDDM local over-budget overflow, and non-local spills."""

    def __init__(self, device: torch.device | str, *, poll_interval_s: float = 0.025):
        self.device = torch.device(device)
        self.gpu = self.device.type in ("cuda", "xpu")
        self.accelerator = getattr(torch, self.device.type) if self.gpu else None
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.driver = None
        self.baseline_non_local = 0
        self._lock = threading.Lock()
        self._driver_lock = threading.Lock()
        self._active_stage: Optional[str] = None
        self._stage_stats: Dict[str, dict] = {}
        self._run_peaks = self._empty_peaks()
        self._window_active = False
        self._window_peaks = self._empty_peaks()
        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None

        if self.device.type == "cuda" and sys.platform == "win32":
            ordinal = self.device.index if self.device.index is not None else torch.cuda.current_device()
            is_hip = bool(getattr(torch.version, "hip", None))
            with suppress(AttributeError, OSError, RuntimeError):
                from .windows_memory import VideoMemoryBudget

                self.driver = VideoMemoryBudget(ordinal, is_hip)
                info = self.driver.memory_info()
                if info is not None:
                    self.baseline_non_local = info["non_local_usage"]

        if self.gpu and self.driver is not None:
            self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._poll_thread.start()

    @staticmethod
    def _empty_peaks() -> dict:
        return {
            "peak_allocated_mib": 0,
            "peak_reserved_mib": 0,
            "driver_budget_mib": None,
            "peak_driver_usage_mib": 0,
            "peak_overflow_mib": 0,
            "peak_non_local_mib": 0,
            "peak_shared_spill_mib": 0,
            "overflow_samples": 0,
            "samples": 0,
            "overflowed": False,
        }

    def sample(self) -> dict:
        snap = {
            "allocated_mib": 0,
            "reserved_mib": 0,
            "free_mib": None,
            "total_mib": None,
            "driver_budget_mib": None,
            "driver_usage_mib": None,
            "driver_headroom_mib": None,
            "overflow_mib": 0,
            "non_local_mib": 0,
            "shared_spill_mib": 0,
            "overflowed": False,
        }
        if not self.gpu:
            return snap

        acc = self.accelerator
        allocated = int(acc.memory_allocated(self.device))
        reserved = int(acc.memory_reserved(self.device))
        snap["allocated_mib"] = allocated // MIB
        snap["reserved_mib"] = reserved // MIB
        with suppress(AttributeError, RuntimeError):
            free, total = acc.mem_get_info(self.device)
            snap["free_mib"] = int(free) // MIB
            snap["total_mib"] = int(total) // MIB

        if self.driver is not None:
            with self._driver_lock, suppress(OSError, AttributeError):
                info = self.driver.memory_info()
                if info is not None:
                    loc_b = info["local_budget"]
                    loc_u = info["local_usage"]
                    ov_b = info["local_overflow"]
                    nl_u = info["non_local_usage"]
                    spill_b = max(0, nl_u - self.baseline_non_local)
                    snap["driver_budget_mib"] = loc_b // MIB
                    snap["driver_usage_mib"] = loc_u // MIB
                    snap["driver_headroom_mib"] = (loc_b - loc_u) // MIB
                    snap["overflow_mib"] = ov_b // MIB
                    snap["non_local_mib"] = nl_u // MIB
                    snap["shared_spill_mib"] = spill_b // MIB
                    snap["overflowed"] = (
                        (ov_b > 0)
                        or (loc_b > 0 and loc_u >= int(loc_b * 0.92) and spill_b >= 256 * MIB)
                    )
        return snap

    def _accumulate(self, target: dict, snap: dict) -> None:
        target["samples"] += 1
        target["peak_allocated_mib"] = max(target["peak_allocated_mib"], snap["allocated_mib"])
        target["peak_reserved_mib"] = max(target["peak_reserved_mib"], snap["reserved_mib"])
        if snap["driver_budget_mib"] is not None:
            target["driver_budget_mib"] = snap["driver_budget_mib"]
            target["peak_driver_usage_mib"] = max(target["peak_driver_usage_mib"], snap["driver_usage_mib"] or 0)
            target["peak_overflow_mib"] = max(target["peak_overflow_mib"], snap["overflow_mib"])
            target["peak_non_local_mib"] = max(target["peak_non_local_mib"], snap["non_local_mib"])
            target["peak_shared_spill_mib"] = max(target["peak_shared_spill_mib"], snap["shared_spill_mib"])
            if snap["overflowed"]:
                target["overflow_samples"] += 1
                target["overflowed"] = True

    def _record_sample(self, snap: dict) -> None:
        with self._lock:
            self._accumulate(self._run_peaks, snap)
            if self._active_stage is not None:
                st = self._stage_stats.setdefault(self._active_stage, self._empty_peaks())
                self._accumulate(st, snap)
            if self._window_active:
                self._accumulate(self._window_peaks, snap)

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            snap = self.sample()
            self._record_sample(snap)

    def begin_stage(self, name: str) -> None:
        snap = self.sample()
        with self._lock:
            self._active_stage = name
            st = self._stage_stats.setdefault(name, self._empty_peaks())
            self._accumulate(st, snap)
            self._accumulate(self._run_peaks, snap)

    def end_stage(self, name: Optional[str] = None) -> dict:
        snap = self.sample()
        with self._lock:
            target_name = name or self._active_stage
            if target_name is not None:
                st = self._stage_stats.setdefault(target_name, self._empty_peaks())
                self._accumulate(st, snap)
                if self.gpu:
                    with suppress(AttributeError, RuntimeError):
                        st["peak_allocated_mib"] = max(
                            st["peak_allocated_mib"],
                            int(self.accelerator.max_memory_allocated(self.device)) // MIB,
                        )
                        st["peak_reserved_mib"] = max(
                            st["peak_reserved_mib"],
                            int(self.accelerator.max_memory_reserved(self.device)) // MIB,
                        )
                out = dict(st)
            else:
                out = self._empty_peaks()
            self._accumulate(self._run_peaks, snap)
            if name is None or self._active_stage == name:
                self._active_stage = None
            return out

    @contextmanager
    def stage(self, name: str):
        if self.gpu:
            with suppress(AttributeError, RuntimeError):
                self.accelerator.reset_peak_memory_stats(self.device)
        prev = self._active_stage
        self.begin_stage(name)
        try:
            yield
        finally:
            self.end_stage(name)
            with self._lock:
                self._active_stage = prev

    def begin_window(self) -> None:
        snap = self.sample()
        with self._lock:
            self._window_peaks = self._empty_peaks()
            self._window_active = True
            self._accumulate(self._window_peaks, snap)

    def end_window(self) -> dict:
        snap = self.sample()
        with self._lock:
            self._accumulate(self._window_peaks, snap)
            self._window_active = False
            return dict(self._window_peaks)

    def summary(self) -> dict:
        snap = self.sample()
        self._record_sample(snap)
        with self._lock:
            return {
                "device": str(self.device),
                "has_driver_budget": self.driver is not None,
                "baseline_non_local_mib": self.baseline_non_local // MIB,
                **self._run_peaks,
                "stages": {k: dict(v) for k, v in self._stage_stats.items()},
            }

    def format_summary(self, stage: Optional[str] = None) -> str:
        data = self.summary()
        stats = data["stages"].get(stage, data) if stage else data
        label = f"vram:{stage}" if stage else "vram"
        if stats.get("driver_budget_mib") is not None:
            ov = stats["peak_overflow_mib"]
            status = f"OVERFLOW (+{ov} MiB)" if stats["overflowed"] else "ok (0 MiB overflow)"
            return (
                f"  [{label}] {status} | local={stats['peak_driver_usage_mib']}/{stats['driver_budget_mib']} MiB | "
                f"shared_spill={stats['peak_shared_spill_mib']} MiB (non_local={stats['peak_non_local_mib']} MiB) | "
                f"torch_peak={stats['peak_allocated_mib']} MiB"
            )
        return (
            f"  [{label}] torch_peak={stats['peak_allocated_mib']} MiB "
            f"(reserved={stats['peak_reserved_mib']} MiB, no WDDM driver query)"
        )

    def close(self) -> None:
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=1.0)
            self._poll_thread = None
        if self.driver is not None:
            self.driver.close()
            self.driver = None
