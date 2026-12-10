"""Pure HIPRTC GPU kernels and native FP8 acceleration for RDNA4 / ROCm."""

from .runtime import hip_fp8_enabled, hip_kernels_enabled, current_hip_arch

__all__ = [
    "current_hip_arch",
    "hip_fp8_enabled",
    "hip_kernels_enabled",
]
