"""Boot-time hardware profiler for adaptive tier selection."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class HardwareTier(str, Enum):
    """Adaptive compute tiers from workstation to micro edge."""

    TIER_A_WORKSTATION = "tier_a_workstation"
    TIER_B_LAPTOP = "tier_b_laptop"
    TIER_C_EDGE = "tier_c_edge"
    TIER_D_MICRO = "tier_d_micro"


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host hardware capabilities."""

    os_name: str
    arch: str
    cpu_cores: int
    ram_gb: float
    has_cuda: bool
    gpu_name: Optional[str]
    vram_gb: float
    is_arm_edge: bool
    tier: HardwareTier


def _detect_ram_gb() -> float:
    """Detect total physical RAM in GiB without requiring external packages."""
    sys_name = platform.system()
    if sys_name == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem_status = MEMORYSTATUSEX()
        mem_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status)):
            return round(mem_status.ullTotalPhys / (1024 ** 3), 2)

    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
        except Exception:
            pass

    return 4.0


def _detect_cuda_gpu() -> tuple[bool, Optional[str], float]:
    """Detect NVIDIA GPU via PyTorch CUDA or nvidia-smi fallback."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
            return True, props.name, vram_gb
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            name_str, mem_mb_str = [part.strip() for part in first_line.split(",", 1)]
            vram_gb = round(float(mem_mb_str) / 1024.0, 2)
            return True, name_str, vram_gb
    except Exception:
        pass

    return False, None, 0.0


def classify_tier(vram_gb: float, ram_gb: float, has_cuda: bool) -> HardwareTier:
    """Map detected VRAM and RAM to a HardwareTier."""
    if has_cuda and vram_gb >= 14.0:
        return HardwareTier.TIER_A_WORKSTATION
    if has_cuda and vram_gb >= 3.5:
        return HardwareTier.TIER_B_LAPTOP
    if ram_gb >= 3.5:
        return HardwareTier.TIER_C_EDGE
    return HardwareTier.TIER_D_MICRO


class HardwareProfiler:
    """Inspects host hardware and builds a HardwareProfile."""

    @staticmethod
    def profile(override_tier: Optional[str] = None) -> HardwareProfile:
        os_name = platform.system()
        arch = platform.machine().lower()
        cpu_cores = os.cpu_count() or 4
        ram_gb = _detect_ram_gb()
        has_cuda, gpu_name, vram_gb = _detect_cuda_gpu()
        is_arm_edge = arch in {"aarch64", "arm64", "armv7l", "armv8l"}

        if override_tier:
            tier = HardwareTier(override_tier.lower())
        else:
            tier = classify_tier(vram_gb=vram_gb, ram_gb=ram_gb, has_cuda=has_cuda)

        return HardwareProfile(
            os_name=os_name,
            arch=arch,
            cpu_cores=cpu_cores,
            ram_gb=ram_gb,
            has_cuda=has_cuda,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            is_arm_edge=is_arm_edge,
            tier=tier,
        )
