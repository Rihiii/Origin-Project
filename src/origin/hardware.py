"""Host and model-resource diagnostics for ORIGIN's from-scratch backend.

This module uses only the Python standard library. It reports accelerator
availability separately from actual backend support: the current ORIGIN
Transformer implementation is pure Python and does not execute on a GPU.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any


def _memory_bytes() -> int | None:
    """Return physical RAM bytes when the host exposes a supported API."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except (AttributeError, OSError):
            return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        return None


def _nvidia_smi() -> list[dict[str, str]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,compute_cap",
             "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=4,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    devices = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            devices.append({
                "name": parts[0],
                "memory_total_mb": parts[1],
                "compute_capability": parts[2],
                "detected_by": "nvidia-smi",
            })
    return devices


def inspect_hardware() -> dict[str, Any]:
    """Collect a best-effort, non-invasive summary of the current host."""
    memory = _memory_bytes()
    nvidia_devices = _nvidia_smi()
    torch_available = importlib.util.find_spec("torch") is not None
    torch_info: dict[str, Any] = {
        "installed": torch_available,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "error": None,
    }
    if torch_available:
        try:
            import torch
            torch_info["version"] = torch.__version__
            torch_info["cuda_available"] = bool(torch.cuda.is_available())
            if torch_info["cuda_available"]:
                torch_info["device_count"] = torch.cuda.device_count()
                torch_info["devices"] = [
                    {
                        "name": torch.cuda.get_device_name(index),
                        "bf16_supported": bool(torch.cuda.is_bf16_supported())
                        if hasattr(torch.cuda, "is_bf16_supported") else None,
                    }
                    for index in range(torch.cuda.device_count())
                ]
        except Exception as error:  # diagnostics must not crash on a broken optional install
            torch_info["error"] = f"{type(error).__name__}: {error}"

    return {
        "format": "origin-hardware-report",
        "version": 1,
        "system": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "logical_cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "physical_memory_bytes": memory,
            "physical_memory_gib": round(memory / (1024 ** 3), 2) if memory else None,
        },
        "accelerators": {
            "nvidia_devices": nvidia_devices,
            "pytorch": torch_info,
        },
        "origin_backend": {
            "implementation": "pure_python",
            "gpu_training_supported": False,
            "note": (
                "GPU presence is diagnostic only. The current ORIGIN Transformer "
                "backend uses Python lists and does not dispatch training to CUDA."
            ),
        },
    }


def estimate_model_resources(
    *,
    vocabulary_size: int,
    context_size: int,
    model_dimension: int,
    num_heads: int,
    num_layers: int,
    feed_forward_dimension: int | None = None,
    batch_size: int = 1,
) -> dict[str, int | float | str]:
    """Estimate parameter and tensor-payload sizes (not Python runtime memory)."""
    values = {
        "vocabulary_size": vocabulary_size,
        "context_size": context_size,
        "model_dimension": model_dimension,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "batch_size": batch_size,
    }
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if vocabulary_size < 2:
        raise ValueError("vocabulary_size must be at least 2")
    if model_dimension % num_heads:
        raise ValueError("model_dimension must be divisible by num_heads")
    hidden = model_dimension * 4 if feed_forward_dimension is None else feed_forward_dimension
    if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden <= 0:
        raise ValueError("feed_forward_dimension must be a positive integer")

    dimension = model_dimension
    embedding_and_head = 2 * vocabulary_size * dimension + vocabulary_size
    per_block = 4 * dimension * dimension + 2 * dimension * hidden + hidden + 5 * dimension
    parameters = embedding_and_head + num_layers * per_block
    fp32_weights = parameters * 4
    # Weights + Adam first/second moments; excludes gradients, activations and Python objects.
    adam_training_payload = parameters * 12
    return {
        "parameter_count": parameters,
        "embedding_and_output_parameters": embedding_and_head,
        "transformer_block_parameters": per_block * num_layers,
        "fp32_weight_payload_bytes": fp32_weights,
        "adam_weight_and_moment_payload_bytes": adam_training_payload,
        "fp32_weight_payload_mib": round(fp32_weights / (1024 ** 2), 3),
        "adam_weight_and_moment_payload_mib": round(adam_training_payload / (1024 ** 2), 3),
        "context_size": context_size,
        "batch_size": batch_size,
        "feed_forward_dimension": hidden,
        "memory_estimate_note": (
            "Numeric payload lower bound only; excludes gradients, activations, "
            "temporary buffers, Python list/float overhead and dataset memory."
        ),
    }
