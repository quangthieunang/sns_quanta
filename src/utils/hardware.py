"""
Automatic GPU / precision detection and Kaggle hardware management.

Precision policy (guaranteed OOM & GradScaler safe on Kaggle):
- T4 (cc 7.5), P100 (cc 6.0), V100 (cc 7.0)  -> FP16 + torch.amp.GradScaler
- A100 (cc 8.0), L4 (cc 8.9), H100 (cc 9.0), RTX 30/40 -> BF16 (no GradScaler needed)
- CPU                                         -> FP32
"""

from __future__ import annotations

import contextlib
import gc
import os
import random
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any, Dict, Optional

import numpy as np
import torch


@dataclass
class HardwareConfig:
    device: str
    num_gpus: int
    gpu_names: list
    compute_capability: Optional[tuple]
    vram_gb_per_gpu: list
    amp_dtype_name: str
    use_amp: bool
    use_grad_scaler: bool
    is_kaggle: bool
    recommended_eigh_device: str
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)

    @property
    def amp_dtype(self) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        return mapping[self.amp_dtype_name]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_kaggle_environment() -> bool:
    return os.path.exists("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def detect_hardware(precision_override: str = "auto") -> HardwareConfig:
    """
    Detect local/Kaggle GPU hardware and return the optimal precision configuration.

    Args:
        precision_override: One of {"auto", "bf16", "fp16", "fp32"}.
    """
    is_kaggle = is_kaggle_environment()
    override = precision_override.lower()

    if not torch.cuda.is_available():
        return HardwareConfig(
            device="cpu",
            num_gpus=0,
            gpu_names=[],
            compute_capability=None,
            vram_gb_per_gpu=[],
            amp_dtype_name="fp32",
            use_amp=False,
            use_grad_scaler=False,
            is_kaggle=is_kaggle,
            recommended_eigh_device="cpu",
        )

    num_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
    props0 = torch.cuda.get_device_properties(0)
    cc = (props0.major, props0.minor)
    vram_gb = [
        round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2)
        for i in range(num_gpus)
    ]

    # Determine BF16 capability (Ampere+ cc >= 8.0 and PyTorch reports bf16 supported)
    bf16_supported = cc[0] >= 8 and torch.cuda.is_bf16_supported()

    if override == "auto":
        if bf16_supported:
            amp_dtype_name = "bf16"
            use_amp = True
            use_grad_scaler = False
        else:
            # T4 (7.5), P100 (6.0), V100 (7.0) -> FP16 + GradScaler
            amp_dtype_name = "fp16"
            use_amp = True
            use_grad_scaler = True
    elif override == "bf16":
        if bf16_supported:
            amp_dtype_name, use_amp, use_grad_scaler = "bf16", True, False
        else:
            # Safe automatic fallback to FP16 on T4/P100 so Kaggle never crashes
            amp_dtype_name, use_amp, use_grad_scaler = "fp16", True, True
    elif override == "fp16":
        amp_dtype_name, use_amp, use_grad_scaler = "fp16", True, True
    elif override == "fp32":
        amp_dtype_name, use_amp, use_grad_scaler = "fp32", False, False
    else:
        raise ValueError(f"Unsupported precision_override={precision_override!r}")

    # For large 4096x4096 eigh, GPU is ~35x faster if free VRAM >= 10 GB; otherwise CPU is safe
    eigh_dev = "cuda:0" if (vram_gb and vram_gb[0] >= 12.0) else "cpu"

    return HardwareConfig(
        device="cuda:0",
        num_gpus=num_gpus,
        gpu_names=gpu_names,
        compute_capability=cc,
        vram_gb_per_gpu=vram_gb,
        amp_dtype_name=amp_dtype_name,
        use_amp=use_amp,
        use_grad_scaler=use_grad_scaler,
        is_kaggle=is_kaggle,
        recommended_eigh_device=eigh_dev,
    )


def get_amp_context(hw: HardwareConfig):
    """Return appropriate torch.amp.autocast context manager or nullcontext on CPU/FP32."""
    if hw.use_amp and hw.device.startswith("cuda"):
        return torch.amp.autocast(device_type="cuda", dtype=hw.amp_dtype)
    return contextlib.nullcontext()


def build_grad_scaler(hw: HardwareConfig) -> Optional[torch.amp.GradScaler]:
    """Return a GradScaler when using FP16 on T4/P100/V100, else None."""
    if hw.use_grad_scaler and hw.device.startswith("cuda"):
        return torch.amp.GradScaler("cuda")
    return None


def build_llava_max_memory(hw: HardwareConfig, reserve_gb: float = 1.8) -> Optional[Dict[Any, str]]:
    """
    Build `max_memory` map for `accelerate` / `transformers` `device_map='auto'` on Kaggle T4x2.
    Reserves headroom on each GPU for activations, gradients, and soft projector buffers.
    """
    if hw.num_gpus <= 0:
        return None
    max_mem: Dict[Any, str] = {}
    for idx, vram in enumerate(hw.vram_gb_per_gpu):
        usable = max(4.0, vram - reserve_gb)
        max_mem[idx] = f"{usable:.1f}GiB"
    max_mem["cpu"] = "24GiB"
    return max_mem


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def get_peak_vram_mb() -> float:
    """Return peak allocated GPU VRAM across all visible CUDA devices in MB."""
    if not torch.cuda.is_available():
        return 0.0
    total_bytes = sum(
        torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
    )
    return round(total_bytes / (1024**2), 2)


def init_distributed_if_needed(hw: HardwareConfig) -> HardwareConfig:
    """
    Initialize PyTorch Distributed (DDP) automatically when launched via `torchrun`
    (e.g., `torchrun --standalone --nproc_per_node=2 scripts/run_clip_mtil.py ...` on Kaggle 2x T4).

    When running single-process (default `python ...`), returns `hw` unchanged with `world_size=1`.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return hw

    import torch.distributed as dist

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_cuda = torch.cuda.is_available() and hw.device.startswith("cuda")
    backend = "nccl" if use_cuda else "gloo"

    if use_cuda:
        torch.cuda.set_device(local_rank)
        hw.device = f"cuda:{local_rank}"
        if hw.recommended_eigh_device.startswith("cuda"):
            hw.recommended_eigh_device = f"cuda:{local_rank}"

    if not dist.is_initialized():
        # Generous 60-minute timeout so rank 1 never trips NCCL watchdog while rank 0
        # downloads/extracts large MTIL datasets (e.g. full 87k SUN397, Food101) on Kaggle.
        timeout_min = int(os.environ.get("SNS_QUANTA_DDP_TIMEOUT_MIN", "60"))
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=timeout_min),
        )

    hw.rank = rank
    hw.local_rank = local_rank
    hw.world_size = world_size
    return hw


def destroy_distributed_if_needed() -> None:
    """Cleanly destroy active PyTorch distributed process group if initialized."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def cleanup_cuda() -> None:
    """Run Python GC and release cached CUDA blocks between tasks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
