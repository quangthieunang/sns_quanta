"""
Inter-task Checkpoint & Auto-Resume manager designed for Kaggle's 12-hour session limit.

Saves atomically after every finished task:
- Lossless CPU FP32 master weights (`w_master_cpu`) for every adapter layer
- Full `SharedCovarianceRegistry` state (`C_cum` in CPU FP32)
- Partial T x T accuracy matrix and per-task diagnostic logs
- Last completed task index, enabling zero-loss automatic resume on restart
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from ..core.covariance import SharedCovarianceRegistry
from ..core.injector import get_adapter_layers


class ContinualCheckpointManager:
    """
    Atomic checkpoint save & auto-resume controller for sequential continual learning.
    """

    LATEST_FILENAME = "cl_state_latest.pt"

    def __init__(self, checkpoint_dir: str, keep_per_task_history: bool = False):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_per_task_history = keep_per_task_history

    @property
    def latest_path(self) -> Path:
        return self.checkpoint_dir / self.LATEST_FILENAME

    def has_checkpoint(self) -> bool:
        return self.latest_path.is_file()

    def save(
        self,
        model: nn.Module,
        registry: Optional[SharedCovarianceRegistry],
        last_completed_task_idx: int,
        task_names: List[str],
        acc_matrix: List[List[float]],
        task_logs: List[Dict[str, Any]],
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save complete continual learning state atomically after completing a task.
        Must be called AFTER `merge_after_task()` and `CovarianceCollector.finalize()`.
        """
        adapter_layers = get_adapter_layers(model)
        adapter_states = {
            name: layer.export_continual_state()
            for name, layer in adapter_layers.items()
        }

        payload: Dict[str, Any] = {
            "version": 1,
            "last_completed_task_idx": int(last_completed_task_idx),
            "task_names": list(task_names),
            "acc_matrix": [list(row) for row in acc_matrix],
            "task_logs": list(task_logs),
            "adapter_states": adapter_states,
            "registry_state": registry.state_dict() if registry is not None else None,
            "extra_state": extra_state or {},
        }

        tmp_path = self.latest_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, self.latest_path)

        if self.keep_per_task_history:
            hist_path = self.checkpoint_dir / f"cl_state_task_{last_completed_task_idx:02d}.pt"
            torch.save(payload, hist_path)

        return self.latest_path

    def load_if_exists(
        self,
        model: nn.Module,
        registry: Optional[SharedCovarianceRegistry],
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Restore model master weights, GPU weights (merged mode), and covariance registry
        from the latest checkpoint if present.

        Returns:
            Metadata dict (`last_completed_task_idx`, `acc_matrix`, `task_logs`, `extra_state`)
            or None if no checkpoint exists.
        """
        target = Path(checkpoint_path) if checkpoint_path is not None else self.latest_path
        if not target.is_file():
            return None

        payload = torch.load(target, map_location="cpu", weights_only=False)
        adapter_layers = get_adapter_layers(model)
        saved_adapters: Dict[str, Dict[str, torch.Tensor]] = payload["adapter_states"]

        missing = [k for k in adapter_layers if k not in saved_adapters]
        if missing:
            raise KeyError(
                f"Checkpoint {target} is missing adapter layers: {missing[:5]} (total {len(missing)})."
            )

        for name, layer in adapter_layers.items():
            layer.load_continual_state(saved_adapters[name])

        if registry is not None and payload.get("registry_state") is not None:
            registry.load_state_dict(payload["registry_state"])

        return {
            "last_completed_task_idx": int(payload["last_completed_task_idx"]),
            "task_names": list(payload["task_names"]),
            "acc_matrix": [list(row) for row in payload["acc_matrix"]],
            "task_logs": list(payload["task_logs"]),
            "extra_state": payload.get("extra_state", {}),
        }
