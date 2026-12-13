"""
Input covariance collection, trace normalization, and spectral soft projector computation.

Implements Pillar 1 of SNS-QuanTA (SNS_QuanTA_Proposal.md Section 4.1 & 5.1):
- Input-Sharing Covariance Registry: q_proj, k_proj, v_proj within the same Transformer
  attention block share a single C_cum (FP32 on CPU RAM) and a single forward hook,
  cutting covariance CPU RAM, projector GPU VRAM, and hook overhead by 2x-3x.
- Attention-mask aware token filtering: strictly excludes padding tokens while retaining
  all valid visual + text tokens (e.g., 576 visual tokens + text tokens in LLaVA-1.5-7B).
- Scale-Invariant Trace Normalization:
      C^(k) = (1 / N_k) * sum_n x_n x_n^T
      C_hat^(k) = (d_in / (tr(C^(k)) + eps)) * C^(k)
      C_cum_{t-1} = sum_{k=1}^{t-1} C_hat^(k)
- Top-r Symmetric Eigendecomposition (FP32):
      P_{t-1} = I - U_r diag(d_r) U_r^T,   d_i = sigma_i / (sigma_i + lambda_eff)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .sns_quanta_layer import SNSQuanTALinear


def build_llava_expanded_attention_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_token_index: int = 32000,
    num_image_tokens: int = 576,
) -> torch.Tensor:
    """
    Expand a text-level attention_mask `(B, L_text)` to match the post-vision-fusion
    sequence length `(B, L_expanded)` inside LLaVA-1.5-7B's LLM layers.

    Each `<image>` token placeholder (`input_ids == image_token_index`) is replaced by
    `num_image_tokens` valid (1) visual token positions.
    """
    if attention_mask.ndim != 2:
        raise ValueError(f"Expected 2D attention_mask, got shape {tuple(attention_mask.shape)}")

    batch_size, seq_len = input_ids.shape
    expanded_rows: List[torch.Tensor] = []
    max_len = 0

    for b in range(batch_size):
        ids_b = input_ids[b]
        mask_b = attention_mask[b].to(dtype=torch.bool)
        img_positions = (ids_b == image_token_index) & mask_b
        num_imgs = int(img_positions.sum().item())
        if num_imgs == 0 or (num_image_tokens > 1 and num_imgs >= num_image_tokens):
            # Either no image, or HF transformers >= 4.46 LlavaProcessor already expanded
            # `<image>` into `num_image_tokens` placeholder tokens inside `input_ids`.
            row = mask_b
        else:
            pieces: List[torch.Tensor] = []
            prev = 0
            for pos in torch.nonzero(img_positions, as_tuple=False).flatten().tolist():
                if pos > prev:
                    pieces.append(mask_b[prev:pos])
                pieces.append(torch.ones(num_image_tokens, dtype=torch.bool, device=mask_b.device))
                prev = pos + 1
            if prev < seq_len:
                pieces.append(mask_b[prev:])
            row = torch.cat(pieces, dim=0)
        expanded_rows.append(row)
        max_len = max(max_len, row.shape[0])

    # Pad shorter rows if samples in the same batch have different numbers of images
    out = torch.zeros((batch_size, max_len), dtype=torch.bool, device=attention_mask.device)
    for b, row in enumerate(expanded_rows):
        out[b, : row.shape[0]] = row
    return out


class SharedCovarianceRegistry:
    """
    Stores FP32 cumulative input covariance matrices `C_cum` on CPU RAM, indexed by
    `shared_input_group` (e.g. `vision_block_0_qkv` shared across q_proj/k_proj/v_proj).
    """

    def __init__(
        self,
        eps: float = 1e-6,
        trace_normalize: bool = True,
        projection_mode: str = "soft",
        time_scaling: str = "none",
    ):
        if projection_mode not in ("soft", "hard", "none"):
            raise ValueError(f"Unsupported projection_mode={projection_mode!r}")
        if time_scaling not in ("none", "linear", "sqrt"):
            raise ValueError(f"Unsupported time_scaling={time_scaling!r}")

        self.eps: float = float(eps)
        self.trace_normalize: bool = bool(trace_normalize)
        self.projection_mode: str = projection_mode
        self.time_scaling: str = time_scaling

        self._group_dims: Dict[str, int] = {}
        self._c_cum: Dict[str, torch.Tensor] = {}
        self._group_layers: Dict[str, List[str]] = {}
        self.num_tasks_accumulated: int = 0

    def register_layers(self, named_layers: Dict[str, SNSQuanTALinear]) -> None:
        """Register all SNSQuanTALinear layers and group them by `shared_input_group`."""
        for layer_name, layer in named_layers.items():
            group = layer.shared_input_group or layer_name
            d_in = layer.in_features
            if group in self._group_dims:
                if self._group_dims[group] != d_in:
                    raise ValueError(
                        f"Shared input group {group!r} has mismatched in_features: "
                        f"{self._group_dims[group]} vs {d_in} (layer {layer_name!r})."
                    )
                if layer_name not in self._group_layers[group]:
                    self._group_layers[group].append(layer_name)
            else:
                self._group_dims[group] = d_in
                self._group_layers[group] = [layer_name]
                self._c_cum[group] = torch.zeros((d_in, d_in), dtype=torch.float32, device="cpu")

    @property
    def groups(self) -> List[str]:
        return list(self._group_dims.keys())

    def get_group_for_layer(self, layer_name: str, layer: SNSQuanTALinear) -> str:
        return layer.shared_input_group or layer_name

    def get_group_layers(self, group: str) -> List[str]:
        return list(self._group_layers[group])

    def get_c_cum(self, group: str) -> torch.Tensor:
        return self._c_cum[group]

    @torch.no_grad()
    def init_pretrained_prior(
        self,
        named_layers: Dict[str, SNSQuanTALinear],
        beta: float = 0.1,
    ) -> None:
        """
        Optional Task-1 zero-shot protection prior (Proposal Section 8, Risk 2):
            C_cum_0[g] += beta * trace_norm(mean_{l in g} W_{0, l}^T W_{0, l})
        """
        if beta <= 0.0:
            return
        for group, layer_names in self._group_layers.items():
            d_in = self._group_dims[group]
            acc = torch.zeros((d_in, d_in), dtype=torch.float32, device="cpu")
            for lname in layer_names:
                w = named_layers[lname]._w_master_cpu
                acc.add_(w.T @ w)
            acc.div_(float(len(layer_names)))
            if self.trace_normalize:
                tr = float(torch.trace(acc).item())
                acc.mul_(d_in / (tr + self.eps))
            self._c_cum[group].add_(beta * acc)

    @torch.no_grad()
    def add_task_covariance(
        self,
        group: str,
        unnormalized_outer_sum: torch.Tensor,
        num_tokens: int,
    ) -> Dict[str, float]:
        """
        Normalize task covariance C^(k) and accumulate into CPU FP32 C_cum[group].

        Args:
            group: Shared input group name.
            unnormalized_outer_sum: FP32 tensor `(d_in, d_in)` equal to sum_n x_n x_n^T.
            num_tokens: Number of valid tokens N_k accumulated.

        Returns:
            Dictionary with raw trace and normalized trace diagnostics.
        """
        if num_tokens <= 0:
            raise ValueError(f"Cannot finalize covariance for group {group!r} with num_tokens={num_tokens}.")

        d_in = self._group_dims[group]
        c_task = unnormalized_outer_sum.to(device="cpu", dtype=torch.float32) / float(num_tokens)
        c_task = 0.5 * (c_task + c_task.T)
        if not torch.isfinite(c_task).all():
            raise RuntimeError(f"Non-finite covariance matrix accumulated for group {group!r}.")
        raw_trace = float(torch.trace(c_task).item())
        if not math.isfinite(raw_trace) or raw_trace < 0.0:
            raise RuntimeError(f"Invalid covariance trace ({raw_trace}) for group {group!r}.")

        if self.trace_normalize:
            scale = float(d_in) / (raw_trace + self.eps)
            c_hat = c_task * scale
        else:
            c_hat = c_task

        norm_trace = float(torch.trace(c_hat).item())
        self._c_cum[group].add_(c_hat)
        return {
            "raw_trace": raw_trace,
            "normalized_trace": norm_trace,
            "num_tokens": float(num_tokens),
        }

    def effective_damping(self, base_lambda: float, task_idx: int) -> float:
        """Compute lambda_eff for task `task_idx` (1-indexed, used when task_idx >= 2)."""
        past_tasks = max(1, task_idx - 1)
        if self.time_scaling == "linear":
            return base_lambda * float(past_tasks)
        if self.time_scaling == "sqrt":
            return base_lambda * math.sqrt(float(past_tasks))
        return base_lambda

    @torch.no_grad()
    def compute_projector(
        self,
        group: str,
        r_null: int,
        damping_lambda: float,
        task_idx: int = 2,
        eigh_device: str = "cpu",
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
        """
        Compute top-r eigendecomposition of C_cum[group] and construct Soft/Hard projector:
            U_r in R^{d_in x r},   d_r in R^r (descending eigenvalue order).

        Returns:
            (U_r_cpu, d_r_cpu, diagnostics)
        """
        if self.projection_mode == "none" or r_null <= 0:
            return None, None, {"active": False}

        c_mat = self._c_cum[group]
        d_in = c_mat.shape[0]
        if not torch.isfinite(c_mat).all():
            raise RuntimeError(f"Non-finite cumulative covariance C_cum detected for group {group!r}.")
        trace_val = float(torch.trace(c_mat).item())
        if (not math.isfinite(trace_val)) or trace_val <= 1e-12:
            # No covariance accumulated yet (e.g., Task 1 without prior)
            return None, None, {"active": False, "trace": trace_val}

        r = min(int(r_null), d_in)
        c_sym = 0.5 * (c_mat + c_mat.T)

        # Optionally offload single-matrix eigh to GPU for large 4096x4096 matrices (~40ms vs ~1.5s)
        target_dev = torch.device(eigh_device)
        try:
            evals, evecs = torch.linalg.eigh(c_sym.to(device=target_dev, dtype=torch.float32))
            evals = evals.to(device="cpu")
            evecs = evecs.to(device="cpu")
            if not (torch.isfinite(evals).all() and torch.isfinite(evecs).all()):
                raise RuntimeError("Non-finite eigh output on target device; retrying on CPU.")
        except RuntimeError:
            # Safe fallback to CPU if GPU is near capacity or cuSOLVER returns non-finite
            evals, evecs = torch.linalg.eigh(c_sym)

        evals_clamped = evals.clamp_min(0.0)
        total_energy = float(evals_clamped.sum().item())

        # Descending order: sigma_1 >= sigma_2 >= ... >= sigma_r
        sigma_r = evals_clamped[-r:].flip(0).contiguous()
        U_r = evecs[:, -r:].flip(1).contiguous()

        lambda_eff = self.effective_damping(damping_lambda, task_idx=task_idx)
        if self.projection_mode == "soft":
            if lambda_eff <= 0.0:
                d_r = torch.ones_like(sigma_r)
            else:
                d_r = sigma_r / (sigma_r + lambda_eff)
        elif self.projection_mode == "hard":
            d_r = torch.ones_like(sigma_r)
        else:  # pragma: no cover
            return None, None, {"active": False}

        top_energy = float(sigma_r.sum().item())
        energy_ratio = top_energy / max(total_energy, 1e-12)
        diagnostics = {
            "active": True,
            "r": r,
            "lambda_eff": lambda_eff,
            "trace": total_energy,
            "top_energy_ratio": energy_ratio,
            "sigma_max": float(sigma_r[0].item()),
            "sigma_min_r": float(sigma_r[-1].item()),
            "d_max": float(d_r[0].item()),
            "d_min": float(d_r[-1].item()),
            "eigenvalues_top16": [float(v) for v in sigma_r[: min(16, r)].tolist()],
        }
        return U_r, d_r, diagnostics

    @torch.no_grad()
    def compute_all_projectors(
        self,
        named_layers: Dict[str, SNSQuanTALinear],
        task_idx: int,
        eigh_device: str = "cpu",
    ) -> Tuple[Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]], Dict[str, Any]]:
        """
        Compute projectors once per shared_input_group and map them to each group.

        Returns:
            projectors_by_group: dict[group -> (U_r_cpu, d_r_cpu)]
            diagnostics_by_group: dict[group -> spectrum diagnostics]
        """
        projectors: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
        diagnostics: Dict[str, Any] = {}

        for group, layer_names in self._group_layers.items():
            rep_layer = named_layers[layer_names[0]]
            U_r, d_r, diag = self.compute_projector(
                group=group,
                r_null=rep_layer.r_null,
                damping_lambda=rep_layer.damping_lambda,
                task_idx=task_idx,
                eigh_device=eigh_device,
            )
            projectors[group] = (U_r, d_r)
            diagnostics[group] = diag

        return projectors, diagnostics

    def state_dict(self) -> Dict[str, Any]:
        return {
            "eps": self.eps,
            "trace_normalize": self.trace_normalize,
            "projection_mode": self.projection_mode,
            "time_scaling": self.time_scaling,
            "num_tasks_accumulated": self.num_tasks_accumulated,
            "group_dims": dict(self._group_dims),
            "group_layers": {k: list(v) for k, v in self._group_layers.items()},
            "c_cum": {k: v.clone() for k, v in self._c_cum.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.eps = float(state["eps"])
        self.trace_normalize = bool(state["trace_normalize"])
        self.projection_mode = str(state["projection_mode"])
        self.time_scaling = str(state["time_scaling"])
        self.num_tasks_accumulated = int(state["num_tasks_accumulated"])
        self._group_dims = dict(state["group_dims"])
        self._group_layers = {k: list(v) for k, v in state["group_layers"].items()}
        self._c_cum = {
            k: v.to(device="cpu", dtype=torch.float32).clone()
            for k, v in state["c_cum"].items()
        }


class CovarianceCollector:
    """
    Context-managed forward hook utility that collects input covariance C^(t) across
    all registered shared input groups while strictly respecting `attention_mask`
    and keeping all accumulators in CPU FP32 (zero persistent GPU VRAM overhead).

    Usage:
        with CovarianceCollector(registry, named_layers) as collector:
            for batch in repr_loader:
                collector.set_current_mask(valid_mask)   # Optional (B, L)
                model(**inputs)
            stats = collector.finalize()
    """

    def __init__(
        self,
        registry: SharedCovarianceRegistry,
        named_layers: Dict[str, SNSQuanTALinear],
        max_tokens_per_batch_chunk: int = 8192,
    ):
        self.registry = registry
        self.named_layers = named_layers
        self.max_tokens_per_batch_chunk = max_tokens_per_batch_chunk

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._task_accum: Dict[str, torch.Tensor] = {}
        self._token_counts: Dict[str, int] = {}
        self._current_mask: Optional[torch.Tensor] = None

    def set_current_mask(self, mask: Optional[torch.Tensor]) -> None:
        """
        Set the boolean/0-1 valid-token mask `(B, L)` for the upcoming forward pass.
        Tokens with `mask == 0` (padding) are excluded from covariance estimation.
        """
        if mask is None:
            self._current_mask = None
        else:
            self._current_mask = mask.detach().to(dtype=torch.bool)

    def _make_hook(self, group: str, d_in: int) -> Callable:
        def hook_fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...], _output: Any) -> None:
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return
            x_det = x.detach()
            if x_det.ndim == 2:
                # Shape (B, d_in)
                if self._current_mask is not None and self._current_mask.ndim == 1 and self._current_mask.shape[0] == x_det.shape[0]:
                    valid_mask = self._current_mask.to(device=x_det.device)
                    x_valid = x_det[valid_mask]
                else:
                    x_valid = x_det
            elif x_det.ndim >= 3:
                # Shape (B, L, d_in) or (..., d_in)
                if (
                    self._current_mask is not None
                    and self._current_mask.shape == x_det.shape[: self._current_mask.ndim]
                ):
                    valid_mask = self._current_mask.to(device=x_det.device)
                    x_valid = x_det[valid_mask]
                else:
                    x_valid = x_det.reshape(-1, d_in)
            else:
                return

            n_valid = int(x_valid.shape[0])
            if n_valid == 0:
                return

            # Compute outer product in chunks in strict FP32 (disabling AMP autocast so
            # `@` is never downcast to FP16, which overflows 65504 on deep CLIP ViT layers).
            chunk = self.max_tokens_per_batch_chunk
            valid_added = 0
            amp_device = x_valid.device.type if x_valid.device.type in ("cuda", "cpu") else "cpu"
            with torch.amp.autocast(device_type=amp_device, enabled=False):
                for start in range(0, n_valid, chunk):
                    x_chunk = x_valid[start : start + chunk].float()
                    finite_rows = torch.isfinite(x_chunk).all(dim=-1)
                    if not finite_rows.all():
                        x_chunk = x_chunk[finite_rows]
                    if x_chunk.shape[0] == 0:
                        continue
                    gram_cpu = (x_chunk.transpose(0, 1) @ x_chunk).to(device="cpu", dtype=torch.float32)
                    if torch.isfinite(gram_cpu).all():
                        self._task_accum[group].add_(gram_cpu)
                        valid_added += int(x_chunk.shape[0])
            self._token_counts[group] += valid_added

        return hook_fn

    def attach(self) -> "CovarianceCollector":
        """Attach one forward hook per shared input group."""
        self.remove()
        for group in self.registry.groups:
            layer_names = self.registry.get_group_layers(group)
            rep_layer = self.named_layers[layer_names[0]]
            d_in = rep_layer.in_features
            self._task_accum[group] = torch.zeros((d_in, d_in), dtype=torch.float32, device="cpu")
            self._token_counts[group] = 0
            handle = rep_layer.register_forward_hook(self._make_hook(group, d_in))
            self._handles.append(handle)
        return self

    def remove(self) -> None:
        """Detach all hooks and clear current mask."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_mask = None

    def finalize(self) -> Dict[str, Dict[str, float]]:
        """Normalize and commit all collected task covariances into the registry."""
        stats: Dict[str, Dict[str, float]] = {}
        missing_groups: List[str] = []
        for group, gram in self._task_accum.items():
            n_tok = self._token_counts[group]
            if n_tok > 0:
                stats[group] = self.registry.add_task_covariance(group, gram, n_tok)
            else:
                missing_groups.append(group)
        if missing_groups:
            raise RuntimeError(
                f"CovarianceCollector.finalize() collected 0 valid tokens for groups: {missing_groups}. "
                "Check for FP16 overflow or detached forward hooks."
            )
        self.registry.num_tasks_accumulated += 1
        self._task_accum.clear()
        self._token_counts.clear()
        return stats

    def __enter__(self) -> "CovarianceCollector":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()
