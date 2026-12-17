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
    `shared_input_group` (per-layer for exact GSW Q/K/V covariance on CLIP, or shared
    across `q_proj/k_proj/v_proj` when memory conservation is prioritized on large MLLMs).
    """

    def __init__(
        self,
        eps: float = 1e-6,
        trace_normalize: bool = True,
        projection_mode: str = "soft",
        time_scaling: str = "none",
        tail_floor_damping: bool = False,
        hard_core_energy: float = 0.0,
        hard_core_damping: float = 0.99,
        max_hard_core_ratio: float = 0.45,
        adaptive_damping: bool = False,
        open_ratio: float = 0.75,
        open_gain_threshold: float = 0.5,
    ):
        if projection_mode not in ("soft", "hard", "none"):
            raise ValueError(f"Unsupported projection_mode={projection_mode!r}")
        if time_scaling not in ("none", "linear", "sqrt"):
            raise ValueError(f"Unsupported time_scaling={time_scaling!r}")
        if not (0.0 <= float(hard_core_energy) < 1.0):
            raise ValueError(f"hard_core_energy must be in [0, 1), got {hard_core_energy!r}")
        if not (0.0 <= float(hard_core_damping) <= 1.0):
            raise ValueError(f"hard_core_damping must be in [0, 1], got {hard_core_damping!r}")
        if not (0.0 < float(max_hard_core_ratio) <= 1.0):
            raise ValueError(f"max_hard_core_ratio must be in (0, 1], got {max_hard_core_ratio!r}")
        if not (0.0 < float(open_ratio) < 1.0):
            raise ValueError(f"open_ratio must be in (0, 1), got {open_ratio!r}")
        if not (0.0 < float(open_gain_threshold) < 1.0):
            raise ValueError(f"open_gain_threshold must be in (0, 1), got {open_gain_threshold!r}")

        self.eps: float = float(eps)
        self.trace_normalize: bool = bool(trace_normalize)
        self.projection_mode: str = projection_mode
        self.time_scaling: str = time_scaling
        self.tail_floor_damping: bool = bool(tail_floor_damping)
        self.hard_core_energy: float = float(hard_core_energy)
        self.hard_core_damping: float = float(hard_core_damping)
        self.max_hard_core_ratio: float = float(max_hard_core_ratio)
        self.adaptive_damping: bool = bool(adaptive_damping)
        self.open_ratio: float = float(open_ratio)
        self.open_gain_threshold: float = float(open_gain_threshold)

        self._group_dims: Dict[str, int] = {}
        self._c_cum: Dict[str, torch.Tensor] = {}
        self._group_layers: Dict[str, List[str]] = {}
        # Per-layer pretrained principal subspaces W_p (d_in, p) & orthogonal complement Q_perp (d_in, d_in - p)
        self._pretrained_w_p: Dict[str, torch.Tensor] = {}
        self._pretrained_q_perp: Dict[str, torch.Tensor] = {}
        self._pretrained_energy_ratios: Dict[str, float] = {}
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

    @property
    def has_pretrained_subspaces(self) -> bool:
        return len(self._pretrained_w_p) > 0

    @torch.no_grad()
    def init_pretrained_subspaces(
        self,
        named_layers: Dict[str, SNSQuanTALinear],
        energy_ratio_vision: float = 0.85,
        energy_ratio_text: float = 0.20,
        default_energy_ratio: float = 0.0,
        svd_device: str = "cpu",
    ) -> Dict[str, int]:
        """
        Extract exact per-layer pretrained principal input subspaces W_p from W_0 = U S V^T:
            W_p = V[:, :p],  Q_perp = V[:, p:],   sum_{i=1}^p s_i^2 >= eps_w * ||W_0||_F^2.

        Guarantees exact zero perturbation on pretrained general knowledge (Delta_W_t @ W_p == 0)
        starting from Task 1, while confining past-task Tikhonov damping cleanly inside W_p^perp.
        """
        ranks: Dict[str, int] = {}
        target_dev = torch.device(svd_device)
        for lname, layer in named_layers.items():
            lname_l = lname.lower()
            if "text_model" in lname_l or ("transformer" in lname_l and "visual" not in lname_l):
                eps_w = float(energy_ratio_text)
            elif "vision_model" in lname_l or "visual" in lname_l:
                eps_w = float(energy_ratio_vision)
            else:
                eps_w = float(default_energy_ratio)

            if eps_w <= 0.0:
                continue
            eps_w = min(eps_w, 0.99)

            w0 = layer._w_master_cpu.to(device="cpu", dtype=torch.float32)
            d_in = w0.shape[1]
            try:
                _, s, Vh = torch.linalg.svd(w0.to(device=target_dev), full_matrices=True)
                s = s.to(device="cpu")
                Vh = Vh.to(device="cpu")
            except RuntimeError:
                _, s, Vh = torch.linalg.svd(w0, full_matrices=True)

            energies = s.pow(2)
            total_e = float(energies.sum().item())
            if total_e <= 1e-12:
                continue
            cum = torch.cumsum(energies, dim=0) / total_e
            p = int((cum < eps_w).sum().item()) + 1
            # Always keep at least max(8, d_in // 16) residual dimensions open for plasticity
            max_p = max(1, d_in - max(8, d_in // 16))
            p = max(1, min(p, max_p))

            self._pretrained_w_p[lname] = Vh[:p, :].T.contiguous()
            self._pretrained_q_perp[lname] = Vh[p:, :].T.contiguous()
            self._pretrained_energy_ratios[lname] = eps_w
            ranks[lname] = p
        return ranks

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
        num_tokens: float,
    ) -> Dict[str, float]:
        """
        Normalize task covariance C^(k) and accumulate into CPU FP32 C_cum[group].

        Args:
            group: Shared input group name.
            unnormalized_outer_sum: FP32 tensor `(d_in, d_in)` equal to sum_n w_n x_n x_n^T.
            num_tokens: Number of valid tokens N_k (or sum of Fisher weights) accumulated.

        Returns:
            Dictionary with raw trace and normalized trace diagnostics.
        """
        if num_tokens <= 0.0:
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

    def _compute_adaptive_lambda(
        self,
        base_lambda_eff: float,
        sigma_desc: torch.Tensor,
        total_energy: float,
        d_space: int,
    ) -> Tuple[float, float, int]:
        """
        Spectrum-Adaptive Openness-Guaranteed Spectral Damping (SNS-QuanTA++ v2.2):
        Guarantees quantitatively that at least `k_open = floor(open_ratio * d_space)`
        directions in the target space maintain pass-through gain
            a_i = 1 - d_i = lambda_eff / (sigma_i + lambda_eff) >= open_gain_threshold,
        preventing late-task plasticity collapse even under flat covariance spectra.

        Returns:
            (lambda_eff, lambda_open, max_core_open_cap)
        """
        k_open = int(math.floor(self.open_ratio * float(d_space)))
        if (not self.adaptive_damping) or self.projection_mode != "soft" or k_open <= 0 or d_space <= 0:
            return base_lambda_eff, 0.0, d_space

        # 0-indexed quantile boundary: indices [q_idx, d_space - 1] have length exactly k_open
        q_idx = d_space - k_open
        r = int(sigma_desc.numel())
        if q_idx < r:
            sigma_q = float(sigma_desc[q_idx].item())
        elif self.tail_floor_damping and r < d_space:
            tail_e = max(0.0, total_energy - float(sigma_desc.sum().item()))
            sigma_q = tail_e / float(d_space - r)
        else:
            # Truncated tail already has gain 1.0 >= open_gain_threshold
            sigma_q = 0.0

        # Tiny (1 + 1e-6) FP32 safety margin guarantees a_i >= tau_open without rounding boundary flips
        ratio = self.open_gain_threshold / (1.0 - self.open_gain_threshold)
        lambda_open = ratio * sigma_q * (1.0 + 1e-6) if sigma_q > 0.0 else 0.0
        lambda_eff = max(base_lambda_eff, lambda_open)
        max_core_open_cap = max(0, d_space - k_open)
        return lambda_eff, lambda_open, max_core_open_cap

    def _apply_hybrid_hard_core(
        self,
        sigma: torch.Tensor,
        d_vec: torch.Tensor,
        total_energy: float,
        d_space: int,
        max_core_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, int]:
        """
        Hybrid Hard-Core / Soft-Tail Spectral Gate (SNS-QuanTA++):
        Enforces near-hard damping (`>= hard_core_damping`) on the compact dominant
        sensitivity-weighted core covering up to `hard_core_energy` (subject to the hard cap
        `max_hard_core_ratio * d_space`, and never overlapping the `k_open` openness-guaranteed
        tail when `adaptive_damping=True`).
        """
        if (
            self.projection_mode != "soft"
            or self.hard_core_energy <= 0.0
            or sigma.numel() == 0
            or total_energy <= 1e-12
        ):
            return d_vec, 0

        cum = torch.cumsum(sigma, dim=0) / total_energy
        m_core = int((cum < self.hard_core_energy).sum().item()) + 1
        max_core = max(1, int(math.floor(self.max_hard_core_ratio * float(d_space))))
        if max_core_override is not None:
            max_core = min(max_core, int(max_core_override))
        if max_core <= 0:
            return d_vec, 0
        m_core = min(m_core, max_core, int(sigma.numel()))
        d_out = d_vec.clone()
        d_out[:m_core] = torch.clamp(d_out[:m_core], min=self.hard_core_damping)
        return d_out, m_core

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

        lambda_base = self.effective_damping(damping_lambda, task_idx=task_idx)
        lambda_eff, lambda_open, max_core_cap = self._compute_adaptive_lambda(
            lambda_base, sigma_r, total_energy, d_in
        )
        if self.projection_mode == "soft":
            if lambda_eff <= 0.0:
                d_r = torch.ones_like(sigma_r)
            else:
                d_r = sigma_r / (sigma_r + lambda_eff)
        elif self.projection_mode == "hard":
            d_r = torch.ones_like(sigma_r)
        else:  # pragma: no cover
            return None, None, {"active": False}

        d_r, m_hard_core = self._apply_hybrid_hard_core(
            sigma_r, d_r, total_energy, d_in, max_core_override=max_core_cap if self.adaptive_damping else None
        )

        top_energy = float(sigma_r.sum().item())
        energy_ratio = top_energy / max(total_energy, 1e-12)
        d_tail = 0.0
        tail_energy = max(0.0, total_energy - top_energy)
        if self.tail_floor_damping and self.projection_mode == "soft" and r < d_in and lambda_eff > 0.0:
            sigma_tail = tail_energy / float(d_in - r)
            d_tail = float(sigma_tail / (sigma_tail + lambda_eff))

        g_r = 1.0 - d_r
        g_tail = 1.0 - d_tail
        leak_energy = float((sigma_r * g_r.pow(2)).sum().item()) + tail_energy * (g_tail * g_tail)
        energy_leakage_ratio = leak_energy / max(total_energy, 1e-12)
        free_dims_gt05 = int((g_r > 0.5).sum().item()) + ((d_in - r) if g_tail > 0.5 else 0)
        free_dims_open = int((g_r >= self.open_gain_threshold - 1e-6).sum().item()) + (
            (d_in - r) if g_tail >= self.open_gain_threshold - 1e-6 else 0
        )

        diagnostics = {
            "active": True,
            "r": r,
            "m_hard_core": m_hard_core,
            "full_spectrum": bool(r >= d_in),
            "lambda_base": lambda_base,
            "lambda_open": lambda_open,
            "lambda_eff": lambda_eff,
            "trace": total_energy,
            "top_energy_ratio": energy_ratio,
            "energy_leakage_ratio": energy_leakage_ratio,
            "free_dims_gt05": free_dims_gt05,
            "free_dims_open": free_dims_open,
            "open_fraction": float(free_dims_open) / float(max(d_in, 1)),
            "d_tail": d_tail,
            "sigma_max": float(sigma_r[0].item()),
            "sigma_min_r": float(sigma_r[-1].item()),
            "d_max": float(d_r[0].item()),
            "d_min": float(d_r[-1].item()),
            "eigenvalues_top16": [float(v) for v in sigma_r[: min(16, r)].tolist()],
        }
        return U_r, d_r, diagnostics

    @torch.no_grad()
    def compute_layer_projector(
        self,
        layer_name: str,
        group: str,
        r_null: int,
        damping_lambda: float,
        task_idx: int = 2,
        eigh_device: str = "cpu",
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float, Dict[str, Any]]:
        """
        Compute the exact Dual-Subspace Constrained Tikhonov Projector for `layer_name`:
            P_uni = P_W * lambda * (P_W C_cum P_W + lambda I)^{-1} * P_W
        where P_W = I - W_p W_p^T enforces exact zero perturbation on pretrained W_p
        from Task 1 onward, and residual directions in W_p^perp are attenuated smoothly
        via full-spectrum (or tail-floor) Tikhonov damping.

        Falls back seamlessly to standard `compute_projector(group)` when no W_p is registered.
        """
        if self.projection_mode == "none" or r_null <= 0:
            return None, None, 0.0, {"active": False}

        w_p = self._pretrained_w_p.get(layer_name)
        q_perp = self._pretrained_q_perp.get(layer_name)
        if w_p is None or q_perp is None:
            U_r, d_r, diag = self.compute_projector(
                group=group,
                r_null=r_null,
                damping_lambda=damping_lambda,
                task_idx=task_idx,
                eigh_device=eigh_device,
            )
            return U_r, d_r, float(diag.get("d_tail", 0.0)), diag

        p = w_p.shape[1]
        d_res = q_perp.shape[1]
        c_mat = self._c_cum[group]
        if not torch.isfinite(c_mat).all():
            raise RuntimeError(f"Non-finite cumulative covariance C_cum detected for group {group!r}.")
        trace_val = float(torch.trace(c_mat).item())

        # Task 1 (no past-task covariance yet): project out exact pretrained W_p only
        if (not math.isfinite(trace_val)) or trace_val <= 1e-12 or d_res == 0:
            d_wp = torch.ones(p, dtype=torch.float32)
            return w_p, d_wp, 0.0, {
                "active": True,
                "mode": "dual_subspace_task1",
                "p_pretrained": p,
                "r": p,
                "d_tail": 0.0,
                "top_energy_ratio": 1.0,
                "trace": trace_val,
            }

        # Project C_cum strictly into W_p^perp via Q_perp^T C Q_perp (exact orthogonality, no zero-mode mixing)
        c_sym = 0.5 * (c_mat + c_mat.T)
        c_small = q_perp.T @ (c_sym @ q_perp)
        c_small = 0.5 * (c_small + c_small.T)

        target_dev = torch.device(eigh_device)
        try:
            evals, evecs_small = torch.linalg.eigh(c_small.to(device=target_dev, dtype=torch.float32))
            evals = evals.to(device="cpu")
            evecs_small = evecs_small.to(device="cpu")
            if not (torch.isfinite(evals).all() and torch.isfinite(evecs_small).all()):
                raise RuntimeError("Non-finite eigh output on target device; retrying on CPU.")
        except RuntimeError:
            evals, evecs_small = torch.linalg.eigh(c_small)

        evals_clamped = evals.clamp_min(0.0)
        res_total_energy = float(evals_clamped.sum().item())

        # Full-spectrum if r_null >= d_in (or >= d_res); otherwise top-r_res + optional tail floor
        r_res = min(int(r_null), d_res)
        sigma_res = evals_clamped[-r_res:].flip(0).contiguous()
        Z_res = evecs_small[:, -r_res:].flip(1).contiguous()
        V_res = (q_perp @ Z_res).contiguous()

        lambda_base = self.effective_damping(damping_lambda, task_idx=task_idx)
        lambda_eff, lambda_open, max_core_cap = self._compute_adaptive_lambda(
            lambda_base, sigma_res, res_total_energy, d_res
        )
        if self.projection_mode == "soft":
            if lambda_eff <= 0.0:
                d_res_vec = torch.ones_like(sigma_res)
            else:
                d_res_vec = sigma_res / (sigma_res + lambda_eff)
        else:  # hard
            d_res_vec = torch.ones_like(sigma_res)

        d_res_vec, m_hard_core = self._apply_hybrid_hard_core(
            sigma_res,
            d_res_vec,
            res_total_energy,
            d_res,
            max_core_override=max_core_cap if self.adaptive_damping else None,
        )

        top_res_energy = float(sigma_res.sum().item())
        d_tail = 0.0
        tail_e = max(0.0, res_total_energy - top_res_energy)
        if self.tail_floor_damping and self.projection_mode == "soft" and r_res < d_res and lambda_eff > 0.0:
            sigma_tail = tail_e / float(d_res - r_res)
            d_tail = float(sigma_tail / (sigma_tail + lambda_eff))

        # Combine mutually orthogonal bases: U_uni = [W_p, V_res], d_uni = [1_p, d_res]
        U_uni = torch.cat([w_p, V_res], dim=1).contiguous()
        d_uni = torch.cat([torch.ones(p, dtype=torch.float32), d_res_vec], dim=0).contiguous()

        g_res = 1.0 - d_res_vec
        g_tail = 1.0 - d_tail
        leak_e = float((sigma_res * g_res.pow(2)).sum().item()) + tail_e * (g_tail * g_tail)
        energy_leakage_ratio = leak_e / max(res_total_energy, 1e-12)
        free_dims_gt05 = int((g_res > 0.5).sum().item()) + ((d_res - r_res) if g_tail > 0.5 else 0)
        free_dims_open = int((g_res >= self.open_gain_threshold - 1e-6).sum().item()) + (
            (d_res - r_res) if g_tail >= self.open_gain_threshold - 1e-6 else 0
        )

        res_energy_ratio = top_res_energy / max(res_total_energy, 1e-12)
        diagnostics = {
            "active": True,
            "mode": "dual_subspace_tikhonov",
            "p_pretrained": p,
            "r_res": r_res,
            "r": p + r_res,
            "m_hard_core": m_hard_core,
            "full_spectrum": bool(r_res >= d_res),
            "lambda_base": lambda_base,
            "lambda_open": lambda_open,
            "lambda_eff": lambda_eff,
            "trace": res_total_energy,
            "top_energy_ratio": res_energy_ratio,
            "energy_leakage_ratio": energy_leakage_ratio,
            "free_dims_gt05": free_dims_gt05,
            "free_dims_open": free_dims_open,
            "open_fraction": float(free_dims_open) / float(max(d_res, 1)),
            "d_tail": d_tail,
            "sigma_max": float(sigma_res[0].item()) if r_res > 0 else 0.0,
            "sigma_min_r": float(sigma_res[-1].item()) if r_res > 0 else 0.0,
            "d_max": float(d_res_vec[0].item()) if r_res > 0 else 1.0,
            "d_min": float(d_res_vec[-1].item()) if r_res > 0 else 1.0,
        }
        return U_uni, d_uni, d_tail, diagnostics

    @torch.no_grad()
    def compute_all_layer_projectors(
        self,
        named_layers: Dict[str, SNSQuanTALinear],
        task_idx: int,
        eigh_device: str = "cpu",
    ) -> Tuple[Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]], Dict[str, Any]]:
        """
        Compute per-layer projectors `(U_r_cpu, d_r_cpu, d_tail)`.
        Shares group eigendecomposition automatically for layers without per-layer W_p.
        """
        projectors: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]] = {}
        diagnostics: Dict[str, Any] = {}
        group_cache: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float, Dict[str, Any]]] = {}

        for lname, layer in named_layers.items():
            group = self.get_group_for_layer(lname, layer)
            if lname in self._pretrained_w_p:
                U_r, d_r, d_tail, diag = self.compute_layer_projector(
                    layer_name=lname,
                    group=group,
                    r_null=layer.r_null,
                    damping_lambda=layer.damping_lambda,
                    task_idx=task_idx,
                    eigh_device=eigh_device,
                )
            else:
                if group not in group_cache:
                    U_g, d_g, diag_g = self.compute_projector(
                        group=group,
                        r_null=layer.r_null,
                        damping_lambda=layer.damping_lambda,
                        task_idx=task_idx,
                        eigh_device=eigh_device,
                    )
                    group_cache[group] = (U_g, d_g, float(diag_g.get("d_tail", 0.0)), diag_g)
                U_r, d_r, d_tail, diag = group_cache[group]
            projectors[lname] = (U_r, d_r, d_tail)
            diagnostics[lname] = diag

        return projectors, diagnostics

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
            "tail_floor_damping": self.tail_floor_damping,
            "hard_core_energy": self.hard_core_energy,
            "hard_core_damping": self.hard_core_damping,
            "max_hard_core_ratio": self.max_hard_core_ratio,
            "adaptive_damping": self.adaptive_damping,
            "open_ratio": self.open_ratio,
            "open_gain_threshold": self.open_gain_threshold,
            "num_tasks_accumulated": self.num_tasks_accumulated,
            "group_dims": dict(self._group_dims),
            "group_layers": {k: list(v) for k, v in self._group_layers.items()},
            "c_cum": {k: v.clone() for k, v in self._c_cum.items()},
            "pretrained_w_p": {k: v.clone() for k, v in self._pretrained_w_p.items()},
            "pretrained_q_perp": {k: v.clone() for k, v in self._pretrained_q_perp.items()},
            "pretrained_energy_ratios": dict(self._pretrained_energy_ratios),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.eps = float(state["eps"])
        self.trace_normalize = bool(state["trace_normalize"])
        self.projection_mode = str(state["projection_mode"])
        self.time_scaling = str(state["time_scaling"])
        self.tail_floor_damping = bool(state.get("tail_floor_damping", False))
        self.hard_core_energy = float(state.get("hard_core_energy", 0.0))
        self.hard_core_damping = float(state.get("hard_core_damping", 0.99))
        self.max_hard_core_ratio = float(state.get("max_hard_core_ratio", 0.45))
        self.adaptive_damping = bool(state.get("adaptive_damping", False))
        self.open_ratio = float(state.get("open_ratio", 0.75))
        self.open_gain_threshold = float(state.get("open_gain_threshold", 0.5))
        self.num_tasks_accumulated = int(state["num_tasks_accumulated"])
        self._group_dims = dict(state["group_dims"])
        self._group_layers = {k: list(v) for k, v in state["group_layers"].items()}
        self._c_cum = {
            k: v.to(device="cpu", dtype=torch.float32).clone()
            for k, v in state["c_cum"].items()
        }
        self._pretrained_w_p = {
            k: v.to(device="cpu", dtype=torch.float32).clone()
            for k, v in state.get("pretrained_w_p", {}).items()
        }
        self._pretrained_q_perp = {
            k: v.to(device="cpu", dtype=torch.float32).clone()
            for k, v in state.get("pretrained_q_perp", {}).items()
        }
        self._pretrained_energy_ratios = dict(state.get("pretrained_energy_ratios", {}))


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


class FisherCovarianceCollector:
    """
    Gradient-Sensitivity-Weighted (GSW / Fisher-Inspired) Activation Covariance Collector:
        C_GSW^(t)[g] = (1 / sum w_n) * sum_{n in valid} w_n * x_n x_n^T,
        where w_n = || dL / dy_n ||_2^2 (or w_n = 1[|| dL / dy_n ||_2^2 > 0] when `binary_mask=True`
        for the Masked-Covariance ablation baseline).

    Mathematical grounding (Cauchy-Schwarz upper bound):
        sum_n (g_n^T Delta_W x_n)^2 <= (sum_n w_n) * tr(Delta_W C_GSW^(t) Delta_W^T),
    so minimizing/damping tr(Delta_W C_GSW Delta_W^T) directly upper-bounds the sum of squared
    first-order per-token loss perturbations while strictly zeroing discarded tokens (e.g., 196/197
    non-[CLS] patches in CLIP ViT Block 11 out_proj/q_proj and non-[EOS] tokens in Text Block 11).

    Implementation guarantees (v2.2):
    - Exact global relative weighting across batches and (when shared) across Q/K/V via online
      max-scale rescaling (zero FP32 overflow/underflow without distorting batch/layer ratios).
    - Graceful fallback to unweighted input covariance if all token gradients vanish (`all w_n == 0`).
    - Zero parameter gradients allocated (runs on merged weights with input/embedding grads enabled).
    """

    def __init__(
        self,
        registry: SharedCovarianceRegistry,
        named_layers: Dict[str, SNSQuanTALinear],
        max_tokens_per_batch_chunk: int = 8192,
        fallback_to_input: bool = True,
        binary_mask: bool = False,
    ):
        self.registry = registry
        self.named_layers = named_layers
        self.max_tokens_per_batch_chunk = max_tokens_per_batch_chunk
        self.fallback_to_input = bool(fallback_to_input)
        self.binary_mask = bool(binary_mask)

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._task_accum: Dict[str, torch.Tensor] = {}
        self._weight_sums: Dict[str, float] = {}
        self._weight_scales: Dict[str, float] = {}
        self._fallback_accum: Dict[str, torch.Tensor] = {}
        self._fallback_counts: Dict[str, int] = {}
        self._current_mask: Optional[torch.Tensor] = None

    def set_current_mask(self, mask: Optional[torch.Tensor]) -> None:
        if mask is None:
            self._current_mask = None
        else:
            self._current_mask = mask.detach().to(dtype=torch.bool)

    @staticmethod
    def _flatten_valid_pair(
        x_det: torch.Tensor,
        grad_det: torch.Tensor,
        mask_snap: Optional[torch.Tensor],
        d_in: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_out = grad_det.shape[-1]
        if x_det.ndim == 2:
            if mask_snap is not None and mask_snap.ndim == 1 and mask_snap.shape[0] == x_det.shape[0]:
                vm = mask_snap.to(device=x_det.device)
                return x_det[vm], grad_det[vm]
            return x_det, grad_det
        if x_det.ndim >= 3:
            if mask_snap is not None and mask_snap.shape == x_det.shape[: mask_snap.ndim]:
                vm = mask_snap.to(device=x_det.device)
                return x_det[vm], grad_det[vm]
            return x_det.reshape(-1, d_in), grad_det.reshape(-1, d_out)
        return x_det.new_empty((0, d_in)), grad_det.new_empty((0, d_out))

    def _accumulate_unweighted_fallback(
        self,
        group: str,
        x_det: torch.Tensor,
        mask_snap: Optional[torch.Tensor],
        d_in: int,
    ) -> None:
        if not self.fallback_to_input:
            return
        if x_det.ndim == 2:
            if mask_snap is not None and mask_snap.ndim == 1 and mask_snap.shape[0] == x_det.shape[0]:
                x_valid = x_det[mask_snap.to(device=x_det.device)]
            else:
                x_valid = x_det
        elif x_det.ndim >= 3:
            if mask_snap is not None and mask_snap.shape == x_det.shape[: mask_snap.ndim]:
                x_valid = x_det[mask_snap.to(device=x_det.device)]
            else:
                x_valid = x_det.reshape(-1, d_in)
        else:
            return
        n_valid = int(x_valid.shape[0])
        if n_valid == 0:
            return
        amp_device = x_valid.device.type if x_valid.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            for start in range(0, n_valid, self.max_tokens_per_batch_chunk):
                xc = x_valid[start : start + self.max_tokens_per_batch_chunk].float()
                fin = torch.isfinite(xc).all(dim=-1)
                if not fin.all():
                    xc = xc[fin]
                if xc.shape[0] == 0:
                    continue
                gram_cpu = (xc.transpose(0, 1) @ xc).to(device="cpu", dtype=torch.float32)
                if torch.isfinite(gram_cpu).all():
                    self._fallback_accum[group].add_(gram_cpu)
                    self._fallback_counts[group] += int(xc.shape[0])

    def _make_forward_hook(self, group: str, d_in: int, is_group_rep: bool) -> Callable:
        def hook_fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x_det = inputs[0].detach()
            mask_snap = self._current_mask

            if isinstance(output, torch.Tensor) and output.requires_grad:
                x_box = [x_det]

                def _grad_hook(grad_out: torch.Tensor) -> None:
                    if not x_box:
                        return
                    x_saved = x_box.pop()
                    g_det = grad_out.detach()
                    if g_det.shape[:-1] != x_saved.shape[:-1]:
                        return
                    x_valid, g_valid = self._flatten_valid_pair(x_saved, g_det, mask_snap, d_in)
                    n_valid = int(x_valid.shape[0])
                    if n_valid == 0:
                        return

                    amp_device = x_valid.device.type if x_valid.device.type in ("cuda", "cpu") else "cpu"
                    with torch.amp.autocast(device_type=amp_device, enabled=False):
                        g_f32 = g_valid.float()
                        w_raw = torch.sum(g_f32 * g_f32, dim=-1)
                        fin_w = torch.isfinite(w_raw) & (w_raw > 0.0)
                        if not fin_w.any():
                            if is_group_rep:
                                self._accumulate_unweighted_fallback(group, x_saved, mask_snap, d_in)
                            return

                        if self.binary_mask:
                            # Masked Covariance baseline: w_n = 1[||g_n||_2^2 > 0] (drops discarded
                            # tokens without gradient-magnitude weighting).
                            w_scaled = fin_w.to(dtype=torch.float32)
                        else:
                            # Exact online max-scale rescaling: preserves exact global ratios w_n / sum(w)
                            # across all batches and (if shared) across Q/K/V without FP32 underflow/overflow.
                            batch_max = float(w_raw[fin_w].max().item())
                            if not math.isfinite(batch_max) or batch_max <= 0.0:
                                if is_group_rep:
                                    self._accumulate_unweighted_fallback(group, x_saved, mask_snap, d_in)
                                return
                            cur_scale = self._weight_scales[group]
                            if cur_scale <= 0.0:
                                self._weight_scales[group] = batch_max
                                cur_scale = batch_max
                            elif batch_max > cur_scale:
                                ratio = cur_scale / batch_max
                                self._task_accum[group].mul_(ratio)
                                self._weight_sums[group] *= ratio
                                self._weight_scales[group] = batch_max
                                cur_scale = batch_max
                            w_scaled = torch.where(fin_w, w_raw / cur_scale, torch.zeros_like(w_raw))

                        chunk = self.max_tokens_per_batch_chunk
                        w_added = 0.0
                        for start in range(0, n_valid, chunk):
                            xc = x_valid[start : start + chunk].float()
                            wc = w_scaled[start : start + chunk]
                            keep = (wc > 0.0) & torch.isfinite(xc).all(dim=-1) & torch.isfinite(wc)
                            if not keep.any():
                                continue
                            xc = xc[keep]
                            wc = wc[keep]
                            xw = xc * wc.sqrt().unsqueeze(-1)
                            gram_cpu = (xw.transpose(0, 1) @ xw).to(device="cpu", dtype=torch.float32)
                            if torch.isfinite(gram_cpu).all():
                                self._task_accum[group].add_(gram_cpu)
                                w_added += float(wc.sum().item())
                        self._weight_sums[group] += w_added

                output.register_hook(_grad_hook)
            elif is_group_rep:
                self._accumulate_unweighted_fallback(group, x_det, mask_snap, d_in)

        return hook_fn

    def attach(self) -> "FisherCovarianceCollector":
        """Attach forward+tensor-grad hooks across all layers in every registered group."""
        self.remove()
        for group in self.registry.groups:
            layer_names = self.registry.get_group_layers(group)
            rep_layer = self.named_layers[layer_names[0]]
            d_in = rep_layer.in_features
            self._task_accum[group] = torch.zeros((d_in, d_in), dtype=torch.float32, device="cpu")
            self._weight_sums[group] = 0.0
            self._weight_scales[group] = 0.0
            self._fallback_accum[group] = torch.zeros((d_in, d_in), dtype=torch.float32, device="cpu")
            self._fallback_counts[group] = 0
            for idx, lname in enumerate(layer_names):
                layer = self.named_layers[lname]
                handle = layer.register_forward_hook(
                    self._make_forward_hook(group, d_in, is_group_rep=(idx == 0))
                )
                self._handles.append(handle)
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_mask = None

    def finalize(self) -> Dict[str, Dict[str, float]]:
        """Normalize and commit all collected causal Fisher task covariances into the registry."""
        stats: Dict[str, Dict[str, float]] = {}
        missing_groups: List[str] = []
        for group, gram in self._task_accum.items():
            w_sum = self._weight_sums[group]
            if w_sum > 0.0:
                st = self.registry.add_task_covariance(group, gram, w_sum)
                st["fisher_weighted"] = 1.0
                stats[group] = st
            elif self.fallback_to_input and self._fallback_counts[group] > 0:
                st = self.registry.add_task_covariance(
                    group, self._fallback_accum[group], float(self._fallback_counts[group])
                )
                st["fisher_weighted"] = 0.0
                stats[group] = st
            else:
                missing_groups.append(group)
        if missing_groups:
            raise RuntimeError(
                f"FisherCovarianceCollector.finalize() collected 0 causal weight for groups: {missing_groups}."
            )
        self.registry.num_tasks_accumulated += 1
        self._task_accum.clear()
        self._weight_sums.clear()
        self._weight_scales.clear()
        self._fallback_accum.clear()
        self._fallback_counts.clear()
        return stats

    def __enter__(self) -> "FisherCovarianceCollector":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()
