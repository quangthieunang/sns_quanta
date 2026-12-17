"""
Core SNSQuanTALinear layer implementing Spectral Input Null-Space QuanTA.

Implements all three mathematical pillars from SNS_QuanTA_Proposal.md:
1. Scale-Invariant Soft Input Null-Space Projection in O(d_in * r) on GPU:
       x_proj = x - ((x @ U_r) * d_r) @ U_r.T
2. Pre-merged Initialization & Lossless Weight Merging (0% inference overhead):
       W'_{t-1} = W_{t-1} - alpha * (S_t - (S_t @ U_r) * d_r @ U_r.T)
       y = W'_{t-1} x + alpha * T_{theta, t}(x_proj)
       W_t = W_{t-1} + alpha * (Delta_T_t - (Delta_T_t @ U_r) * d_r @ U_r.T)
   with CPU FP32 master weight (`_w_master_cpu`) eliminating FP16/BF16 rounding drift.
3. Tensor-Anchor Regularization computed directly on local gate tensors:
       L_anchor = (mu / 2) * sum_alpha || T^{(alpha)} - S^{(alpha)} ||_F^2

Also supports:
- Dual-Path Auto-Dispatch: for large token counts M >= materialize_threshold (e.g. LLaVA),
  materializes T_full with autograd intact and dispatches a single Tensor Core GEMM.
- Vanilla QuanTA mode (no null-space projection) & Hard Projection ablation mode.
- FP16 + GradScaler (T4/P100) and BF16 (L4/A100) mixed-precision compatibility:
  trainable gate tensors always remain FP32 while base weights and projectors run in model dtype.
"""

from __future__ import annotations

import math
from math import prod
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quanta_einsum import QuantaEinsumEngine


def auto_factorize_dim(dim: int, num_dims: int = 4) -> List[int]:
    """
    Return standard QuanTA factorizations for common Transformer hidden sizes,
    or a balanced near-equal factorization whose product >= dim.
    """
    presets: Dict[Tuple[int, int], List[int]] = {
        (768, 4): [8, 6, 4, 4],
        (1024, 4): [8, 8, 4, 4],
        (4096, 4): [16, 8, 8, 4],
        (4096, 3): [16, 16, 16],
        (512, 4): [8, 4, 4, 4],
        (256, 4): [4, 4, 4, 4],
        (128, 4): [4, 4, 4, 2],
        (64, 4): [4, 4, 2, 2],
        (32, 4): [4, 2, 2, 2],
        (16, 4): [2, 2, 2, 2],
    }
    if (dim, num_dims) in presets:
        return list(presets[(dim, num_dims)])

    # Greedy prime factorization into `num_dims` balanced factors if exact
    factors = [1] * num_dims
    rem = dim
    p = 2
    primes: List[int] = []
    while p * p <= rem:
        while rem % p == 0:
            primes.append(p)
            rem //= p
        p += 1
    if rem > 1:
        primes.append(rem)

    for prime in sorted(primes, reverse=True):
        min_idx = min(range(num_dims), key=lambda i: factors[i])
        factors[min_idx] *= prime
    factors.sort(reverse=True)
    if prod(factors) == dim and all(f >= 2 for f in factors):
        return factors

    # Fallback: ceiling root
    root = max(2, math.ceil(dim ** (1.0 / num_dims)))
    return [root] * num_dims


class SNSQuanTALinear(nn.Linear):
    """
    Architecture-agnostic drop-in replacement for `nn.Linear` implementing SNS-QuanTA.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        per_dim_features: Optional[Sequence[int]] = None,
        alpha: float = 1.0,
        r_null: int = 192,
        damping_lambda: float = 1.0,
        quanta_dropout: float = 0.0,
        bias: bool = True,
        shared_input_group: Optional[str] = None,
        fp32_master: bool = True,
        materialize_threshold: int = 2048,
        use_opt_einsum: bool = True,
        init_mode: str = "kaiming",
        merge_denoising_energy: float = 1.0,
        merge_denoising_mode: str = "hard",
        dense_projector_max_dim: int = 1024,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if init_mode not in ("kaiming", "orthogonal"):
            raise ValueError(f"Unsupported init_mode={init_mode!r}. Expected 'kaiming' or 'orthogonal'.")
        if merge_denoising_mode not in ("hard", "garrote", "soft_svt"):
            raise ValueError(
                f"Unsupported merge_denoising_mode={merge_denoising_mode!r}. Expected 'hard', 'garrote', or 'soft_svt'."
            )

        if per_dim_features is None:
            per_dim_features = auto_factorize_dim(max(in_features, out_features), num_dims=4)
        self.per_dim_features: Tuple[int, ...] = tuple(int(d) for d in per_dim_features)
        self.N: int = len(self.per_dim_features)
        self.total_features: int = prod(self.per_dim_features)
        if self.total_features < max(in_features, out_features):
            raise ValueError(
                f"prod(per_dim_features)={self.total_features} must be >= "
                f"max(in_features={in_features}, out_features={out_features})."
            )

        self.alpha: float = float(alpha)
        self.r_null: int = int(r_null)
        self.damping_lambda: float = float(damping_lambda)
        self.shared_input_group: Optional[str] = shared_input_group
        self.fp32_master: bool = bool(fp32_master)
        self.materialize_threshold: int = int(materialize_threshold)
        self.use_opt_einsum: bool = bool(use_opt_einsum)
        self.init_mode: str = str(init_mode)
        self.merge_denoising_energy: float = float(merge_denoising_energy)
        self.merge_denoising_mode: str = str(merge_denoising_mode)
        self.dense_projector_max_dim: int = int(dense_projector_max_dim)
        self.d_tail: float = 0.0

        self.quanta_dropout = nn.Dropout(p=quanta_dropout) if quanta_dropout > 0.0 else nn.Identity()

        # Shared einsum engine cached per factorization
        self.einsum_engine = QuantaEinsumEngine.get_shared(self.per_dim_features)
        self.axis_pairs: List[Tuple[int, int]] = self.einsum_engine.axis_pairs
        self._gate_keys: List[str] = [f"{d1}_{d2}" for d1, d2 in self.axis_pairs]

        # 1. Master FP32 weight strictly on CPU RAM (prevents FP16/BF16 drift across tasks)
        self._w_master_cpu: torch.Tensor = (
            self.weight.detach().to(device="cpu", dtype=torch.float32).clone()
        )

        # 2. Trainable QuanTA tensors {T^(a)} (always FP32 for AMP GradScaler stability)
        #    and frozen anchor tensors {S^(a)} (FP32 non-persistent buffers)
        self.quanta_weights = nn.ParameterDict()
        for key, shape in zip(self._gate_keys, self.einsum_engine.tensor_shapes):
            param = nn.Parameter(
                torch.empty(shape, device=self.weight.device, dtype=torch.float32),
                requires_grad=True,
            )
            self.quanta_weights[key] = param
            self.register_buffer(
                f"anchor_{key}",
                torch.empty(shape, device=self.weight.device, dtype=torch.float32),
                persistent=False,
            )

        # 3. GPU Soft-Projector buffers — either precomputed dense P_proj (d_in x d_in) for
        #    compact dims (d_in <= dense_projector_max_dim, e.g. CLIP 512/768 -> single GEMM,
        #    r_null-independent speed) or low-rank (U_r, d_r) for huge dims (e.g. LLaVA 4096).
        self.register_buffer("U_r", None, persistent=False)
        self.register_buffer("d_r", None, persistent=False)
        self.register_buffer("P_proj", None, persistent=False)

        # Freeze base linear parameters
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

        # Start in merged mode (pure nn.Linear) until prepare_for_task() is called
        self.is_merged: bool = True
        self._init_quanta_tensors_and_anchors()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        per_dim_features: Optional[Sequence[int]] = None,
        alpha: float = 1.0,
        r_null: int = 192,
        damping_lambda: float = 1.0,
        quanta_dropout: float = 0.0,
        shared_input_group: Optional[str] = None,
        fp32_master: bool = True,
        materialize_threshold: int = 2048,
        use_opt_einsum: bool = True,
        init_mode: str = "kaiming",
        merge_denoising_energy: float = 1.0,
        merge_denoising_mode: str = "hard",
        dense_projector_max_dim: int = 1024,
    ) -> "SNSQuanTALinear":
        """Wrap an existing `nn.Linear` without altering its weights or device/dtype."""
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            per_dim_features=per_dim_features,
            alpha=alpha,
            r_null=r_null,
            damping_lambda=damping_lambda,
            quanta_dropout=quanta_dropout,
            bias=linear.bias is not None,
            shared_input_group=shared_input_group,
            fp32_master=fp32_master,
            materialize_threshold=materialize_threshold,
            use_opt_einsum=use_opt_einsum,
            init_mode=init_mode,
            merge_denoising_energy=merge_denoising_energy,
            merge_denoising_mode=merge_denoising_mode,
            dense_projector_max_dim=dense_projector_max_dim,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            layer.weight.data.copy_(linear.weight.data)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.data.copy_(linear.bias.data)
            layer.sync_master_from_weight()
        return layer

    @torch.no_grad()
    def sync_master_from_weight(self) -> None:
        """Synchronize CPU FP32 master copy from current `self.weight`."""
        self._w_master_cpu = self.weight.detach().to(device="cpu", dtype=torch.float32).clone()

    @torch.no_grad()
    def _init_quanta_tensors_and_anchors(self) -> None:
        """
        Initialize {T^(a)} and copy to frozen anchors {S^(a)}:
        - `orthogonal`: Exact Unitary/Orthogonal Quantum Gates (||S^(a)||_2 = 1, ||S||_2 = 1,
          dynamical isometry eliminating 6-gate perturbation blowup).
        - `kaiming`: Kaiming uniform (original QuanTA baseline).
        """
        for key in self._gate_keys:
            param = self.quanta_weights[key]
            s0, s1, s2, s3 = param.shape
            mat_view = param.view(s0 * s1, s2 * s3)
            if self.init_mode == "orthogonal":
                nn.init.orthogonal_(mat_view)
            else:
                nn.init.kaiming_uniform_(
                    mat_view,
                    a=math.sqrt(5),
                    nonlinearity="linear",
                )
            anchor = getattr(self, f"anchor_{key}")
            anchor.copy_(param.detach())

    def _ordered_gate_tensors(
        self,
        use_anchor: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[torch.Tensor]:
        tensors: List[torch.Tensor] = []
        for key in self._gate_keys:
            t = getattr(self, f"anchor_{key}") if use_anchor else self.quanta_weights[key]
            if device is not None or dtype is not None:
                t = t.to(device=device if device is not None else t.device, dtype=dtype if dtype is not None else t.dtype)
            tensors.append(t)
        return tensors

    @torch.no_grad()
    def materialize_operator_fp32_cpu(self, use_anchor: bool = False) -> torch.Tensor:
        """Materialize exact `(out_features, in_features)` QuanTA matrix in FP32 on CPU."""
        tensors = self._ordered_gate_tensors(
            use_anchor=use_anchor, device=torch.device("cpu"), dtype=torch.float32
        )
        return self.einsum_engine.materialize_rectangular_matrix(
            tensors,
            out_features=self.out_features,
            in_features=self.in_features,
            use_opt_einsum=self.use_opt_einsum,
        ).contiguous()

    @staticmethod
    def _apply_right_projector(
        mat: torch.Tensor,
        U_r: Optional[torch.Tensor],
        d_r: Optional[torch.Tensor],
        d_tail: float = 0.0,
    ) -> torch.Tensor:
        """
        Compute `mat @ P` in O(d_out * d_in * r) where:
            P = (1 - d_tail) * I - U_r diag(d_r - d_tail) U_r^T.
        Reduces to `I - U_r diag(d_r) U_r^T` when d_tail == 0.0.
        """
        if U_r is None or d_r is None:
            return mat * (1.0 - d_tail) if d_tail > 0.0 else mat
        if d_tail > 0.0:
            proj_part = ((mat @ U_r) * (d_r - d_tail)) @ U_r.transpose(0, 1)
            return mat * (1.0 - d_tail) - proj_part
        proj_part = ((mat @ U_r) * d_r) @ U_r.transpose(0, 1)
        return mat - proj_part

    @staticmethod
    def _spectral_denoise_delta_w(
        delta_w: torch.Tensor,
        energy_ratio: float,
        mode: str = "hard",
    ) -> torch.Tensor:
        """
        Post-task Spectral Denoising on CPU FP32 (preserves exact W_p orthogonality since
        row(delta_w) <= W_p^perp -> Vh[:k, :] @ W_p == 0 for every kept singular component):

        Modes:
        - `hard`: Truncated SVD retaining top-k singular values covering `energy_ratio` of ||delta_W||_F^2.
        - `garrote`: Non-Negative Garrote optimal shrinker s_clean = s * max(0, 1 - tau^2 / s^2) with
          tau = s_k; zeros the Kronecker noise tail smoothly while retaining 96-99.9% of strong signal
          singular values (minimal post-merge Self-Acc drop).
        - `soft_svt`: Proximal Nuclear-Norm Soft Singular-Value Thresholding s_clean = max(0, s - tau).
        """
        if energy_ratio <= 0.0 or energy_ratio >= 1.0:
            return delta_w
        U, s, Vh = torch.linalg.svd(delta_w, full_matrices=False)
        energies = s.pow(2)
        total_e = float(energies.sum().item())
        if total_e <= 1e-12:
            return delta_w
        cum = torch.cumsum(energies, dim=0) / total_e
        k = int((cum < energy_ratio).sum().item()) + 1
        n_sv = int(s.numel())
        k = max(1, min(k, n_sv))

        if mode == "hard" or k >= n_sv:
            return (U[:, :k] * s[:k]) @ Vh[:k, :]

        tau = float(s[k].item())
        if tau <= 0.0:
            return (U[:, :k] * s[:k]) @ Vh[:k, :]

        s_top = s[:k]
        if mode == "garrote":
            s_clean = s_top * torch.clamp(1.0 - (tau * tau) / (s_top.pow(2) + 1e-12), min=0.0)
        elif mode == "soft_svt":
            s_clean = torch.clamp(s_top - tau, min=0.0)
        else:
            raise ValueError(f"Unknown merge_denoising_mode={mode!r}")
        return (U[:, :k] * s_clean) @ Vh[:k, :]

    @staticmethod
    def _build_dense_projector(
        d_in: int,
        U_r: torch.Tensor,
        d_r: torch.Tensor,
        d_tail: float = 0.0,
    ) -> torch.Tensor:
        """
        Precompute exact symmetric projector matrix P in R^{d_in x d_in} (FP32):
            P = (1 - d_tail) * I - U_r diag(d_r - d_tail) U_r^T.
        Enables O(1)-GEMM Full-Spectrum projection (T @ P) independent of r_null.
        """
        eye = torch.eye(d_in, dtype=torch.float32, device=U_r.device)
        if d_tail > 0.0:
            P = eye * (1.0 - d_tail) - ((U_r * (d_r - d_tail)) @ U_r.transpose(0, 1))
        else:
            P = eye - ((U_r * d_r) @ U_r.transpose(0, 1))
        return (0.5 * (P + P.transpose(0, 1))).contiguous()

    @torch.no_grad()
    def prepare_for_task(
        self,
        U_r_cpu: Optional[torch.Tensor] = None,
        d_r_cpu: Optional[torch.Tensor] = None,
        d_tail: float = 0.0,
    ) -> None:
        """
        Prepare layer for training Task t:
        1. Re-initialize {T^(a)} and copy frozen anchors {S^(a)} = {T^(a)}.
        2. Pre-merge -alpha * S_t * P_{t-1} into base weight W'_{t-1}.
        3. Upload projector buffers: precomputed dense P_proj for compact dims (single GEMM,
           exact Full-Spectrum with r_null-independent cost) or factored (U_r, d_r) for large dims.
        """
        if not self.is_merged:
            raise RuntimeError(
                "SNSQuanTALinear.prepare_for_task() called while layer is unmerged. "
                "Call merge_after_task() before starting a new task."
            )

        self._init_quanta_tensors_and_anchors()
        device = self.weight.device
        w_dtype = self.weight.dtype
        self.d_tail = float(d_tail)
        P_cpu: Optional[torch.Tensor] = None

        if U_r_cpu is not None and d_r_cpu is not None:
            U_r_f32 = U_r_cpu.to(device="cpu", dtype=torch.float32)
            d_r_f32 = d_r_cpu.to(device="cpu", dtype=torch.float32)
            if not (torch.isfinite(U_r_f32).all() and torch.isfinite(d_r_f32).all()):
                raise RuntimeError("Non-finite spectral projector (U_r / d_r) passed to prepare_for_task().")
            proj_dtype = torch.float32 if w_dtype == torch.float16 else w_dtype
            if self.dense_projector_max_dim > 0 and self.in_features <= self.dense_projector_max_dim:
                P_cpu = self._build_dense_projector(self.in_features, U_r_f32, d_r_f32, d_tail=self.d_tail)
                self.P_proj = P_cpu.to(device=device, dtype=proj_dtype)
                self.U_r = None
                self.d_r = None
            else:
                self.P_proj = None
                self.U_r = U_r_f32.to(device=device, dtype=proj_dtype)
                self.d_r = d_r_f32.to(device=device, dtype=proj_dtype)
        else:
            U_r_f32, d_r_f32 = None, None
            self.P_proj = None
            self.U_r = None
            self.d_r = None

        S_full_cpu = self.materialize_operator_fp32_cpu(use_anchor=True)
        if P_cpu is not None:
            S_proj_cpu = S_full_cpu @ P_cpu
        else:
            S_proj_cpu = self._apply_right_projector(S_full_cpu, U_r_f32, d_r_f32, d_tail=self.d_tail)

        if self.fp32_master:
            W_prime_cpu = self._w_master_cpu - self.alpha * S_proj_cpu
            self.weight.data.copy_(W_prime_cpu.to(device=device, dtype=w_dtype))
        else:
            # Ablation mode: in-place merging in working precision (e.g., BF16/FP16)
            self.weight.data.sub_((self.alpha * S_proj_cpu).to(device=device, dtype=w_dtype))

        for param in self.quanta_weights.values():
            param.requires_grad = True
        self.weight.requires_grad = False
        self.is_merged = False

    @torch.no_grad()
    def get_effective_delta_w(
        self,
        U_r_cpu: Optional[torch.Tensor] = None,
        d_r_cpu: Optional[torch.Tensor] = None,
        d_tail: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Compute exact effective task update Delta_W_t = alpha * (T_theta - S) * P_{t-1}
        in FP32 on CPU. Useful for merging and diagnostic analysis (Effective Rank, Interference).
        """
        T_full = self.materialize_operator_fp32_cpu(use_anchor=False)
        S_full = self.materialize_operator_fp32_cpu(use_anchor=True)
        delta_T = T_full - S_full

        if U_r_cpu is None and self.P_proj is not None and (d_tail is None or float(d_tail) == self.d_tail):
            P_f32 = self.P_proj.detach().to(device="cpu", dtype=torch.float32)
            return self.alpha * (delta_T @ P_f32)

        if U_r_cpu is None and self.U_r is not None:
            U_r_f32 = self.U_r.detach().to(device="cpu", dtype=torch.float32)
            d_r_f32 = self.d_r.detach().to(device="cpu", dtype=torch.float32)
        elif U_r_cpu is not None and d_r_cpu is not None:
            U_r_f32 = U_r_cpu.to(device="cpu", dtype=torch.float32)
            d_r_f32 = d_r_cpu.to(device="cpu", dtype=torch.float32)
        else:
            U_r_f32, d_r_f32 = None, None

        eff_d_tail = self.d_tail if d_tail is None else float(d_tail)
        return self.alpha * self._apply_right_projector(delta_T, U_r_f32, d_r_f32, d_tail=eff_d_tail)

    @torch.no_grad()
    def merge_after_task(
        self,
        U_r_cpu: Optional[torch.Tensor] = None,
        d_r_cpu: Optional[torch.Tensor] = None,
        d_tail: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Losslessly merge trained task update (with optional Post-Task Spectral Denoising)
        into FP32 CPU master weight, update GPU weight, clear projector buffers,
        and switch to pure nn.Linear mode (0% inference overhead).

        Returns:
            delta_W (torch.Tensor): The exact merged weight delta `(out_features, in_features)` on CPU FP32.
        """
        if self.is_merged:
            return torch.zeros(self.out_features, self.in_features, dtype=torch.float32)

        eff_d_tail = self.d_tail if d_tail is None else float(d_tail)
        delta_W = self.get_effective_delta_w(U_r_cpu=U_r_cpu, d_r_cpu=d_r_cpu, d_tail=eff_d_tail)
        if not torch.isfinite(delta_W).all():
            bad = int((~torch.isfinite(delta_W)).sum().item())
            raise RuntimeError(
                f"Non-finite delta_W detected during merge_after_task() ({bad}/{delta_W.numel()} non-finite entries)."
            )

        if 0.0 < self.merge_denoising_energy < 1.0:
            delta_W = self._spectral_denoise_delta_w(
                delta_W, self.merge_denoising_energy, mode=self.merge_denoising_mode
            )

        device = self.weight.device
        w_dtype = self.weight.dtype

        if self.fp32_master:
            self._w_master_cpu.add_(delta_W)
            self.weight.data.copy_(self._w_master_cpu.to(device=device, dtype=w_dtype))
        else:
            # In-place ablation mode: add back alpha * T_theta * P_{t-1} onto W'_{t-1}
            T_full = self.materialize_operator_fp32_cpu(use_anchor=False)
            if U_r_cpu is None and self.P_proj is not None and eff_d_tail == self.d_tail:
                P_f32 = self.P_proj.detach().to(device="cpu", dtype=torch.float32)
                T_proj = self.alpha * (T_full @ P_f32)
            else:
                U_r_f32 = (
                    U_r_cpu.to(device="cpu", dtype=torch.float32)
                    if U_r_cpu is not None
                    else (self.U_r.detach().to(device="cpu", dtype=torch.float32) if self.U_r is not None else None)
                )
                d_r_f32 = (
                    d_r_cpu.to(device="cpu", dtype=torch.float32)
                    if d_r_cpu is not None
                    else (self.d_r.detach().to(device="cpu", dtype=torch.float32) if self.d_r is not None else None)
                )
                T_proj = self.alpha * self._apply_right_projector(T_full, U_r_f32, d_r_f32, d_tail=eff_d_tail)
            self.weight.data.add_(T_proj.to(device=device, dtype=w_dtype))
            self._w_master_cpu = self.weight.detach().to(device="cpu", dtype=torch.float32).clone()

        self.U_r = None
        self.d_r = None
        self.P_proj = None
        self.d_tail = 0.0
        self.is_merged = True
        return delta_W

    def tensor_anchor_loss(self) -> torch.Tensor:
        """Compute 0.5 * sum_a || T^(a) - S^(a) ||_F^2 directly on local gate tensors in FP32."""
        loss = self.weight.new_zeros((), dtype=torch.float32)
        if self.is_merged:
            return loss
        for key in self._gate_keys:
            param = self.quanta_weights[key]
            anchor = getattr(self, f"anchor_{key}")
            diff = param.float() - anchor.float()
            loss = loss + 0.5 * torch.sum(diff * diff)
        return loss

    def _project_input(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Soft Input Null-Space Projector P_{t-1} x in strict FP32."""
        if self.P_proj is not None:
            amp_device = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
            with torch.amp.autocast(device_type=amp_device, enabled=False):
                x_f32 = x.float()
                P_f32 = self.P_proj if self.P_proj.dtype == torch.float32 else self.P_proj.float()
                proj = x_f32 @ P_f32
            return proj.to(dtype=x.dtype)
        if self.U_r is None or self.d_r is None:
            return x * (1.0 - self.d_tail) if self.d_tail > 0.0 else x
        amp_device = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            x_f32 = x.float()
            U_r = self.U_r if self.U_r.dtype == torch.float32 else self.U_r.float()
            d_r = self.d_r if self.d_r.dtype == torch.float32 else self.d_r.float()
            if self.d_tail > 0.0:
                proj = x_f32 * (1.0 - self.d_tail) - (((x_f32 @ U_r) * (d_r - self.d_tail)) @ U_r.transpose(0, 1))
            else:
                proj = x_f32 - (((x_f32 @ U_r) * d_r) @ U_r.transpose(0, 1))
        return proj.to(dtype=x.dtype)

    def _apply_quanta_branch(self, x_proj: torch.Tensor) -> torch.Tensor:
        """
        Execute QuanTA tensor circuit on x_proj with Dual-Path Auto-Dispatch:
        - Path A (M < materialize_threshold): bucket-cached opt_einsum contraction in FP32
        - Path B (M >= materialize_threshold): FP32 6-gate materialization + Tensor Core GEMM
        """
        orig_shape = x_proj.shape
        x_2d = x_proj.reshape(-1, self.in_features)
        num_tokens = x_2d.shape[0]
        target_dtype = x_proj.dtype
        tensors_f32 = self._ordered_gate_tensors(use_anchor=False, dtype=torch.float32)

        amp_device = x_proj.device.type if x_proj.device.type in ("cuda", "cpu") else "cpu"
        if self.materialize_threshold > 0 and num_tokens >= self.materialize_threshold:
            # Dual-Path Auto-Dispatch: materialize exact (out_features, in_features) slice in FP32
            # (4x leaner for rectangular MLP fc1) then dispatch single Tensor Core GEMM.
            with torch.amp.autocast(device_type=amp_device, enabled=False):
                T_slice = self.einsum_engine.materialize_rectangular_matrix(
                    tensors_f32,
                    out_features=self.out_features,
                    in_features=self.in_features,
                    use_opt_einsum=self.use_opt_einsum,
                )
            delta_y = F.linear(x_2d, T_slice.to(dtype=target_dtype))
            return delta_y.reshape(*orig_shape[:-1], self.out_features)

        with torch.amp.autocast(device_type=amp_device, enabled=False):
            x_f32 = x_2d.float()
            if self.in_features < self.total_features:
                x_in = F.pad(x_f32, (0, self.total_features - self.in_features), mode="constant", value=0.0)
            else:
                x_in = x_f32

            x_reshaped = x_in.reshape(num_tokens, *self.per_dim_features)
            y_reshaped = self.einsum_engine.contract_input(
                x_reshaped, tensors_f32, use_opt_einsum=self.use_opt_einsum
            )
        y_flat = y_reshaped.reshape(*orig_shape[:-1], self.total_features)
        if self.out_features < self.total_features:
            y_flat = y_flat[..., : self.out_features]
        return y_flat.to(dtype=target_dtype)

    def _apply_fused_weight_space(self, x: torch.Tensor) -> torch.Tensor:
        """
        Exact fused weight-space spectral projection for large token counts (M >= materialize_threshold)
        when quanta_dropout is disabled:
            y = W'_{t-1} x + alpha * T_theta (P_{t-1} x)
              == (W'_{t-1} + alpha * (T_theta P_{t-1})) x

        Mathematically identical to input-space projection + separate F.linear (rel err < 1e-6),
        while reducing projection cost from O(M * d_in * r) to O(d_out * d_in * r) (>16x fewer
        projection FLOPs on CLIP bs=64), eliminating the redundant second GEMM, and avoiding
        storing large (M, d_in) projected activations in GPU VRAM for backward.
        """
        amp_device = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        tensors_f32 = self._ordered_gate_tensors(use_anchor=False, dtype=torch.float32)

        with torch.amp.autocast(device_type=amp_device, enabled=False):
            T_slice = self.einsum_engine.materialize_rectangular_matrix(
                tensors_f32,
                out_features=self.out_features,
                in_features=self.in_features,
                use_opt_einsum=self.use_opt_einsum,
            )
            if self.P_proj is not None:
                P_f32 = self.P_proj if self.P_proj.dtype == torch.float32 else self.P_proj.float()
                T_eff = T_slice @ P_f32
            elif self.U_r is not None and self.d_r is not None:
                U_r_f32 = self.U_r if self.U_r.dtype == torch.float32 else self.U_r.float()
                d_r_f32 = self.d_r if self.d_r.dtype == torch.float32 else self.d_r.float()
                T_eff = self._apply_right_projector(T_slice, U_r_f32, d_r_f32, d_tail=self.d_tail)
            elif self.d_tail > 0.0:
                T_eff = T_slice * (1.0 - self.d_tail)
            else:
                T_eff = T_slice
            w_eff = (self.weight.float() + self.alpha * T_eff).to(dtype=x.dtype)

        b = None
        if self.bias is not None:
            b = self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype)
        return F.linear(x, w_eff, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match weight/bias dtype cleanly under AMP autocast
        if self.is_merged:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
            b = None
            if self.bias is not None:
                b = self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype)
            return F.linear(x, w, b)

        num_tokens = x.numel() // self.in_features
        if (
            self.materialize_threshold > 0
            and num_tokens >= self.materialize_threshold
            and isinstance(self.quanta_dropout, nn.Identity)
        ):
            return self._apply_fused_weight_space(x)

        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        b = None
        if self.bias is not None:
            b = self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype)
        out = F.linear(x, w, b)

        x_proj = self._project_input(x)
        x_proj = self.quanta_dropout(x_proj)
        delta_y = self._apply_quanta_branch(x_proj)
        return out + self.alpha * delta_y

    def export_continual_state(self) -> Dict[str, torch.Tensor]:
        """Export lossless FP32 master state for inter-task Kaggle checkpointing."""
        return {
            "w_master_cpu": self._w_master_cpu.clone(),
        }

    @torch.no_grad()
    def load_continual_state(self, state: Dict[str, torch.Tensor]) -> None:
        """Restore FP32 master weight and update GPU weight in merged mode."""
        self._w_master_cpu = state["w_master_cpu"].to(device="cpu", dtype=torch.float32).clone()
        self.weight.data.copy_(self._w_master_cpu.to(device=self.weight.device, dtype=self.weight.dtype))
        self.U_r = None
        self.d_r = None
        self.P_proj = None
        self.d_tail = 0.0
        self.is_merged = True

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, per_dim_features={self.per_dim_features}, "
            f"alpha={self.alpha}, r_null={self.r_null}, damping_lambda={self.damping_lambda}, "
            f"shared_input_group={self.shared_input_group}, is_merged={self.is_merged}"
        )
