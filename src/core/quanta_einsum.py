"""
Einsum equation synthesis and token-bucket path caching for QuanTA tensor circuits.

Synchronized with the exact contraction convention in QuanTA (NeurIPS 2024, quanta.py):
- Local factorization: d = prod(per_dim_features), N = len(per_dim_features)
- Axis pairs: combinations(range(-1, -N - 1, -1), 2) -> N_T = N * (N - 1) / 2 pairs
- Each two-axis tensor T^{(alpha)} has shape:
    (d_{dim2}, d_{dim1}, d_{dim2}, d_{dim1})
  corresponding to output indices (dim2_out, dim1_out) and input indices (dim2_in, dim1_in).
- Both forward application T(x) and explicit matrix materialization W = prod_alpha T^{(alpha)}
  in standard nn.Linear (out_features, in_features) layout are guaranteed to match identically.
"""

from __future__ import annotations

import itertools
import string
from math import prod
from typing import Dict, List, Optional, Sequence, Tuple

import torch

try:
    import opt_einsum as oe

    HAS_OPT_EINSUM = True
except ImportError:  # pragma: no cover - fallback when opt_einsum is absent
    oe = None
    HAS_OPT_EINSUM = False


_FALLBACK_SYMBOLS = string.ascii_lowercase + string.ascii_uppercase


def _get_symbol(idx: int) -> str:
    """Map an integer index to an einsum subscript symbol."""
    if HAS_OPT_EINSUM:
        return oe.get_symbol(idx)
    if idx < len(_FALLBACK_SYMBOLS):
        return _FALLBACK_SYMBOLS[idx]
    return chr(192 + idx)


def build_axis_pairs(num_dims: int) -> List[Tuple[int, int]]:
    """Return ordered negative-indexed axis pairs matching QuanTA (quanta.py)."""
    if num_dims < 2:
        raise ValueError(f"QuanTA requires at least 2 factorized dimensions, got {num_dims}.")
    return list(itertools.combinations(range(-1, -num_dims - 1, -1), 2))


def compute_quanta_param_count(per_dim_features: Sequence[int]) -> int:
    """Compute exact trainable parameter count sum_alpha (d_{m} * d_{n})^2 for one layer."""
    n = len(per_dim_features)
    total = 0
    for dim1, dim2 in build_axis_pairs(n):
        pair_dim = per_dim_features[dim1] * per_dim_features[dim2]
        total += pair_dim * pair_dim
    return total


def build_einsum_equations(num_dims: int) -> Tuple[str, str, List[Tuple[int, int]]]:
    """
    Build the exact training and evaluation einsum equations for N factorized dimensions.

    Returns:
        eq_train: Einsum equation for batched input `(..., d_0, ..., d_{N-1})` and N_T tensors.
        eq_eval: Einsum equation materializing the full `(d_0, ..., d_{N-1}, d_0, ..., d_{N-1})`
                 operator tensor (which reshapes to `(total_features, total_features)` in
                 `(out_features, in_features)` order).
        axis_pairs: List of `(dim1, dim2)` tuples in contraction order.
    """
    axis_pairs = build_axis_pairs(num_dims)
    init_symbols = list(range(num_dims))
    current_symbols = list(range(num_dims))

    tensor_subscripts: List[str] = []
    for dim1, dim2 in axis_pairs:
        s1 = current_symbols[dim1]
        s2 = current_symbols[dim2]
        s3 = s1 + num_dims
        s4 = s2 + num_dims
        # Order: (out_dim2, out_dim1, in_dim2, in_dim1) matching quanta.py lines 422-424
        sub = _get_symbol(s4) + _get_symbol(s3) + _get_symbol(s2) + _get_symbol(s1)
        tensor_subscripts.append(sub)
        current_symbols[dim1] = s3
        current_symbols[dim2] = s4

    init_str = "".join(_get_symbol(i) for i in init_symbols)
    final_str = "".join(_get_symbol(i) for i in current_symbols)
    tensors_str = ",".join(tensor_subscripts)

    eq_train = f"...{init_str},{tensors_str}->...{final_str}"
    eq_eval = f"{tensors_str}->{final_str}{init_str}"
    return eq_train, eq_eval, axis_pairs


def _choose_optimize_strategy(num_dims: int) -> str:
    if num_dims <= 4:
        return "optimal"
    if num_dims <= 5:
        return "branch-all"
    if num_dims <= 7:
        return "branch-2"
    return "auto"


class QuantaEinsumEngine:
    """
    Caches optimal opt_einsum contraction paths across token-count buckets and
    provides exact sequential fallback when opt_einsum is unavailable.

    Sharing one engine instance per `tuple(per_dim_features)` avoids redundant path
    searches across all 24-128 adapted layers of a Transformer backbone.
    """

    _GLOBAL_CACHE: Dict[Tuple[int, ...], "QuantaEinsumEngine"] = {}

    def __init__(self, per_dim_features: Sequence[int]):
        self.per_dim_features: Tuple[int, ...] = tuple(int(d) for d in per_dim_features)
        self.num_dims: int = len(self.per_dim_features)
        self.total_features: int = prod(self.per_dim_features)
        self.eq_train, self.eq_eval, self.axis_pairs = build_einsum_equations(self.num_dims)
        self.tensor_shapes: List[Tuple[int, int, int, int]] = [
            (
                self.per_dim_features[d2],
                self.per_dim_features[d1],
                self.per_dim_features[d2],
                self.per_dim_features[d1],
            )
            for d1, d2 in self.axis_pairs
        ]
        self._optimize: str = _choose_optimize_strategy(self.num_dims)
        self._train_expr_cache: Dict[int, object] = {}
        self._eval_expr: Optional[object] = None

        # Pre-compute sequential per-gate einsum equations for fallback or explicit stepping
        self._seq_gate_eqs: List[str] = self._build_sequential_gate_eqs()

    @classmethod
    def get_shared(cls, per_dim_features: Sequence[int]) -> "QuantaEinsumEngine":
        """Return a process-wide cached engine for a given factorization."""
        key = tuple(int(d) for d in per_dim_features)
        if key not in cls._GLOBAL_CACHE:
            cls._GLOBAL_CACHE[key] = cls(key)
        return cls._GLOBAL_CACHE[key]

    def _build_sequential_gate_eqs(self) -> List[str]:
        """Build 1-gate-at-a-time einsum equations (exact sequential contraction x -> T_1 -> ...)."""
        n = self.num_dims
        eqs: List[str] = []
        base_syms = [_get_symbol(i) for i in range(n)]
        out_sym_a = _get_symbol(n)
        out_sym_b = _get_symbol(n + 1)
        for dim1, dim2 in self.axis_pairs:
            idx1 = n + dim1
            idx2 = n + dim2
            in_str = "".join(base_syms)
            gate_str = f"{out_sym_b}{out_sym_a}{base_syms[idx2]}{base_syms[idx1]}"
            out_syms = list(base_syms)
            out_syms[idx1] = out_sym_a
            out_syms[idx2] = out_sym_b
            out_str = "".join(out_syms)
            eqs.append(f"z{in_str},{gate_str}->z{out_str}")
        return eqs

    @staticmethod
    def _bucket_size(num_tokens: int) -> int:
        if num_tokens <= 256:
            return 256
        return 1 << max(8, (num_tokens - 1).bit_length())

    def get_train_expr(self, num_tokens: int):
        """Return a cached opt_einsum ContractExpression for the token bucket."""
        if not HAS_OPT_EINSUM:
            return None
        bucket = self._bucket_size(num_tokens)
        if bucket not in self._train_expr_cache:
            shapes = [(bucket,) + self.per_dim_features, *self.tensor_shapes]
            self._train_expr_cache[bucket] = oe.contract_expression(
                self.eq_train, *shapes, optimize=self._optimize
            )
        return self._train_expr_cache[bucket]

    def get_eval_expr(self):
        """Return the cached opt_einsum ContractExpression for full matrix materialization."""
        if not HAS_OPT_EINSUM:
            return None
        if self._eval_expr is None:
            self._eval_expr = oe.contract_expression(
                self.eq_eval, *self.tensor_shapes, optimize=self._optimize
            )
        return self._eval_expr

    def contract_input(
        self,
        x_reshaped: torch.Tensor,
        tensors: Sequence[torch.Tensor],
        use_opt_einsum: bool = True,
    ) -> torch.Tensor:
        """
        Apply the QuanTA tensor circuit to `x_reshaped` of shape `(M, *per_dim_features)`.

        Uses bucket-cached `opt_einsum` path when available; falls back cleanly to exact
        sequential `torch.einsum` gate contraction otherwise.
        """
        if use_opt_einsum and HAS_OPT_EINSUM:
            expr = self.get_train_expr(x_reshaped.shape[0])
            return expr(x_reshaped, *tensors, backend="torch")

        # Exact sequential gate-by-gate contraction: x -> T_1 -> T_2 -> ... -> T_{N_T}
        y = x_reshaped
        for eq, gate in zip(self._seq_gate_eqs, tensors):
            y = torch.einsum(eq, y, gate)
        return y

    def materialize_matrix(
        self,
        tensors: Sequence[torch.Tensor],
        use_opt_einsum: bool = True,
    ) -> torch.Tensor:
        """
        Materialize the full `(total_features, total_features)` operator matrix in
        `(out_features, in_features)` layout. Preserves autograd if inputs require grad.
        """
        if use_opt_einsum and HAS_OPT_EINSUM:
            expr = self.get_eval_expr()
            full_tensor = expr(*tensors, backend="torch")
            return full_tensor.reshape(self.total_features, self.total_features)

        # Fallback without opt_einsum: apply sequential contraction to identity basis
        # Identity has shape (total_features, *per_dim_features) where batch = in_features
        ref = tensors[0]
        eye = torch.eye(self.total_features, dtype=ref.dtype, device=ref.device)
        eye_reshaped = eye.reshape(self.total_features, *self.per_dim_features)
        # Contract produces (in_features, *out_dims) -> reshape (in, out) -> transpose to (out, in)
        out = self.contract_input(eye_reshaped, tensors, use_opt_einsum=False)
        return out.reshape(self.total_features, self.total_features).transpose(0, 1).contiguous()
