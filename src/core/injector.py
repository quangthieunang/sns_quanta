"""
Model injection utilities for SNS-QuanTA, Vanilla QuanTA, and LoRA across CLIP and LLaVA.

Includes:
- `DecomposedMultiheadAttention`: Exact drop-in replacement for OpenAI CLIP / open_clip
  `nn.MultiheadAttention` that splits packed `in_proj_weight` (3d, d) into separate
  `q_proj`, `k_proj`, `v_proj` `nn.Linear(d, d)` layers (max error < 1e-6 in FP32).
- `LoRALinear`: Self-contained, AMP-safe LoRA linear layer for Phase 0 & CL baselines.
- `inject_adapters`: Unified injector for CLIP (HuggingFace & OpenAI/open_clip),
  LLaVA-1.5-7B, and arbitrary PyTorch Transformer backbones.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sns_quanta_layer import SNSQuanTALinear, auto_factorize_dim


class DecomposedMultiheadAttention(nn.Module):
    """
    Exact decomposition of `nn.MultiheadAttention` into explicit `q_proj`, `k_proj`,
    `v_proj`, and `out_proj` linear modules so adapters (SNSQuanTALinear / LoRALinear)
    can be cleanly injected into `q_proj` and `v_proj` while keeping `k_proj` frozen.
    """

    def __init__(self, orig_mha: nn.MultiheadAttention):
        super().__init__()
        if not orig_mha._qkv_same_embed_dim:
            raise ValueError("DecomposedMultiheadAttention requires qkv_same_embed_dim=True.")

        self.embed_dim: int = orig_mha.embed_dim
        self.num_heads: int = orig_mha.num_heads
        self.head_dim: int = self.embed_dim // self.num_heads
        self.dropout: float = orig_mha.dropout
        self.batch_first: bool = orig_mha.batch_first

        device = orig_mha.in_proj_weight.device
        dtype = orig_mha.in_proj_weight.dtype
        has_in_bias = orig_mha.in_proj_bias is not None
        has_out_bias = orig_mha.out_proj.bias is not None

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=has_in_bias, device=device, dtype=dtype)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=has_in_bias, device=device, dtype=dtype)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=has_in_bias, device=device, dtype=dtype)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=has_out_bias, device=device, dtype=dtype)

        with torch.no_grad():
            d = self.embed_dim
            self.q_proj.weight.copy_(orig_mha.in_proj_weight[0:d, :])
            self.k_proj.weight.copy_(orig_mha.in_proj_weight[d : 2 * d, :])
            self.v_proj.weight.copy_(orig_mha.in_proj_weight[2 * d : 3 * d, :])
            if has_in_bias:
                self.q_proj.bias.copy_(orig_mha.in_proj_bias[0:d])
                self.k_proj.bias.copy_(orig_mha.in_proj_bias[d : 2 * d])
                self.v_proj.bias.copy_(orig_mha.in_proj_bias[2 * d : 3 * d])
            self.out_proj.weight.copy_(orig_mha.out_proj.weight)
            if has_out_bias:
                self.out_proj.bias.copy_(orig_mha.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Convert to (B, L, D) internally
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        bsz, tgt_len, embed_dim = query.shape
        src_len = key.shape[1]

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # (B, H, L, head_dim)
        q = q.reshape(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(attn_mask, float("-inf"))
            else:
                attn_scores = attn_scores + attn_mask.to(dtype=attn_scores.dtype)

        if key_padding_mask is not None:
            mask_exp = key_padding_mask.unsqueeze(1).unsqueeze(2)
            if mask_exp.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(mask_exp, float("-inf"))
            else:
                attn_scores = attn_scores + mask_exp.to(dtype=attn_scores.dtype)

        attn_probs = F.softmax(attn_scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn_probs = F.dropout(attn_probs, p=self.dropout, training=True)

        attn_out = torch.matmul(attn_probs, v)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, tgt_len, embed_dim)
        attn_out = self.out_proj(attn_out)

        if not self.batch_first:
            attn_out = attn_out.transpose(0, 1)

        if need_weights:
            weights = attn_probs.mean(dim=1) if average_attn_weights else attn_probs
            return attn_out, weights
        return attn_out, None


def decompose_openai_clip_attention(
    model: nn.Module,
    prefix_filter: Optional[str] = "visual",
) -> List[str]:
    """
    Replace `nn.MultiheadAttention` modules (as used in OpenAI CLIP / open_clip)
    with `DecomposedMultiheadAttention` so `q_proj` and `v_proj` are standalone `nn.Linear`.
    """
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.MultiheadAttention):
            continue
        if prefix_filter and not (name == prefix_filter or name.startswith(prefix_filter + ".")):
            continue
        parent_name = ".".join(name.split(".")[:-1])
        child_name = name.split(".")[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, DecomposedMultiheadAttention(module))
        replaced.append(name)
    return replaced


class LoRALinear(nn.Linear):
    """
    Unified, AMP-safe LoRA drop-in linear layer supporting 3 Continual Learning baselines:
    - `lora_mode="standard"` (`lora`): Sequential LoRA (both A & B trainable, no projection)
    - `lora_mode="null_space"` (`null_space_lora`): Soft Input Null-Space Projection P_{t-1} + LoRA
          y = W_{t-1} x + (alpha/r) B_t A_t P_{t-1} x,  P_{t-1} = I - U_r diag(d_r) U_r^T
    - `lora_mode="keeplora"` (`keeplora`, ICLR 2026): Hard orthogonal complement projection of
          frozen A_t onto {M'_{t-1}}^perp (A_t U_r = 0) with only B_t trainable (Proposition 1).

    Uses FP32 trainable parameters and CPU FP32 master weight merging (0% inference overhead),
    matching the exact continual interface (`prepare_for_task`, `merge_after_task`) of SNSQuanTALinear.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        lora_mode: str = "standard",
        r_null: int = 0,
        damping_lambda: float = 1.0,
        shared_input_group: Optional[str] = None,
        bias: bool = True,
        fp32_master: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if lora_mode not in ("standard", "null_space", "keeplora"):
            raise ValueError(f"Unsupported lora_mode={lora_mode!r}")

        self.r: int = int(r)
        self.lora_alpha: float = float(lora_alpha)
        self.scaling: float = self.lora_alpha / max(self.r, 1)
        self.lora_mode: str = lora_mode
        self.r_null: int = int(r_null)
        self.damping_lambda: float = float(damping_lambda)
        self.shared_input_group: Optional[str] = shared_input_group
        self.fp32_master: bool = bool(fp32_master)
        self.d_tail: float = 0.0
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        self._w_master_cpu: torch.Tensor = (
            self.weight.detach().to(device="cpu", dtype=torch.float32).clone()
        )

        # Always keep trainable LoRA weights in FP32 for GradScaler stability on T4/P100
        self.lora_A = nn.Parameter(
            torch.empty((self.r, in_features), device=self.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, self.r), device=self.weight.device, dtype=torch.float32)
        )
        # Lightweight GPU projector buffers (used only by `null_space` mode)
        self.register_buffer("U_r", None, persistent=False)
        self.register_buffer("d_r", None, persistent=False)

        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False
        self.is_merged: bool = True
        self._reset_lora()

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        lora_mode: str = "standard",
        r_null: int = 0,
        damping_lambda: float = 1.0,
        shared_input_group: Optional[str] = None,
        fp32_master: bool = True,
    ) -> "LoRALinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_mode=lora_mode,
            r_null=r_null,
            damping_lambda=damping_lambda,
            shared_input_group=shared_input_group,
            bias=linear.bias is not None,
            fp32_master=fp32_master,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            layer.weight.data.copy_(linear.weight.data)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.data.copy_(linear.bias.data)
            layer._w_master_cpu = layer.weight.detach().to(device="cpu", dtype=torch.float32).clone()
        return layer

    @torch.no_grad()
    def _reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @staticmethod
    def _apply_right_projector(
        mat: torch.Tensor,
        U_r: Optional[torch.Tensor],
        d_r: Optional[torch.Tensor],
        d_tail: float = 0.0,
    ) -> torch.Tensor:
        if U_r is None or d_r is None:
            return mat * (1.0 - d_tail) if d_tail > 0.0 else mat
        if d_tail > 0.0:
            return mat * (1.0 - d_tail) - (((mat @ U_r) * (d_r - d_tail)) @ U_r.transpose(0, 1))
        return mat - (((mat @ U_r) * d_r) @ U_r.transpose(0, 1))

    @torch.no_grad()
    def prepare_for_task(self, U_r_cpu=None, d_r_cpu=None, d_tail: float = 0.0) -> None:
        self._reset_lora()
        device = self.weight.device
        w_dtype = self.weight.dtype
        self.d_tail = float(d_tail)

        if self.lora_mode == "null_space" and U_r_cpu is not None and d_r_cpu is not None:
            U_r_f32 = U_r_cpu.to(device="cpu", dtype=torch.float32)
            d_r_f32 = d_r_cpu.to(device="cpu", dtype=torch.float32)
            if not (torch.isfinite(U_r_f32).all() and torch.isfinite(d_r_f32).all()):
                raise RuntimeError("Non-finite spectral projector (U_r / d_r) passed to LoRALinear.prepare_for_task().")
            proj_dtype = torch.float32 if w_dtype == torch.float16 else w_dtype
            self.U_r = U_r_f32.to(device=device, dtype=proj_dtype)
            self.d_r = d_r_f32.to(device=device, dtype=proj_dtype)
            self.lora_A.requires_grad = True
            self.lora_B.requires_grad = True
        elif self.lora_mode == "keeplora":
            # KeepLoRA (ICLR 2026): project A_t into orthogonal complement {M'_{t-1}}^perp
            # so A_t U_r = 0 exactly, and freeze A_t while training only B_t (Proposition 1).
            self.U_r = None
            self.d_r = None
            if U_r_cpu is not None:
                U_r_f32 = U_r_cpu.to(device="cpu", dtype=torch.float32)
                if not torch.isfinite(U_r_f32).all():
                    raise RuntimeError("Non-finite U_r passed to KeepLoRA prepare_for_task().")
                a_cpu = self.lora_A.detach().to(device="cpu", dtype=torch.float32)
                orig_norms = a_cpu.norm(dim=1, keepdim=True).clamp_min(1e-8)
                # Orthogonal projection: A_proj = A - (A U_r) U_r^T (applied twice for numerical precision)
                a_proj = a_cpu - (a_cpu @ U_r_f32) @ U_r_f32.transpose(0, 1)
                a_proj = a_proj - (a_proj @ U_r_f32) @ U_r_f32.transpose(0, 1)
                proj_norms = a_proj.norm(dim=1, keepdim=True).clamp_min(1e-8)
                a_proj = a_proj * (orig_norms / proj_norms)
                self.lora_A.data.copy_(a_proj.to(device=device, dtype=torch.float32))
            self.lora_A.requires_grad = False
            self.lora_B.requires_grad = True
        else:
            self.U_r = None
            self.d_r = None
            self.lora_A.requires_grad = True
            self.lora_B.requires_grad = True

        self.is_merged = False

    @torch.no_grad()
    def get_effective_delta_w(self, U_r_cpu=None, d_r_cpu=None, d_tail: Optional[float] = None) -> torch.Tensor:
        a = self.lora_A.detach().to(device="cpu", dtype=torch.float32)
        b = self.lora_B.detach().to(device="cpu", dtype=torch.float32)
        delta_raw = self.scaling * (b @ a)
        if self.lora_mode == "null_space":
            if U_r_cpu is None and self.U_r is not None:
                U_r_f32 = self.U_r.detach().to(device="cpu", dtype=torch.float32)
                d_r_f32 = self.d_r.detach().to(device="cpu", dtype=torch.float32)
            elif U_r_cpu is not None and d_r_cpu is not None:
                U_r_f32 = U_r_cpu.to(device="cpu", dtype=torch.float32)
                d_r_f32 = d_r_cpu.to(device="cpu", dtype=torch.float32)
            else:
                U_r_f32, d_r_f32 = None, None
            eff_d_tail = self.d_tail if d_tail is None else float(d_tail)
            return self._apply_right_projector(delta_raw, U_r_f32, d_r_f32, d_tail=eff_d_tail)
        return delta_raw

    @torch.no_grad()
    def merge_after_task(self, U_r_cpu=None, d_r_cpu=None, d_tail: Optional[float] = None) -> torch.Tensor:
        if self.is_merged:
            return torch.zeros(self.out_features, self.in_features, dtype=torch.float32)
        delta_w = self.get_effective_delta_w(U_r_cpu=U_r_cpu, d_r_cpu=d_r_cpu, d_tail=d_tail)
        if not torch.isfinite(delta_w).all():
            bad = int((~torch.isfinite(delta_w)).sum().item())
            raise RuntimeError(f"Non-finite delta_w in LoRALinear.merge_after_task() ({bad} entries).")
        if self.fp32_master:
            self._w_master_cpu.add_(delta_w)
            self.weight.data.copy_(self._w_master_cpu.to(device=self.weight.device, dtype=self.weight.dtype))
        else:
            self.weight.data.add_(delta_w.to(device=self.weight.device, dtype=self.weight.dtype))
            self._w_master_cpu = self.weight.detach().to(device="cpu", dtype=torch.float32).clone()
        self.U_r = None
        self.d_r = None
        self.d_tail = 0.0
        self.is_merged = True
        return delta_w

    def _project_input(self, x: torch.Tensor) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        b = None
        if self.bias is not None:
            b = self.bias if self.bias.dtype == x.dtype else self.bias.to(dtype=x.dtype)
        out = F.linear(x, w, b)
        if self.is_merged:
            return out
        x_in = self._project_input(x) if self.lora_mode == "null_space" else x
        a = self.lora_A.to(dtype=x_in.dtype)
        b_mat = self.lora_B.to(dtype=x_in.dtype)
        delta = F.linear(F.linear(self.lora_dropout(x_in), a), b_mat) * self.scaling
        return out + delta

    def export_continual_state(self) -> Dict[str, torch.Tensor]:
        return {"w_master_cpu": self._w_master_cpu.clone()}

    @torch.no_grad()
    def load_continual_state(self, state: Dict[str, torch.Tensor]) -> None:
        self._w_master_cpu = state["w_master_cpu"].to(device="cpu", dtype=torch.float32).clone()
        self.weight.data.copy_(self._w_master_cpu.to(device=self.weight.device, dtype=self.weight.dtype))
        self.U_r = None
        self.d_r = None
        self.is_merged = True


def infer_shared_input_group(module_name: str) -> str:
    """
    Group attention projections sharing identical input activations (`q_proj`, `k_proj`, `v_proj`)
    under a common key `<parent>_qkv` to halve/third covariance RAM and projection compute.
    """
    parts = module_name.split(".")
    leaf = parts[-1]
    parent = ".".join(parts[:-1])
    if leaf in ("q_proj", "k_proj", "v_proj", "query", "key", "value"):
        return f"{parent}._qkv" if parent else "_qkv"
    return module_name


_BLOCK_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|resblocks|h)\.(\d+)(?:\.|$)")


def extract_block_index(module_name: str) -> Optional[int]:
    """Extract Transformer block index from module path (e.g. `...layers.7.self_attn.q_proj` -> 7)."""
    m = _BLOCK_IDX_RE.search(module_name)
    return int(m.group(1)) if m is not None else None


def _matches_target(
    name: str,
    target_modules: Union[Sequence[str], str],
    prefix_filter: Optional[Union[str, Sequence[str]]] = None,
    min_layer_idx: Optional[int] = None,
    max_layer_idx: Optional[int] = None,
) -> bool:
    if prefix_filter:
        prefixes = [prefix_filter] if isinstance(prefix_filter, str) else list(prefix_filter)
        if not any(
            name == p or name.startswith(p + ".") or ("." + p + ".") in name or name.endswith("." + p)
            for p in prefixes
        ):
            return False

    if min_layer_idx is not None or max_layer_idx is not None:
        blk = extract_block_index(name)
        if blk is not None:
            if min_layer_idx is not None and blk < int(min_layer_idx):
                return False
            if max_layer_idx is not None and blk > int(max_layer_idx):
                return False

    if isinstance(target_modules, str):
        return re.fullmatch(target_modules, name) is not None
    leaf = name.split(".")[-1]
    return any(leaf == t or name.endswith("." + t) or name == t for t in target_modules)


def _compute_layer_alpha(
    base_alpha: float,
    layer_idx: int,
    total_layers: int,
    alpha_schedule: str = "uniform",
    alpha_min_ratio: float = 0.5,
) -> float:
    """Support uniform alpha or KeepLoRA++-inspired shallow-to-deep scaling (Ablation 8)."""
    if alpha_schedule == "uniform" or total_layers <= 1:
        return float(base_alpha)
    if alpha_schedule == "shallow_to_deep":
        frac = layer_idx / float(total_layers - 1)
        scale = alpha_min_ratio + (1.0 - alpha_min_ratio) * frac
        return float(base_alpha) * scale
    raise ValueError(f"Unknown alpha_schedule={alpha_schedule!r}")


def inject_adapters(
    model: nn.Module,
    method: str = "sns_quanta",
    target_modules: Union[Sequence[str], str] = ("q_proj", "v_proj"),
    prefix_filter: Optional[Union[str, Sequence[str]]] = None,
    per_dim_features: Optional[Sequence[int]] = None,
    alpha: float = 1.0,
    alpha_schedule: str = "uniform",
    alpha_min_ratio: float = 0.5,
    r_null: int = 192,
    damping_lambda: float = 0.75,
    quanta_dropout: float = 0.0,
    init_mode: str = "kaiming",
    merge_denoising_energy: float = 1.0,
    merge_denoising_mode: str = "hard",
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    share_qkv_covariance: bool = True,
    fp32_master: bool = True,
    materialize_threshold: int = 2048,
    dense_projector_max_dim: int = 1024,
    use_opt_einsum: bool = True,
    decompose_openai_mha: bool = True,
    freeze_base: bool = True,
    min_layer_idx: Optional[int] = None,
    max_layer_idx: Optional[int] = None,
    proj_alpha_scale: Optional[Dict[str, float]] = None,
    depth_global_indexing: bool = False,
) -> Dict[str, Union[SNSQuanTALinear, LoRALinear]]:
    """
    Freeze all base weights and inject SNS-QuanTA, Vanilla QuanTA, or LoRA into target layers.

    Args:
        model: Base CLIP, LLaVA, or generic PyTorch model.
        method: One of {"sns_quanta", "vanilla_quanta", "lora"}.
        target_modules: Leaf names or regex for `nn.Linear` modules to adapt.
        prefix_filter: Optional submodule prefix(es) restricting adaptation scope
                       (e.g., "vision_model" for HF CLIP, "visual" for OpenAI CLIP,
                       "language_model" for LLaVA-1.5-7B).
    Returns:
        Ordered dict mapping full module names to injected adapter layers.
    """
    method = method.lower().replace("-", "_")
    alias_map = {
        "ns_lora": "null_space_lora",
        "keep_lora": "keeplora",
    }
    method = alias_map.get(method, method)
    valid_methods = ("sns_quanta", "vanilla_quanta", "lora", "null_space_lora", "keeplora")
    if method not in valid_methods:
        raise ValueError(f"Unsupported method={method!r}. Expected one of {valid_methods}.")

    # Automatically decompose OpenAI CLIP MultiheadAttention if present inside prefix_filter
    if decompose_openai_mha:
        if isinstance(prefix_filter, str):
            decompose_openai_clip_attention(model, prefix_filter=prefix_filter)
        elif prefix_filter is None:
            decompose_openai_clip_attention(model, prefix_filter=None)
        else:
            for pf in prefix_filter:
                decompose_openai_clip_attention(model, prefix_filter=pf)

    # Freeze all parameters in the entire model first (skip on secondary encoder calls)
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    matched_names: List[str] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not isinstance(module, (SNSQuanTALinear, LoRALinear)):
            if _matches_target(
                name,
                target_modules,
                prefix_filter=prefix_filter,
                min_layer_idx=min_layer_idx,
                max_layer_idx=max_layer_idx,
            ):
                matched_names.append(name)

    if not matched_names:
        sample_linears = [
            n for n, m in model.named_modules() if isinstance(m, nn.Linear)
        ][:10]
        raise ValueError(
            f"No nn.Linear modules matched target_modules={target_modules!r} "
            f"with prefix_filter={prefix_filter!r}, min_layer_idx={min_layer_idx!r}. "
            f"Sample nn.Linear names: {sample_linears}"
        )

    injected: Dict[str, Union[SNSQuanTALinear, LoRALinear]] = {}
    total_layers = len(matched_names)

    # Block-aligned depth indexing (matches KeepLoRA++ Eq. 9: q/k/v/out inside the same
    # Transformer block receive the exact same depth-scaled alpha_l).
    # When `depth_global_indexing=True` with partial `min_layer_idx > 0` (e.g. deep blocks 6..11),
    # anchor `blk_min = 0` so deep blocks keep their true global depth ratio (6/11..11/11) instead
    # of being compressed down to `alpha_min_ratio`.
    parsed_blocks = [extract_block_index(n) for n in matched_names]
    use_block_depth = all(b is not None for b in parsed_blocks)
    if use_block_depth:
        blk_min = 0 if depth_global_indexing else min(b for b in parsed_blocks if b is not None)
        blk_max = max(b for b in parsed_blocks if b is not None)
        depth_total = (blk_max - blk_min) + 1
    else:
        blk_min = 0
        depth_total = total_layers

    for idx, name in enumerate(matched_names):
        parent_name = ".".join(name.split(".")[:-1])
        child_name = name.split(".")[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        old_linear = getattr(parent, child_name)

        depth_idx = (parsed_blocks[idx] - blk_min) if use_block_depth else idx  # type: ignore[operator]
        proj_mult = float(proj_alpha_scale.get(child_name, 1.0)) if proj_alpha_scale else 1.0

        layer_alpha = _compute_layer_alpha(
            base_alpha=alpha,
            layer_idx=depth_idx,
            total_layers=depth_total,
            alpha_schedule=alpha_schedule,
            alpha_min_ratio=alpha_min_ratio,
        ) * proj_mult

        if method in ("sns_quanta", "vanilla_quanta"):
            layer_pdf = (
                list(per_dim_features)
                if per_dim_features is not None
                else auto_factorize_dim(max(old_linear.in_features, old_linear.out_features), num_dims=4)
            )
            eff_r_null = r_null if method == "sns_quanta" else 0
            shared_group = infer_shared_input_group(name) if share_qkv_covariance else name
            new_layer = SNSQuanTALinear.from_linear(
                old_linear,
                per_dim_features=layer_pdf,
                alpha=layer_alpha,
                r_null=eff_r_null,
                damping_lambda=damping_lambda,
                quanta_dropout=quanta_dropout,
                shared_input_group=shared_group,
                fp32_master=fp32_master,
                materialize_threshold=materialize_threshold,
                dense_projector_max_dim=dense_projector_max_dim,
                use_opt_einsum=use_opt_einsum,
                init_mode=init_mode,
                merge_denoising_energy=merge_denoising_energy,
                merge_denoising_mode=merge_denoising_mode,
            )
        else:
            lora_mode = {
                "lora": "standard",
                "null_space_lora": "null_space",
                "keeplora": "keeplora",
            }[method]
            eff_r_null = r_null if lora_mode in ("null_space", "keeplora") else 0
            shared_group = (
                (infer_shared_input_group(name) if share_qkv_covariance else name)
                if lora_mode in ("null_space", "keeplora")
                else None
            )
            eff_lora_alpha = _compute_layer_alpha(
                base_alpha=lora_alpha,
                layer_idx=depth_idx,
                total_layers=depth_total,
                alpha_schedule=alpha_schedule,
                alpha_min_ratio=alpha_min_ratio,
            ) * proj_mult
            new_layer = LoRALinear.from_linear(
                old_linear,
                r=lora_r,
                lora_alpha=eff_lora_alpha,
                lora_dropout=lora_dropout,
                lora_mode=lora_mode,
                r_null=eff_r_null,
                damping_lambda=damping_lambda,
                shared_input_group=shared_group,
                fp32_master=fp32_master,
            )

        if hasattr(old_linear, "_hf_hook"):
            try:
                from accelerate.hooks import add_hook_to_module
                add_hook_to_module(new_layer, old_linear._hf_hook)
            except Exception:
                pass

        setattr(parent, child_name, new_layer)
        injected[name] = new_layer

    return injected


def get_sns_quanta_layers(model: nn.Module) -> Dict[str, SNSQuanTALinear]:
    """Return all SNSQuanTALinear modules inside `model`."""
    return {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, SNSQuanTALinear)
    }


def get_covariance_layers(model: nn.Module) -> Dict[str, Union[SNSQuanTALinear, LoRALinear]]:
    """
    Return all adapter modules requiring input covariance tracking & spectral projection:
    - SNSQuanTALinear with r_null > 0 (`sns_quanta`)
    - LoRALinear with lora_mode in {"null_space", "keeplora"} (`null_space_lora`, `keeplora`)
    """
    out: Dict[str, Union[SNSQuanTALinear, LoRALinear]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, SNSQuanTALinear) and mod.r_null > 0:
            out[name] = mod
        elif isinstance(mod, LoRALinear) and mod.lora_mode in ("null_space", "keeplora"):
            out[name] = mod
    return out


def get_adapter_layers(model: nn.Module) -> Dict[str, Union[SNSQuanTALinear, LoRALinear]]:
    """Return all SNSQuanTALinear and LoRALinear adapter modules inside `model`."""
    return {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, (SNSQuanTALinear, LoRALinear))
    }


def compute_total_tensor_anchor_loss(
    model: nn.Module,
    mu: float,
    layers: Optional[Iterable[SNSQuanTALinear]] = None,
) -> torch.Tensor:
    """
    Compute Pillar 3 Tensor-Anchor Regularization across all SNSQuanTALinear layers:
        L_anchor = (mu / 2) * sum_{l in A} sum_a || T_{t,l}^{(a)} - S_{t,l}^{(a)} ||_F^2

    Vectorized per device via `torch._foreach_sub` + flat dot reduction (eliminates ~1,700
    small CUDA kernel launches and `named_modules()` traversal per step while remaining
    100% NaN-free at initialization where T == S).
    """
    layer_list = list(layers) if layers is not None else list(get_sns_quanta_layers(model).values())
    if mu <= 0.0 or not layer_list:
        device = next(model.parameters()).device
        return torch.zeros((), dtype=torch.float32, device=device)

    params_by_dev: Dict[torch.device, List[torch.Tensor]] = {}
    anchors_by_dev: Dict[torch.device, List[torch.Tensor]] = {}
    for layer in layer_list:
        if layer.is_merged:
            continue
        for key in layer._gate_keys:
            param = layer.quanta_weights[key]
            anchor = getattr(layer, f"anchor_{key}")
            p_f32 = param if param.dtype == torch.float32 else param.float()
            a_f32 = anchor if anchor.dtype == torch.float32 else anchor.float()
            dev = p_f32.device
            if dev not in params_by_dev:
                params_by_dev[dev] = []
                anchors_by_dev[dev] = []
            params_by_dev[dev].append(p_f32)
            anchors_by_dev[dev].append(a_f32)

    if not params_by_dev:
        device = next(model.parameters()).device
        return torch.zeros((), dtype=torch.float32, device=device)

    total: Optional[torch.Tensor] = None
    for dev, p_list in params_by_dev.items():
        a_list = anchors_by_dev[dev]
        diffs = torch._foreach_sub(p_list, a_list)
        flat = torch.cat([d.reshape(-1) for d in diffs])
        dev_loss = 0.5 * torch.sum(flat * flat)
        if total is None:
            total = dev_loss
        else:
            # Handle multi-GPU sharded LLaVA (T4x2): accumulate onto first adapter's device
            total = total + dev_loss.to(device=total.device)
    assert total is not None
    return float(mu) * total


def count_parameters(model: nn.Module) -> Dict[str, float]:
    """Count total, trainable, and percentage of trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable / max(total, 1)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": pct,
    }
