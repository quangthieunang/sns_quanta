"""
Continual Learning Training & Evaluation Engine for CLIP ViT-B/16 on MTIL.

Implements Algorithm 1 from SNS_QuanTA_Proposal.md end-to-end:
- Supports HuggingFace CLIPModel, OpenAI/open_clip models, and lightweight dual-encoders.
- Pre-computes frozen normalized class text prototypes per task (Text Encoder frozen).
- Runs sequential tasks with:
    Step A: Spectral soft projector (U_r, d_r) & pre-merged FP32 initialization
    Step B: AMP-safe AdamW (weight_decay=0.0) + Cosine schedule + Tensor-Anchor loss
    Step C: Lossless CPU FP32 merging + Effective Rank measurement
    Step D: Scale-invariant input covariance collection on stratified subset D_tilde_t
    Step E: Full T-task evaluation (populating T x T matrix for Transfer, Avg, Last, BWT)
    Step F: Atomic Kaggle checkpoint save & CSV/JSON/Markdown export
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from ..core.covariance import CovarianceCollector, FisherCovarianceCollector, SharedCovarianceRegistry
from ..core.injector import (
    LoRALinear,
    compute_total_tensor_anchor_loss,
    count_parameters,
    get_adapter_layers,
    get_covariance_layers,
    get_sns_quanta_layers,
)
from ..core.sns_quanta_layer import SNSQuanTALinear
from ..data.mtil_datasets import MTILTaskData, build_representative_subset
from ..utils.hardware import (
    HardwareConfig,
    build_grad_scaler,
    cleanup_cuda,
    get_amp_context,
    get_peak_vram_mb,
    reset_peak_vram,
)
from ..utils.logging_utils import ExperimentLogger
from .checkpoint import ContinualCheckpointManager
from .metrics import StepSpeedTracker, compute_cl_metrics, compute_effective_rank


def _unwrap_feature_tensor(out: Any) -> torch.Tensor:
    """Safely extract feature tensor across transformers v4/v5 and open_clip outputs."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Cannot extract tensor from output of type {type(out)}")


class _FrozenVisionTeacher(nn.Module):
    """
    Lightweight frozen Vision Encoder clone for Rehearsal-Free Dual Orthogonal Semantic
    Distillation (L_orth-KD). Strips all SNSQuanTALinear/LoRALinear wrappers back to plain
    `nn.Linear` so CPU master RAM overhead is 0 and GPU VRAM is minimal (~344MB FP32 on
    CLIP ViT-B/16, matching student autocast(fp16/bf16) without T4 FP16 LayerNorm overflow).
    """

    def __init__(self, source_model: nn.Module, device: torch.device):
        super().__init__()
        self._sync_pairs: List[Tuple[str, nn.Linear]] = []
        if hasattr(source_model, "vision_model") and hasattr(source_model, "visual_projection"):
            self.mode = "hf"
            self.vision_model = copy.deepcopy(source_model.vision_model)
            self.visual_projection = copy.deepcopy(source_model.visual_projection)
            self._strip_subroot(self.vision_model, "vision_model")
            self._strip_subroot(self.visual_projection, "visual_projection")
        elif hasattr(source_model, "visual"):
            self.mode = "open_clip"
            self.visual = copy.deepcopy(source_model.visual)
            self._strip_subroot(self.visual, "visual")
        else:
            self.mode = "full"
            self.full_model = copy.deepcopy(source_model)
            self._strip_subroot(self.full_model, "")

        self.to(device=device, dtype=torch.float32)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def _strip_subroot(self, root: nn.Module, source_prefix: str) -> None:
        if isinstance(root, (SNSQuanTALinear, LoRALinear)):
            # Direct root wrapper unlikely, handled safely
            return
        targets: List[Tuple[str, nn.Linear]] = []
        for name, mod in root.named_modules():
            if isinstance(mod, (SNSQuanTALinear, LoRALinear)):
                targets.append((name, mod))
        for name, old_mod in targets:
            parts = name.split(".")
            parent = root.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root
            child_name = parts[-1]
            plain = nn.Linear(
                old_mod.in_features,
                old_mod.out_features,
                bias=(old_mod.bias is not None),
                device=old_mod.weight.device,
                dtype=torch.float32,
            )
            with torch.no_grad():
                plain.weight.copy_(old_mod.weight.detach().float())
                if old_mod.bias is not None and plain.bias is not None:
                    plain.bias.copy_(old_mod.bias.detach().float())
            setattr(parent, child_name, plain)
            full_src_name = f"{source_prefix}.{name}" if source_prefix else name
            self._sync_pairs.append((full_src_name, plain))

    @torch.no_grad()
    def sync_from(self, source_model: nn.Module) -> None:
        """Fast (<2ms) in-place sync of merged adapter weights from student into prev teacher."""
        for full_src_name, dst_linear in self._sync_pairs:
            src_mod = source_model.get_submodule(full_src_name)
            dst_linear.weight.copy_(src_mod.weight.detach().to(device=dst_linear.weight.device, dtype=torch.float32))
            if dst_linear.bias is not None and getattr(src_mod, "bias", None) is not None:
                dst_linear.bias.copy_(src_mod.bias.detach().to(device=dst_linear.bias.device, dtype=torch.float32))

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if self.mode == "hf":
            v_out = self.vision_model(pixel_values=images)
            pooled = v_out.pooler_output if hasattr(v_out, "pooler_output") and v_out.pooler_output is not None else v_out[1]
            feats = self.visual_projection(pooled)
        elif self.mode == "open_clip":
            feats = _unwrap_feature_tensor(self.visual(images))
        else:
            if hasattr(self.full_model, "get_image_features"):
                feats = _unwrap_feature_tensor(self.full_model.get_image_features(pixel_values=images))
            elif hasattr(self.full_model, "encode_image"):
                feats = _unwrap_feature_tensor(self.full_model.encode_image(images))
            else:
                feats = _unwrap_feature_tensor(self.full_model(images))
        return F.normalize(feats.float(), dim=-1)


class _FrozenTextTeacher(nn.Module):
    """
    Lightweight stripped Task-0 Text Encoder kept on CPU FP32 (0 MB persistent GPU VRAM)
    so Task-0 text anchors `t_c^(0)` and semantic cones `Q_t` are computed strictly online
    when Task `t` arrives — eliminating any peeking at future task labels at Step 0 while
    remaining 100% invariant across Auto-Resume restarts.
    """

    def __init__(self, source_model: nn.Module):
        super().__init__()
        has_hf_text = (
            hasattr(source_model, "text_model")
            and hasattr(source_model, "text_projection")
            and type(source_model.text_model).forward is not nn.Module.forward
        )
        if has_hf_text:
            self.mode = "hf"
            self.text_model = copy.deepcopy(source_model.text_model)
            self.text_projection = copy.deepcopy(source_model.text_projection)
            self._strip_subroot(self.text_model)
            self._strip_subroot(self.text_projection)
        else:
            self.mode = "full"
            self.full_model = copy.deepcopy(source_model)
            self._strip_subroot(self.full_model)

        self.to(device="cpu", dtype=torch.float32)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @staticmethod
    def _strip_subroot(root: nn.Module) -> None:
        if isinstance(root, (SNSQuanTALinear, LoRALinear)):
            return
        targets: List[Tuple[str, nn.Linear]] = []
        for name, mod in root.named_modules():
            if isinstance(mod, (SNSQuanTALinear, LoRALinear)):
                targets.append((name, mod))
        for name, old_mod in targets:
            parts = name.split(".")
            parent = root.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root
            child_name = parts[-1]
            plain = nn.Linear(
                old_mod.in_features,
                old_mod.out_features,
                bias=(old_mod.bias is not None),
                device="cpu",
                dtype=torch.float32,
            )
            with torch.no_grad():
                plain.weight.copy_(old_mod.weight.detach().to(device="cpu", dtype=torch.float32))
                if old_mod.bias is not None and plain.bias is not None:
                    plain.bias.copy_(old_mod.bias.detach().to(device="cpu", dtype=torch.float32))
            setattr(parent, child_name, plain)

    @torch.no_grad()
    def encode_tokenized(self, text_backend: str, tokenized: Any) -> torch.Tensor:
        if text_backend == "hf":
            tok_cpu = {
                k: (v.detach().to(device="cpu") if isinstance(v, torch.Tensor) else v)
                for k, v in tokenized.items()
            }
            if self.mode == "hf":
                t_out = self.text_model(**tok_cpu)
                pooled = (
                    t_out.pooler_output
                    if hasattr(t_out, "pooler_output") and t_out.pooler_output is not None
                    else t_out[1]
                )
                feats = self.text_projection(pooled)
            else:
                feats = _unwrap_feature_tensor(self.full_model.get_text_features(**tok_cpu))
        else:
            tok_cpu = tokenized.detach().to(device="cpu") if isinstance(tokenized, torch.Tensor) else tokenized
            feats = _unwrap_feature_tensor(self.full_model.encode_text(tok_cpu))
        return F.normalize(feats.float(), dim=-1)


class CLIPContinualTrainer:
    """
    Unified Continual Learning Trainer for CLIP (SNS-QuanTA, Vanilla QuanTA, or LoRA).
    """

    def __init__(
        self,
        model: nn.Module,
        tasks: Sequence[MTILTaskData],
        hw: HardwareConfig,
        config: Dict[str, Any],
        logger: ExperimentLogger,
        text_encoder_fn: Optional[Callable[[MTILTaskData, torch.device], torch.Tensor]] = None,
        processor: Any = None,
        checkpoint_dir: Optional[str] = None,
    ):
        self.model = model
        self.tasks = list(tasks)
        self.hw = hw
        self.config = config
        self.logger = logger
        self.processor = processor
        self._custom_text_encoder_fn = text_encoder_fn

        self.method = str(config.get("method", "sns_quanta")).lower().replace("-", "_")
        self.mu = float(config.get("anchor_mu", 0.02)) if self.method in ("sns_quanta", "vanilla_quanta") else 0.0
        self.text_anchor_gamma = float(config.get("text_anchor_gamma", 0.0))
        self.historical_text_anchor_gamma = float(config.get("historical_text_anchor_gamma", 0.0))
        self.historical_text_max_classes = max(1, int(config.get("historical_text_max_classes", 64)))
        self.vision_orth_gamma = float(config.get("vision_orth_gamma", 0.0))
        self.vision_orth_prev_gamma = float(config.get("vision_orth_prev_gamma", 0.0))
        self.vision_orth_cone_energy = float(config.get("vision_orth_cone_energy", 0.99))
        self.vision_orth_max_cone_ratio = float(config.get("vision_orth_max_cone_ratio", 0.65))
        self.label_smoothing = float(config.get("label_smoothing", 0.0))
        self.ema_decay = float(config.get("ema_decay", 0.0))
        self.ema_start_ratio = float(config.get("ema_start_ratio", 0.7))
        raw_cov_mode = str(config.get("cov_mode", "input")).lower()
        self.cov_mode = "fisher" if raw_cov_mode == "gsw" else raw_cov_mode
        if self.cov_mode not in ("input", "fisher", "causal_mask"):
            raise ValueError(
                f"Unsupported cov_mode={raw_cov_mode!r}. Expected 'input', 'fisher' ('gsw'), or 'causal_mask'."
            )
        self.fisher_temperature = float(config.get("fisher_temperature", 35.0))
        self.use_visual_prototypes = bool(config.get("use_visual_prototypes", False))
        self.proto_eval_alpha = float(config.get("proto_eval_alpha", 0.5))
        self.eval_zero_shot = bool(config.get("eval_zero_shot", True))
        self.cache_frozen_text_layers = bool(config.get("cache_frozen_text_layers", True))
        self.lr = float(config.get("lr", 5e-4))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.epochs_per_task = int(config.get("epochs_per_task", 5))
        self.batch_size = int(config.get("batch_size", 64))
        self.eval_batch_size = int(config.get("eval_batch_size", 128))
        self.num_workers = int(config.get("num_workers", 2))
        self.warmup_ratio = float(config.get("warmup_ratio", 0.05))
        self.max_grad_norm = float(config.get("max_grad_norm", 1.0))
        self.cov_max_samples = int(config.get("cov_max_samples", 2048))
        self.seed = int(config.get("seed", 42))
        self.eigh_device = str(config.get("eigh_device", hw.recommended_eigh_device))
        self.min_steps_per_task = config.get("min_steps_per_task", None)
        self.max_steps_per_task = config.get("max_steps_per_task", None)
        self.early_stop_loss = config.get("early_stop_loss", None)
        self.early_stop_min_steps = int(config.get("early_stop_min_steps", 2500))

        # Build shared covariance registry for SNS-QuanTA, Null-Space LoRA, and KeepLoRA
        self.sns_layers = get_sns_quanta_layers(self.model)
        self._sns_layer_list = list(self.sns_layers.values())
        self.cov_layers = get_covariance_layers(self.model)
        self.adapter_layers = get_adapter_layers(self.model)
        self.has_text_adapters: bool = any(
            ("text_model" in name.lower()) or ("transformer" in name.lower() and "visual" not in name.lower())
            for name in self.adapter_layers
        )

        if self.method in ("sns_quanta", "null_space_lora", "keeplora") and self.cov_layers:
            proj_mode = "hard" if self.method == "keeplora" else str(config.get("projection_mode", "soft"))
            self.registry: Optional[SharedCovarianceRegistry] = SharedCovarianceRegistry(
                eps=float(config.get("cov_eps", 1e-6)),
                trace_normalize=bool(config.get("trace_normalize", True)),
                projection_mode=proj_mode,
                time_scaling=str(config.get("time_scaling", "none")),
                tail_floor_damping=bool(config.get("tail_floor_damping", False)),
                hard_core_energy=float(config.get("hard_core_energy", 0.0)),
                hard_core_damping=float(config.get("hard_core_damping", 0.99)),
                max_hard_core_ratio=float(config.get("max_hard_core_ratio", 0.45)),
                adaptive_damping=bool(config.get("adaptive_damping", False)),
                open_ratio=float(config.get("open_ratio", 0.75)),
                open_gain_threshold=float(config.get("open_gain_threshold", 0.5)),
            )
            self.registry.register_layers(self.cov_layers)

            eps_w_vis = float(config.get("pretrained_energy_vision", 0.0))
            eps_w_txt = float(config.get("pretrained_energy_text", 0.0))
            if eps_w_vis > 0.0 or eps_w_txt > 0.0:
                self.registry.init_pretrained_subspaces(
                    self.cov_layers,
                    energy_ratio_vision=eps_w_vis,
                    energy_ratio_text=eps_w_txt,
                    svd_device=self.eigh_device,
                )
            else:
                default_prior = 0.5 if self.method == "keeplora" else 0.0
                prior_beta = float(config.get("pretrained_prior_beta", default_prior))
                if self.method == "keeplora" and prior_beta <= 0.0:
                    prior_beta = 0.5
                if prior_beta > 0.0:
                    self.registry.init_pretrained_prior(self.cov_layers, beta=prior_beta)
        else:
            self.registry = None

        ckpt_root = checkpoint_dir or str(self.logger.output_dir / "checkpoints")
        self.ckpt_manager = ContinualCheckpointManager(
            checkpoint_dir=ckpt_root,
            keep_per_task_history=bool(config.get("keep_per_task_checkpoints", False)),
        )

        self._text_feature_cache: Dict[str, torch.Tensor] = {}
        # Strictly-online Task-0 teachers & lazily populated task anchors/cones (zero peeking at
        # future task labels at Step 0; 100% invariant across Auto-Resume restarts because teachers
        # are snapshotted from the untouched Task-0 backbone BEFORE any checkpoint is loaded).
        self._pretrained_text_anchors: Dict[str, torch.Tensor] = {}
        self._pretrained_mean_text_protos: Dict[str, torch.Tensor] = {}
        self._teacher_t0: Optional[_FrozenTextTeacher] = None
        need_t0_text = (
            self._custom_text_encoder_fn is None
            and self.processor is not None
            and (
                (self.has_text_adapters and self.text_anchor_gamma > 0.0)
                or self.vision_orth_gamma > 0.0
                or self.vision_orth_prev_gamma > 0.0
            )
        )
        if need_t0_text:
            self._teacher_t0 = _FrozenTextTeacher(self.model)

        # Rehearsal-Free Dual Orthogonal Semantic Distillation vision teachers
        self._teacher_v0: Optional[_FrozenVisionTeacher] = None
        self._teacher_prev: Optional[_FrozenVisionTeacher] = None
        if self.vision_orth_gamma > 0.0 or self.vision_orth_prev_gamma > 0.0:
            self._teacher_v0 = _FrozenVisionTeacher(self.model, device=self.hw.torch_device)
            if self.vision_orth_prev_gamma > 0.0:
                self._teacher_prev = _FrozenVisionTeacher(self.model, device=self.hw.torch_device)

        # Historical seen-class text prototypes t_{k,c}^{(k)} (rehearsal-free: seen labels + adapted
        # embeddings only, persisted across Auto-Resume to prevent Text Encoder forgetting)
        self._seen_text_anchors: Dict[str, torch.Tensor] = {}

        # Optional Track-2 visual class prototypes (SNS-QuanTA++_cls, matched to KeepLoRA++_cls)
        self._visual_prototypes: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _get_pretrained_text_anchors_for_task(self, task: MTILTaskData) -> Optional[torch.Tensor]:
        """Compute Task-0 per-template text prototypes strictly online when `task` arrives."""
        if task.name in self._pretrained_text_anchors:
            return self._pretrained_text_anchors[task.name]
        if self._teacher_t0 is None or self.processor is None:
            return None
        text_backend, tokenized_sets = self._tokenize_train_prompt_sets(task)
        tpl_feats: List[torch.Tensor] = []
        for tok in tokenized_sets:
            f_t = self._teacher_t0.encode_tokenized(text_backend, tok)
            tpl_feats.append(f_t.detach().cpu().float())
        stacked = torch.stack(tpl_feats, dim=0)
        self._pretrained_text_anchors[task.name] = stacked
        return stacked

    @torch.no_grad()
    def _get_pretrained_mean_text_protos_for_task(self, task: MTILTaskData) -> Optional[torch.Tensor]:
        """Compute Task-0 mean class text prototypes strictly online when `task` arrives."""
        if task.name in self._pretrained_mean_text_protos:
            return self._pretrained_mean_text_protos[task.name]
        if self._custom_text_encoder_fn is not None:
            feats = self._custom_text_encoder_fn(task, self.hw.torch_device)
            mean_f = F.normalize(feats.detach().cpu().float(), dim=-1)
            self._pretrained_mean_text_protos[task.name] = mean_f
            return mean_f
        tpl_anchors = self._get_pretrained_text_anchors_for_task(task)
        if tpl_anchors is None or tpl_anchors.numel() == 0:
            return None
        mean_f = F.normalize(tpl_anchors.mean(dim=0), dim=-1)
        self._pretrained_mean_text_protos[task.name] = mean_f
        return mean_f

    @torch.no_grad()
    def _record_seen_text_anchors(self, task: MTILTaskData) -> None:
        """Record post-merge adapted per-template text prototypes for seen Task k (0 images stored)."""
        if (
            not self.has_text_adapters
            or self.historical_text_anchor_gamma <= 0.0
            or self._custom_text_encoder_fn is not None
            or self.processor is None
        ):
            return
        was_training = self.model.training
        self.model.eval()
        try:
            text_backend, tokenized_sets = self._tokenize_train_prompt_sets(task)
            tpl_feats: List[torch.Tensor] = []
            for tok in tokenized_sets:
                with get_amp_context(self.hw):
                    f_t = self._encode_text_trainable(text_backend, tok)
                tpl_feats.append(f_t.detach().cpu().float())
            self._seen_text_anchors[task.name] = torch.stack(tpl_feats, dim=0)
        finally:
            if was_training:
                self.model.train()

    @staticmethod
    def _slice_tokenized_prompts(text_backend: str, tokenized: Any, indices: torch.Tensor) -> Any:
        if text_backend == "hf":
            return {
                k: (v.index_select(0, indices) if isinstance(v, torch.Tensor) else v)
                for k, v in tokenized.items()
            }
        return tokenized.index_select(0, indices)

    @staticmethod
    def _compute_adaptive_ema_decay(base_decay: float, ema_steps: int) -> float:
        """
        Step-adaptive EMA decay ensuring the initial shadow at `ema_start_step` decays to
        < 1% weight (exp(-5) ~= 0.0067) by the final step even on short MTIL tasks
        (e.g., Flowers 320 steps, DTD 590 steps, Aircraft 1050 steps).
        """
        if base_decay <= 0.0 or ema_steps <= 1:
            return 0.0
        adaptive_cap = 1.0 - 5.0 / float(ema_steps)
        return float(min(base_decay, max(0.5, adaptive_cap)))

    def _build_task_semantic_cone(self, task: MTILTaskData) -> Optional[torch.Tensor]:
        """
        Compute orthonormal basis Q_t in R^{D x k_t} spanning Task t's class text prototypes E_t
        via Centered SVD + exact Gram-Schmidt orthogonalization of the class mean:
            mu_t = mean_c(E_t[c]),  E_cent = E_t - mu_t
            U_c = top-k_c left singular vectors of E_cent^T
            Q_t = orth([mu_t, U_c])
        Orthogonalizing `mu_t` directly against orthonormal `U_c` avoids unpivoted-QR column-drop
        bugs when `mu_t` lies in span(U_c), guaranteeing exact orthonormality and full span retention.
        """
        E_t = self._get_pretrained_mean_text_protos_for_task(task)
        if E_t is None or E_t.numel() == 0:
            return None
        E_f32 = E_t.to(device="cpu", dtype=torch.float32)  # (C_t, D)
        C_t, D = int(E_f32.shape[0]), int(E_f32.shape[1])
        max_k = max(1, int(math.floor(self.vision_orth_max_cone_ratio * float(D))))

        mean_vec = E_f32.mean(dim=0)  # (D,)
        mean_norm = float(mean_vec.norm().item())
        E_cent = E_f32 - mean_vec.unsqueeze(0)  # (C_t, D)

        U_kept: Optional[torch.Tensor] = None
        if C_t > 1:
            U_c, s_c, _ = torch.linalg.svd(E_cent.T, full_matrices=False)  # U_c: (D, min(D, C_t))
            valid = s_c > 1e-6
            if bool(valid.any().item()):
                U_c = U_c[:, valid]
                s_c = s_c[valid]
                energies = s_c.pow(2)
                tot = float(energies.sum().item())
                if tot > 1e-12:
                    cum = torch.cumsum(energies, dim=0) / tot
                    k_c = int((cum < self.vision_orth_cone_energy).sum().item()) + 1
                    k_c = max(1, min(k_c, int(s_c.numel()), max_k))
                    U_kept = U_c[:, :k_c]

        if mean_norm > 1e-8:
            mu_hat = mean_vec / mean_norm  # (D,)
            if U_kept is None:
                Q_t = mu_hat.unsqueeze(1).contiguous()
            else:
                # Double Gram-Schmidt against already-orthonormal U_kept
                mu_perp = mu_hat - U_kept @ (U_kept.T @ mu_hat)
                mu_perp = mu_perp - U_kept @ (U_kept.T @ mu_perp)
                perp_norm = float(mu_perp.norm().item())
                if perp_norm > 1e-5:
                    # Mean adds an independent direction; keep <= max_k columns total
                    if U_kept.shape[1] >= max_k:
                        U_kept = U_kept[:, : max(0, max_k - 1)]
                        if U_kept.shape[1] > 0:
                            mu_perp = mu_hat - U_kept @ (U_kept.T @ mu_hat)
                            mu_perp = mu_perp - U_kept @ (U_kept.T @ mu_perp)
                        else:
                            mu_perp = mu_hat
                        perp_norm = float(mu_perp.norm().item())
                    mu_col = (mu_perp / max(perp_norm, 1e-12)).unsqueeze(1)
                    Q_t = torch.cat([mu_col, U_kept], dim=1).contiguous() if U_kept.shape[1] > 0 else mu_col.contiguous()
                else:
                    # mu_hat already lies inside span(U_kept): keep all independent columns of U_kept
                    Q_t = U_kept.contiguous()
        elif U_kept is not None:
            Q_t = U_kept.contiguous()
        else:
            return None

        return Q_t.to(device=self.hw.torch_device, dtype=torch.float32)

    @torch.no_grad()
    def _init_visual_prototypes(self, task: MTILTaskData) -> torch.Tensor:
        """Initialize class visual prototypes p_c as mean normalized image features (DDP-sharded)."""
        was_training = self.model.training
        self.model.eval()
        ds = task.train_dataset
        if self.hw.is_distributed:
            indices = list(range(self.hw.rank, len(ds), self.hw.world_size))
            ds = Subset(ds, indices)
        loader = DataLoader(
            ds,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.hw.device.startswith("cuda"),
        )
        num_classes = len(task.class_names)
        sums: Optional[torch.Tensor] = None
        counts = torch.zeros(num_classes, dtype=torch.float32, device=self.hw.torch_device)
        for images, labels in loader:
            images = images.to(self.hw.torch_device, non_blocking=True)
            labels = labels.to(self.hw.torch_device, non_blocking=True)
            with get_amp_context(self.hw):
                feats = self._encode_images(images)
            if sums is None:
                sums = torch.zeros((num_classes, feats.shape[-1]), dtype=torch.float32, device=self.hw.torch_device)
            sums.index_add_(0, labels, feats.float())
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
        assert sums is not None
        if self.hw.is_distributed:
            import torch.distributed as dist

            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        protos = sums / counts.clamp_min(1.0).unsqueeze(-1)
        protos = F.normalize(protos, dim=-1)
        if was_training:
            self.model.train()
        return protos

    def _build_frozen_text_tail_runner(
        self,
        text_backend: str,
        tokenized_sets: List[Any],
    ) -> Optional[Callable[[int], torch.Tensor]]:
        """
        Zero-approximation speedup for partial-depth Text Encoder adaptation (e.g., layers 6..11):
        Caches the exact hidden states & attention masks entering the first adapted text layer
        via a one-shot forward pre-hook, verifies < 1e-4 numerical equivalence against full
        `get_text_features()`, and runs ONLY the adapted deep layers during training.
        Falls back cleanly to full `get_text_features()` if all layers are adapted or on any mismatch.
        """
        if (not self.cache_frozen_text_layers) or text_backend != "hf":
            return None
        text_model = getattr(self.model, "text_model", None)
        encoder = getattr(text_model, "encoder", None) if text_model is not None else None
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        final_ln = getattr(text_model, "final_layer_norm", None) if text_model is not None else None
        text_proj = getattr(self.model, "text_projection", None)
        if layers is None or final_ln is None or text_proj is None:
            return None

        first_adapted_idx: Optional[int] = None
        for idx, blk in enumerate(layers):
            if any(p.requires_grad for p in blk.parameters()):
                first_adapted_idx = idx
                break
        if first_adapted_idx is None or first_adapted_idx <= 0:
            return None

        eos_token_id = getattr(text_model, "eos_token_id", None)
        if eos_token_id is None and hasattr(self.model, "config") and hasattr(self.model.config, "text_config"):
            eos_token_id = getattr(self.model.config.text_config, "eos_token_id", 2)

        def _detach_clone(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.detach().clone()
            if isinstance(obj, tuple):
                return tuple(_detach_clone(v) for v in obj)
            if isinstance(obj, list):
                return [_detach_clone(v) for v in obj]
            if isinstance(obj, dict):
                return {k: _detach_clone(v) for k, v in obj.items()}
            return obj

        def _run_tail_entry(entry: Dict[str, Any]) -> torch.Tensor:
            h = entry["hidden_states"]
            extra_args = entry["extra_args"]
            extra_kwargs = entry["extra_kwargs"]
            for blk in layers[first_adapted_idx:]:
                out = blk(h, *extra_args, **extra_kwargs)
                h = out[0] if isinstance(out, (tuple, list)) else out
            h = final_ln(h)
            pooled = h[torch.arange(h.shape[0], device=h.device), entry["eos_idx"]]
            feats = text_proj(pooled)
            return F.normalize(feats.float(), dim=-1)

        cached_entries: List[Dict[str, Any]] = []
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for tok in tokenized_sets:
                    captured: Dict[str, Any] = {}

                    def _pre_hook(_mod, args, kwargs):
                        if args:
                            captured["hidden_states"] = _detach_clone(args[0])
                            captured["extra_args"] = _detach_clone(args[1:])
                            captured["extra_kwargs"] = _detach_clone(kwargs)
                        elif "hidden_states" in kwargs:
                            kw = dict(kwargs)
                            captured["hidden_states"] = _detach_clone(kw.pop("hidden_states"))
                            captured["extra_args"] = ()
                            captured["extra_kwargs"] = _detach_clone(kw)

                    handle = layers[first_adapted_idx].register_forward_pre_hook(_pre_hook, with_kwargs=True)
                    try:
                        ref_out = _unwrap_feature_tensor(self.model.get_text_features(**tok))
                        ref_norm = F.normalize(ref_out.float(), dim=-1)
                    finally:
                        handle.remove()

                    if "hidden_states" not in captured:
                        return None

                    input_ids = tok["input_ids"]
                    if eos_token_id is None or int(eos_token_id) == 2:
                        eos_idx = input_ids.argmax(dim=-1)
                    else:
                        eos_idx = (input_ids.to(dtype=torch.int) == int(eos_token_id)).int().argmax(dim=-1)

                    entry = {
                        "hidden_states": captured["hidden_states"],
                        "extra_args": captured["extra_args"],
                        "extra_kwargs": captured["extra_kwargs"],
                        "eos_idx": eos_idx.detach().clone(),
                    }
                    # Strict self-verification: fall back if tail differs from full forward
                    tail_norm = _run_tail_entry(entry)
                    max_err = float((tail_norm - ref_norm).abs().max().item())
                    if (not math.isfinite(max_err)) or max_err >= 1e-4:
                        return None
                    cached_entries.append(entry)
        except Exception:
            return None
        finally:
            if was_training:
                self.model.train()

        self.logger.info(
            f"  [Perf] Cached frozen Text Encoder layers 0..{first_adapted_idx - 1} "
            f"({len(cached_entries)} templates, verified err < 1e-4)."
        )
        return lambda tpl_idx: _run_tail_entry(cached_entries[tpl_idx])

    def _dist_barrier(self) -> None:
        if self.hw.is_distributed:
            import torch.distributed as dist

            dist.barrier()

    def _sync_gradients_ddp(self, trainable_params: List[nn.Parameter]) -> None:
        """Coalesced FP32 gradient all-reduce across DDP ranks (<0.5ms for ~0.37M QuanTA params)."""
        if not self.hw.is_distributed:
            return
        import torch.distributed as dist

        grads = [p.grad for p in trainable_params if p.grad is not None]
        if not grads:
            return
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(self.hw.world_size))
        for g, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)

    @torch.no_grad()
    def _broadcast_adapter_params_from_rank0(self) -> None:
        """Guarantee bit-identical adapter init & merged weights across DDP ranks."""
        if not self.hw.is_distributed:
            return
        import torch.distributed as dist

        for layer in self.adapter_layers.values():
            dist.broadcast(layer.weight.data, src=0)
            if hasattr(layer, "quanta_weights"):
                for key in layer._gate_keys:
                    dist.broadcast(layer.quanta_weights[key].data, src=0)
                    dist.broadcast(getattr(layer, f"anchor_{key}"), src=0)
            elif hasattr(layer, "lora_A"):
                dist.broadcast(layer.lora_A.data, src=0)
                dist.broadcast(layer.lora_B.data, src=0)

    @torch.no_grad()
    def _broadcast_registry_c_cum_from_rank0(self) -> None:
        """Broadcast rank-0 updated C_cum matrices to all DDP ranks (keeps 1-GPU exact parity)."""
        if (not self.hw.is_distributed) or self.registry is None:
            return
        import torch.distributed as dist

        for group in self.registry.groups:
            c_gpu = self.registry._c_cum[group].to(device=self.hw.torch_device, dtype=torch.float32)
            dist.broadcast(c_gpu, src=0)
            if not self.hw.is_main_process:
                self.registry._c_cum[group].copy_(c_gpu.cpu())
        cnt = torch.tensor([self.registry.num_tasks_accumulated], dtype=torch.long, device=self.hw.torch_device)
        dist.broadcast(cnt, src=0)
        self.registry.num_tasks_accumulated = int(cnt.item())

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "get_image_features"):
            feats = _unwrap_feature_tensor(self.model.get_image_features(pixel_values=images))
        elif hasattr(self.model, "encode_image"):
            feats = _unwrap_feature_tensor(self.model.encode_image(images))
        else:
            feats = _unwrap_feature_tensor(self.model(images))
        return F.normalize(feats.float(), dim=-1)

    def _get_logit_scale(self) -> torch.Tensor:
        if hasattr(self.model, "logit_scale"):
            return self.model.logit_scale.exp().clamp(max=100.0).float()
        return torch.tensor(10.0, device=self.hw.torch_device, dtype=torch.float32)

    @torch.no_grad()
    def _get_text_features(self, task: MTILTaskData) -> torch.Tensor:
        if task.name in self._text_feature_cache:
            return self._text_feature_cache[task.name].to(self.hw.torch_device)

        if self._custom_text_encoder_fn is not None:
            feats = self._custom_text_encoder_fn(task, self.hw.torch_device)
        elif hasattr(self.model, "get_text_features") and self.processor is not None:
            prompt_sets = task.build_prompt_sets() if hasattr(task, "build_prompt_sets") else [task.build_prompts()]
            accum: Optional[torch.Tensor] = None
            for prompts in prompt_sets:
                inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(self.hw.torch_device) for k, v in inputs.items()}
                with get_amp_context(self.hw):
                    f_t = _unwrap_feature_tensor(self.model.get_text_features(**inputs))
                f_t = F.normalize(f_t.float(), dim=-1)
                accum = f_t if accum is None else (accum + f_t)
            assert accum is not None
            feats = accum / float(len(prompt_sets))
        elif hasattr(self.model, "encode_text") and self.processor is not None:
            prompt_sets = task.build_prompt_sets() if hasattr(task, "build_prompt_sets") else [task.build_prompts()]
            accum = None
            for prompts in prompt_sets:
                tokens = self.processor(prompts).to(self.hw.torch_device)
                with get_amp_context(self.hw):
                    f_t = _unwrap_feature_tensor(self.model.encode_text(tokens))
                f_t = F.normalize(f_t.float(), dim=-1)
                accum = f_t if accum is None else (accum + f_t)
            assert accum is not None
            feats = accum / float(len(prompt_sets))
        else:
            raise RuntimeError(
                "No text encoder available. Pass a HuggingFace CLIPProcessor or custom `text_encoder_fn`."
            )

        feats = F.normalize(feats.float(), dim=-1)
        self._text_feature_cache[task.name] = feats.cpu()
        return feats

    def _tokenize_train_prompt_sets(self, task: MTILTaskData) -> Tuple[str, List[Any]]:
        """Pre-tokenize all class prompt templates once per task so trainable Text Encoder aligns with multi-template eval."""
        prompt_sets = task.build_prompt_sets() if hasattr(task, "build_prompt_sets") else [task.build_prompts()]
        if hasattr(self.model, "get_text_features") and self.processor is not None:
            tokenized_sets = []
            for prompts in prompt_sets:
                inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
                tokenized_sets.append({k: v.to(self.hw.torch_device) for k, v in inputs.items()})
            return "hf", tokenized_sets
        if hasattr(self.model, "encode_text") and self.processor is not None:
            tokenized_sets = [self.processor(prompts).to(self.hw.torch_device) for prompts in prompt_sets]
            return "open_clip", tokenized_sets
        raise RuntimeError("Trainable text adapters require a CLIPProcessor / tokenizer.")

    def _tokenize_train_prompts(self, task: MTILTaskData) -> Tuple[str, Any]:
        """Backward-compatible helper returning the primary tokenized prompt set."""
        backend, sets = self._tokenize_train_prompt_sets(task)
        return backend, sets[0]

    def _encode_text_trainable(self, text_backend: str, tokenized: Any) -> torch.Tensor:
        """Compute normalized class text features WITH autograd enabled (for Dual-Encoder CL)."""
        if text_backend == "hf":
            feats = _unwrap_feature_tensor(self.model.get_text_features(**tokenized))
        else:
            feats = _unwrap_feature_tensor(self.model.encode_text(tokenized))
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def evaluate_task(self, task: MTILTaskData) -> float:
        """Evaluate zero-shot / continual top-1 classification accuracy (%) on a single task (DDP-sharded)."""
        self.model.eval()
        text_feats = self._get_text_features(task)
        proto_feats: Optional[torch.Tensor] = None
        if self.use_visual_prototypes and task.name in self._visual_prototypes:
            proto_feats = self._visual_prototypes[task.name].to(
                device=self.hw.torch_device, dtype=torch.float32
            )
        eval_ds = task.test_dataset
        if self.hw.is_distributed:
            indices = list(range(self.hw.rank, len(eval_ds), self.hw.world_size))
            eval_ds = Subset(eval_ds, indices)
        loader = DataLoader(
            eval_ds,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.hw.device.startswith("cuda"),
        )
        correct = 0
        total = 0
        for images, labels in loader:
            images = images.to(self.hw.torch_device, non_blocking=True)
            labels = labels.to(self.hw.torch_device, non_blocking=True)
            with get_amp_context(self.hw):
                img_feats = self._encode_images(images)
            logits = img_feats @ text_feats.T
            if proto_feats is not None:
                a = self.proto_eval_alpha
                logits = (1.0 - a) * logits + a * (img_feats @ proto_feats.T)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())
        if self.hw.is_distributed:
            import torch.distributed as dist

            stats = torch.tensor([correct, total], dtype=torch.long, device=self.hw.torch_device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            correct = int(stats[0].item())
            total = int(stats[1].item())
        return 100.0 * correct / max(total, 1)

    def _collect_task_covariance(self, task: MTILTaskData, task_idx: int) -> Dict[str, Any]:
        """Step D: Collect trace-normalized input or causal Fisher covariance C^(t) on D_tilde_t."""
        if self.registry is None or not self.cov_layers:
            return {}

        cov_stats: Dict[str, Any] = {}
        if self.hw.is_main_process:
            self.model.eval()
            subset = build_representative_subset(
                task.train_dataset,
                max_samples=self.cov_max_samples,
                seed=self.seed + task_idx,
            )
            if self.cov_mode in ("fisher", "causal_mask"):
                cov_stats = self._collect_fisher_covariance_main(
                    task, subset, binary_mask=(self.cov_mode == "causal_mask")
                )
            else:
                with torch.no_grad():
                    loader = DataLoader(
                        subset,
                        batch_size=self.eval_batch_size,
                        shuffle=False,
                        num_workers=self.num_workers,
                        pin_memory=self.hw.device.startswith("cuda"),
                    )
                    with CovarianceCollector(self.registry, self.cov_layers) as collector:
                        # Run covariance collection in FP32 (no FP16 autocast) to avoid activation overflow
                        # in deep CLIP ViT layers (layers 9-11) on T4/P100.
                        collector.set_current_mask(None)
                        for images, _ in loader:
                            images = images.to(self.hw.torch_device, non_blocking=True)
                            _ = self._encode_images(images)

                        # When Text Encoder adapters are active, collect PAD-free FP32 text covariance too
                        if self.has_text_adapters and self.processor is not None:
                            prompt_sets = task.build_prompt_sets() if hasattr(task, "build_prompt_sets") else [task.build_prompts()]
                            for prompts in prompt_sets:
                                if hasattr(self.model, "get_text_features"):
                                    inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
                                    inputs = {k: v.to(self.hw.torch_device) for k, v in inputs.items()}
                                    collector.set_current_mask(inputs.get("attention_mask"))
                                    _ = self.model.get_text_features(**inputs)
                                elif hasattr(self.model, "encode_text"):
                                    tokens = self.processor(prompts).to(self.hw.torch_device)
                                    collector.set_current_mask(tokens != 0)
                                    _ = self.model.encode_text(tokens)
                            collector.set_current_mask(None)

                        cov_stats = collector.finalize()

        self._broadcast_registry_c_cum_from_rank0()
        return cov_stats

    def _collect_fisher_covariance_main(
        self,
        task: MTILTaskData,
        subset: Any,
        binary_mask: bool = False,
    ) -> Dict[str, Any]:
        """
        Gradient-Sensitivity-Weighted (GSW / Fisher-Inspired) Covariance collection on Rank 0 in FP32:
        Computes per-token output sensitivity w_n = ||dL_gsw / dy_n||_2^2 (or binary causal mask
        w_n = 1[||dL / dy_n||_2^2 > 0] when `binary_mask=True`) via one backward pass per
        representative batch (zero parameter gradients allocated), strictly auto-zeroing discarded
        tokens (196/197 non-[CLS] patches in ViT Block 11 and non-[EOS] tokens in Text Block 11).
        """
        assert self.registry is not None
        cov_bs = min(max(1, self.batch_size), 64)
        loader = DataLoader(
            subset,
            batch_size=cov_bs,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.hw.device.startswith("cuda"),
        )
        collect_text_fisher = (
            self.has_text_adapters and self._custom_text_encoder_fn is None and self.processor is not None
        )
        text_backend = ""
        tokenized_sets: List[Any] = []
        cached_text_feats: Optional[torch.Tensor] = None
        emb_handle: Optional[torch.utils.hooks.RemovableHandle] = None

        if collect_text_fisher:
            text_backend, tokenized_sets = self._tokenize_train_prompt_sets(task)
            emb_mod = None
            text_model = getattr(self.model, "text_model", None)
            if text_model is not None and hasattr(text_model, "embeddings"):
                emb_mod = text_model.embeddings
            elif hasattr(self.model, "token_embedding"):
                emb_mod = self.model.token_embedding
            if emb_mod is not None:
                def _enable_emb_grad(_mod, _inp, out):
                    if isinstance(out, torch.Tensor):
                        return out.detach().requires_grad_(True)
                    if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                        return (out[0].detach().requires_grad_(True),) + out[1:]
                    return out

                emb_handle = emb_mod.register_forward_hook(_enable_emb_grad)
        else:
            with torch.no_grad():
                cached_text_feats = self._get_text_features(task).detach()

        amp_device = self.hw.torch_device.type if self.hw.torch_device.type in ("cuda", "cpu") else "cpu"
        try:
            with FisherCovarianceCollector(
                self.registry, self.cov_layers, binary_mask=binary_mask
            ) as collector:
                with torch.enable_grad(), torch.amp.autocast(device_type=amp_device, enabled=False):
                    for batch_idx, (images, labels) in enumerate(loader):
                        images = images.to(self.hw.torch_device, dtype=torch.float32, non_blocking=True)
                        images = images.detach().requires_grad_(True)
                        labels = labels.to(self.hw.torch_device, non_blocking=True)

                        collector.set_current_mask(None)
                        img_feats = self._encode_images(images)

                        if collect_text_fisher:
                            tok = tokenized_sets[batch_idx % len(tokenized_sets)]
                            if text_backend == "hf":
                                collector.set_current_mask(tok.get("attention_mask"))
                            else:
                                collector.set_current_mask(tok != 0)
                            text_feats = self._encode_text_trainable(text_backend, tok)
                            collector.set_current_mask(None)
                        else:
                            assert cached_text_feats is not None
                            text_feats = cached_text_feats

                        logits = self.fisher_temperature * (img_feats @ text_feats.T)
                        fisher_loss = F.cross_entropy(logits, labels)
                        if torch.isfinite(fisher_loss):
                            fisher_loss.backward()

                cov_stats = collector.finalize()
        finally:
            if emb_handle is not None:
                emb_handle.remove()
            self.model.zero_grad(set_to_none=True)
        return cov_stats

    def _prepare_all_layers(self, task_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Step A: Compute per-layer Dual-Subspace spectral projectors and prepare adapter layers."""
        projectors_by_layer: Dict[str, Any] = {}
        spectrum_diag: Dict[str, Any] = {}

        if self.registry is not None and self.cov_layers:
            projectors_by_layer, spectrum_diag = self.registry.compute_all_layer_projectors(
                self.cov_layers,
                task_idx=task_idx + 1,  # 1-indexed
                eigh_device=self.eigh_device,
            )

        # Ensure deterministic identical gate initialization across DDP ranks
        if self.hw.is_distributed:
            torch.manual_seed(self.seed + task_idx * 1009)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.seed + task_idx * 1009)

        for name, layer in self.adapter_layers.items():
            if self.registry is not None and name in self.cov_layers:
                U_r, d_r, d_tail = projectors_by_layer.get(name, (None, None, 0.0))
                layer.prepare_for_task(U_r_cpu=U_r, d_r_cpu=d_r, d_tail=d_tail)
            else:
                layer.prepare_for_task(None, None)

        self._broadcast_adapter_params_from_rank0()
        return projectors_by_layer, spectrum_diag

    def _merge_all_layers(self, projectors_by_layer: Dict[str, Any]) -> float:
        """Step C: Merge all layers into FP32 CPU master & compute mean Effective Rank."""
        eranks: List[float] = []
        for name, layer in self.adapter_layers.items():
            if self.registry is not None and name in self.cov_layers:
                U_r, d_r, d_tail = projectors_by_layer.get(name, (None, None, 0.0))
                delta_w = layer.merge_after_task(U_r_cpu=U_r, d_r_cpu=d_r, d_tail=d_tail)
            else:
                delta_w = layer.merge_after_task(None, None)
            eranks.append(compute_effective_rank(delta_w))
        if self.has_text_adapters:
            self._text_feature_cache.clear()
        return float(np.mean(eranks)) if eranks else 0.0

    def _train_single_task(self, task: MTILTaskData, task_idx: int = 0) -> Dict[str, float]:
        """Step B: Train adapter parameters with AMP + Tensor-Anchor + Text-Anchor + Dual Orthogonal KD + Gate EMA."""
        self.model.train()
        train_text_live = self.has_text_adapters and self._custom_text_encoder_fn is None and self.processor is not None
        text_tail_runner: Optional[Callable[[int], torch.Tensor]] = None
        task_text_anchors: Optional[torch.Tensor] = None
        hist_text_pool: List[Tuple[str, List[Any], torch.Tensor]] = []
        if train_text_live:
            text_backend, tokenized_train_sets = self._tokenize_train_prompt_sets(task)
            cached_text_feats: Optional[torch.Tensor] = None
            prompt_rng = np.random.default_rng(self.seed + task_idx * 9973)
            text_tail_runner = self._build_frozen_text_tail_runner(text_backend, tokenized_train_sets)
            if self.text_anchor_gamma > 0.0:
                t0_anchors = self._get_pretrained_text_anchors_for_task(task)
                if t0_anchors is not None:
                    task_text_anchors = t0_anchors.to(device=self.hw.torch_device, dtype=torch.float32)
            # Historical seen-class text prototype anchoring (past tasks k < t only; 0 images stored)
            if self.historical_text_anchor_gamma > 0.0 and task_idx > 0 and self._seen_text_anchors:
                for prev_task in self.tasks[:task_idx]:
                    if prev_task.name in self._seen_text_anchors:
                        prev_backend, prev_tok_sets = self._tokenize_train_prompt_sets(prev_task)
                        prev_anchors = self._seen_text_anchors[prev_task.name].to(
                            device=self.hw.torch_device, dtype=torch.float32
                        )
                        hist_text_pool.append((prev_backend, prev_tok_sets, prev_anchors))
        else:
            text_backend, tokenized_train_sets = "", []
            cached_text_feats = self._get_text_features(task)
            prompt_rng = None

        # Dual Orthogonal Semantic Distillation cone Q_t (zero penalty inside Task t's text cone)
        use_v0_orth = (self._teacher_v0 is not None) and (self.vision_orth_gamma > 0.0)
        use_prev_orth = (self._teacher_prev is not None) and (self.vision_orth_prev_gamma > 0.0) and (task_idx > 0)
        task_cone_q: Optional[torch.Tensor] = None
        if use_v0_orth or use_prev_orth:
            task_cone_q = self._build_task_semantic_cone(task)

        # Optional Track-2 learnable visual class prototypes (SNS-QuanTA++_cls)
        proto_param: Optional[nn.Parameter] = None
        if self.use_visual_prototypes:
            p_init = self._init_visual_prototypes(task)
            proto_param = nn.Parameter(p_init.to(device=self.hw.torch_device, dtype=torch.float32))

        logit_scale = self._get_logit_scale()

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if proto_param is not None:
            trainable_params.append(proto_param)
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            betas=(0.9, 0.999),
            weight_decay=self.weight_decay,
        )

        per_gpu_bs = max(1, self.batch_size // max(1, self.hw.world_size)) if self.hw.is_distributed else self.batch_size
        train_sampler: Optional[DistributedSampler] = (
            DistributedSampler(
                task.train_dataset,
                num_replicas=self.hw.world_size,
                rank=self.hw.rank,
                shuffle=True,
                seed=self.seed + task_idx,
                drop_last=False,
            )
            if self.hw.is_distributed
            else None
        )
        loader_kwargs: Dict[str, Any] = {
            "batch_size": per_gpu_bs,
            "shuffle": (train_sampler is None),
            "sampler": train_sampler,
            "num_workers": self.num_workers,
            "pin_memory": self.hw.device.startswith("cuda"),
            "drop_last": False,
        }
        if self.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(task.train_dataset, **loader_kwargs)

        steps_per_epoch = max(1, len(loader))
        total_steps = steps_per_epoch * self.epochs_per_task
        if self.min_steps_per_task is not None:
            total_steps = max(total_steps, int(self.min_steps_per_task))
        if self.max_steps_per_task is not None:
            total_steps = min(total_steps, int(self.max_steps_per_task))
        num_epochs_needed = max(1, math.ceil(total_steps / float(steps_per_epoch)))
        warmup_steps = max(1, int(total_steps * self.warmup_ratio)) if total_steps > 1 else 0

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = build_grad_scaler(self.hw)
        # Non-blocking step timer (matches trainer_llava): sync once before/after loop instead of
        # 2x cuda.synchronize() stalls on every single step.
        speed = StepSpeedTracker(sync_cuda=False)
        reset_peak_vram()

        running_loss = 0.0
        running_anchor = 0.0
        running_text_anchor = 0.0
        running_hist_text_anchor = 0.0
        running_vision_orth = 0.0
        steps_done = 0

        # Step-adaptive Intra-task Gate EMA (activates over final steps -> flatter minima, <2.5MB VRAM, no short-task lag)
        ema_enabled = (self.ema_decay > 0.0) and (total_steps >= 4)
        ema_start_step = max(1, int(total_steps * self.ema_start_ratio)) if ema_enabled else total_steps + 1
        ema_steps_planned = max(1, total_steps - ema_start_step + 1)
        eff_ema_decay = self._compute_adaptive_ema_decay(self.ema_decay, ema_steps_planned) if ema_enabled else 0.0
        ema_shadow: Optional[List[torch.Tensor]] = None

        if torch.cuda.is_available() and self.hw.device.startswith("cuda"):
            torch.cuda.synchronize(self.hw.torch_device)
        t_loop_start = time.perf_counter()

        for _epoch in range(num_epochs_needed):
            if train_sampler is not None:
                train_sampler.set_epoch(_epoch)
            epoch_loss = 0.0
            epoch_steps = 0
            for images, labels in loader:
                if steps_done >= total_steps:
                    break
                images = images.to(self.hw.torch_device, non_blocking=True)
                labels = labels.to(self.hw.torch_device, non_blocking=True)

                speed.start_step()
                optimizer.zero_grad(set_to_none=True)

                with get_amp_context(self.hw):
                    img_feats = self._encode_images(images)
                    tpl_idx = 0
                    if train_text_live:
                        tpl_idx = (
                            0
                            if len(tokenized_train_sets) == 1
                            else int(prompt_rng.integers(0, len(tokenized_train_sets)))
                        )
                        if text_tail_runner is not None:
                            text_feats = text_tail_runner(tpl_idx)
                        else:
                            text_feats = self._encode_text_trainable(text_backend, tokenized_train_sets[tpl_idx])
                    else:
                        text_feats = cached_text_feats
                    assert text_feats is not None
                    sim_text = img_feats @ text_feats.T
                    if proto_param is not None:
                        proto_norm = F.normalize(proto_param.float(), dim=-1)
                        a = self.proto_eval_alpha
                        logits = logit_scale * ((1.0 - a) * sim_text + a * (img_feats @ proto_norm.T))
                    else:
                        logits = logit_scale * sim_text
                    task_loss = F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
                    anchor_loss = compute_total_tensor_anchor_loss(
                        self.model, self.mu, layers=self._sns_layer_list
                    )
                    if task_text_anchors is not None:
                        ref_feats = task_text_anchors[tpl_idx]
                        text_anchor_loss = self.text_anchor_gamma * torch.sum(
                            (text_feats - ref_feats).pow(2), dim=-1
                        ).mean()
                    else:
                        text_anchor_loss = task_loss.new_zeros((), dtype=torch.float32)

                    if hist_text_pool and prompt_rng is not None:
                        h_task_idx = int(prompt_rng.integers(0, len(hist_text_pool)))
                        h_backend, h_tok_sets, h_anchors = hist_text_pool[h_task_idx]
                        h_tpl_idx = (
                            0 if len(h_tok_sets) == 1 else int(prompt_rng.integers(0, len(h_tok_sets)))
                        )
                        h_ref_full = h_anchors[h_tpl_idx]
                        num_h_cls = int(h_ref_full.shape[0])
                        if num_h_cls > self.historical_text_max_classes:
                            cls_np = prompt_rng.choice(
                                num_h_cls, size=self.historical_text_max_classes, replace=False
                            )
                            cls_idx = torch.as_tensor(cls_np, dtype=torch.long, device=self.hw.torch_device)
                            h_tok = self._slice_tokenized_prompts(h_backend, h_tok_sets[h_tpl_idx], cls_idx)
                            h_ref = h_ref_full.index_select(0, cls_idx)
                        else:
                            h_tok = h_tok_sets[h_tpl_idx]
                            h_ref = h_ref_full
                        h_feats = self._encode_text_trainable(h_backend, h_tok)
                        hist_text_anchor_loss = self.historical_text_anchor_gamma * torch.sum(
                            (h_feats - h_ref).pow(2), dim=-1
                        ).mean()
                    else:
                        hist_text_anchor_loss = task_loss.new_zeros((), dtype=torch.float32)

                    vision_orth_loss = task_loss.new_zeros((), dtype=torch.float32)
                    if use_v0_orth and self._teacher_v0 is not None:
                        with torch.no_grad():
                            v0_feats = self._teacher_v0.encode_images(images)
                        diff0 = img_feats - v0_feats
                        if task_cone_q is not None:
                            diff0 = diff0 - (diff0 @ task_cone_q) @ task_cone_q.T
                        vision_orth_loss = vision_orth_loss + self.vision_orth_gamma * torch.sum(
                            diff0 * diff0, dim=-1
                        ).mean()
                    if use_prev_orth and self._teacher_prev is not None:
                        with torch.no_grad():
                            vp_feats = self._teacher_prev.encode_images(images)
                        diffp = img_feats - vp_feats
                        if task_cone_q is not None:
                            diffp = diffp - (diffp @ task_cone_q) @ task_cone_q.T
                        vision_orth_loss = vision_orth_loss + self.vision_orth_prev_gamma * torch.sum(
                            diffp * diffp, dim=-1
                        ).mean()

                    total_loss = (
                        task_loss
                        + anchor_loss
                        + text_anchor_loss
                        + hist_text_anchor_loss
                        + vision_orth_loss
                    )

                is_finite = bool(torch.isfinite(total_loss).item())
                if self.hw.is_distributed:
                    import torch.distributed as dist

                    f_flag = torch.tensor([1 if is_finite else 0], dtype=torch.int32, device=self.hw.torch_device)
                    dist.all_reduce(f_flag, op=dist.ReduceOp.MIN)
                    is_finite = bool(f_flag.item() == 1)

                if not is_finite:
                    optimizer.zero_grad(set_to_none=True)
                    speed.end_step(batch_size=images.shape[0] * self.hw.world_size)
                    continue

                step_taken = True
                if scaler is not None:
                    scaler.scale(total_loss).backward()
                    self._sync_gradients_ddp(trainable_params)
                    if self.max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    step_taken = scaler.get_scale() >= scale_before
                else:
                    total_loss.backward()
                    self._sync_gradients_ddp(trainable_params)
                    if self.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                    optimizer.step()

                if step_taken:
                    scheduler.step()
                    if ema_enabled:
                        next_step = steps_done + 1
                        if ema_shadow is None and next_step >= ema_start_step:
                            ema_shadow = [p.detach().clone() for p in trainable_params]
                        elif ema_shadow is not None:
                            with torch.no_grad():
                                torch._foreach_mul_(ema_shadow, eff_ema_decay)
                                torch._foreach_add_(ema_shadow, trainable_params, alpha=1.0 - eff_ema_decay)
                speed.end_step(batch_size=images.shape[0] * self.hw.world_size)

                loss_val = float(task_loss.item())
                running_loss += loss_val
                running_anchor += float(anchor_loss.item())
                running_text_anchor += float(text_anchor_loss.item())
                running_hist_text_anchor += float(hist_text_anchor_loss.item())
                running_vision_orth += float(vision_orth_loss.item())
                epoch_loss += loss_val
                epoch_steps += 1
                steps_done += 1

            if steps_done >= total_steps:
                break
            if (
                self.early_stop_loss is not None
                and steps_done >= self.early_stop_min_steps
                and epoch_steps > 0
                and (epoch_loss / epoch_steps) <= float(self.early_stop_loss)
            ):
                break

        # Apply EMA smoothed gates (and prototypes if enabled) right before post-task merge
        if ema_shadow is not None:
            with torch.no_grad():
                for p, s in zip(trainable_params, ema_shadow):
                    p.copy_(s)
            self._broadcast_adapter_params_from_rank0()

        if proto_param is not None:
            if self.hw.is_distributed:
                import torch.distributed as dist

                dist.broadcast(proto_param.data, src=0)
            self._visual_prototypes[task.name] = F.normalize(proto_param.detach().float(), dim=-1).cpu()

        if torch.cuda.is_available() and self.hw.device.startswith("cuda"):
            torch.cuda.synchronize(self.hw.torch_device)
        wall_ms_per_step = 1000.0 * (time.perf_counter() - t_loop_start) / max(steps_done, 1)

        return {
            "train_loss": running_loss / max(steps_done, 1),
            "anchor_loss": running_anchor / max(steps_done, 1),
            "text_anchor_loss": running_text_anchor / max(steps_done, 1),
            "hist_text_anchor_loss": running_hist_text_anchor / max(steps_done, 1),
            "vision_orth_loss": running_vision_orth / max(steps_done, 1),
            "cone_k": int(task_cone_q.shape[1]) if task_cone_q is not None else 0,
            "steps": steps_done,
            "step_ms": wall_ms_per_step if steps_done > 0 else speed.ms_per_step,
            "samples_per_sec": speed.samples_per_sec,
            "peak_vram_mb": get_peak_vram_mb(),
        }

    def run(self, auto_resume: bool = True) -> Dict[str, Any]:
        """Execute full sequential Continual Learning loop across all MTIL tasks."""
        task_names = [t.name for t in self.tasks]
        T = len(self.tasks)
        acc_matrix: List[List[float]] = [[0.0] * T for _ in range(T)]
        task_logs: List[Dict[str, Any]] = []
        zero_shot_scores: Optional[List[float]] = None
        start_task_idx = 0

        self._dist_barrier()
        if auto_resume:
            resumed = self.ckpt_manager.load_if_exists(self.model, self.registry)
            if resumed is not None:
                start_task_idx = resumed["last_completed_task_idx"] + 1
                acc_matrix = resumed["acc_matrix"]
                task_logs = resumed["task_logs"]
                extra_state = resumed.get("extra_state") or {}
                if extra_state.get("zero_shot_scores") is not None:
                    zero_shot_scores = list(extra_state["zero_shot_scores"])
                if extra_state.get("visual_prototypes") is not None:
                    self._visual_prototypes = {
                        k: v.to(device="cpu", dtype=torch.float32).clone()
                        for k, v in extra_state["visual_prototypes"].items()
                    }
                if extra_state.get("seen_text_anchors") is not None:
                    self._seen_text_anchors = {
                        k: v.to(device="cpu", dtype=torch.float32).clone()
                        for k, v in extra_state["seen_text_anchors"].items()
                    }
                self._text_feature_cache.clear()
                self.logger.info(
                    f"[Auto-Resume] Restored checkpoint after Task {start_task_idx}/{T} "
                    f"({task_names[start_task_idx - 1]}). Resuming from Task {start_task_idx + 1}."
                )

        param_stats = count_parameters(self.model)
        self.logger.info(
            f"Starting CLIP CL ({self.method}) on {T} tasks | "
            f"Device={self.hw.device} ({self.hw.amp_dtype_name}, world_size={self.hw.world_size}) | "
            f"Adapter layers={len(self.adapter_layers)} | Total params={param_stats['total_params']:,}"
        )

        # Step 0: Measure untouched Zero-Shot CLIP baseline before Task 1 (separates split diffs from drift)
        if start_task_idx == 0 and self.eval_zero_shot:
            t_zs = time.perf_counter()
            zero_shot_scores = [self.evaluate_task(eval_task) for eval_task in self.tasks]
            zs_avg = float(np.mean(zero_shot_scores))
            zs_detail = " | ".join(f"{n}={s:.1f}" for n, s in zip(task_names, zero_shot_scores))
            self.logger.info(
                f"Zero-Shot Baseline (Task 0) in {time.perf_counter() - t_zs:.1f}s | "
                f"Avg={zs_avg:.2f}% | {zs_detail}"
            )

        for task_idx in range(start_task_idx, T):
            task = self.tasks[task_idx]
            t0 = time.perf_counter()
            self.logger.info(f"=== Task {task_idx + 1}/{T}: {task.name} ===")

            # Refresh frozen Task-(t-1) Vision Teacher from current merged weights (before prepare_for_task)
            if self._teacher_prev is not None and task_idx > 0:
                self._teacher_prev.sync_from(self.model)

            # Step A: Prepare layers with spectral soft projector
            projectors, spec_diag = self._prepare_all_layers(task_idx)

            # Step B: Train on Task t
            train_stats = self._train_single_task(task, task_idx=task_idx)

            # Step C: Lossless merge into FP32 master weight & compute Effective Rank
            mean_erank = self._merge_all_layers(projectors)
            self._record_seen_text_anchors(task)

            # Step D: Collect trace-normalized input covariance on representative subset
            self._collect_task_covariance(task, task_idx)

            # Step E: Evaluate across all T tasks (seen & unseen -> full row of TxT matrix)
            row_scores: List[float] = []
            for eval_idx, eval_task in enumerate(self.tasks):
                score = self.evaluate_task(eval_task)
                acc_matrix[task_idx][eval_idx] = score
                row_scores.append(score)

            duration_sec = time.perf_counter() - t0
            active_diags = [d for d in spec_diag.values() if d.get("active")]
            mean_energy = (
                float(np.mean([d["top_energy_ratio"] for d in active_diags]))
                if active_diags
                else 0.0
            )
            leak_vals = [d["energy_leakage_ratio"] for d in active_diags if "energy_leakage_ratio" in d]
            mean_leakage = float(np.mean(leak_vals)) if leak_vals else 0.0
            core_vals = [d["m_hard_core"] for d in active_diags if "m_hard_core" in d]
            mean_hard_core = float(np.mean(core_vals)) if core_vals else 0.0
            open_vals = [d["open_fraction"] for d in active_diags if "open_fraction" in d]
            mean_open_frac = float(np.mean(open_vals)) if open_vals else 1.0

            log_entry = {
                "task_idx": task_idx,
                "task_name": task.name,
                "steps": train_stats["steps"],
                "train_loss": train_stats["train_loss"],
                "anchor_loss": train_stats["anchor_loss"],
                "text_anchor_loss": train_stats["text_anchor_loss"],
                "hist_text_anchor_loss": train_stats["hist_text_anchor_loss"],
                "vision_orth_loss": train_stats["vision_orth_loss"],
                "cone_k": train_stats["cone_k"],
                "eval_self": row_scores[task_idx],
                "eval_mean_so_far": float(np.mean(row_scores[: task_idx + 1])),
                "effective_rank": mean_erank,
                "top_energy_ratio": mean_energy,
                "energy_leakage": mean_leakage,
                "mean_hard_core": mean_hard_core,
                "mean_open_fraction": mean_open_frac,
                "step_ms": train_stats["step_ms"],
                "peak_vram_mb": train_stats["peak_vram_mb"],
                "duration_sec": round(duration_sec, 2),
            }
            task_logs.append(log_entry)
            self.logger.info(
                f"Task {task_idx + 1}/{T} ({task.name}) done in {duration_sec:.1f}s | "
                f"Self Acc={row_scores[task_idx]:.2f}% | steps={train_stats['steps']} | "
                f"loss={train_stats['train_loss']:.3f} | vis_orth={train_stats['vision_orth_loss']:.3f} "
                f"(cone={train_stats['cone_k']}) | "
                f"txt_anch={train_stats['text_anchor_loss']:.3f} | "
                f"hist_txt={train_stats['hist_text_anchor_loss']:.3f} | "
                f"erank={mean_erank:.1f} | core={mean_hard_core:.0f} | open={100.0 * mean_open_frac:.1f}% | "
                f"leak={100.0 * mean_leakage:.1f}% | "
                f"step={train_stats['step_ms']:.1f}ms | Peak VRAM={train_stats['peak_vram_mb']:.0f}MB"
            )

            # Step F: Atomic inter-task checkpoint (rank 0 only under DDP)
            if self.hw.is_main_process:
                extra_ckpt: Dict[str, Any] = {}
                if zero_shot_scores is not None:
                    extra_ckpt["zero_shot_scores"] = zero_shot_scores
                if self._visual_prototypes:
                    extra_ckpt["visual_prototypes"] = {
                        k: v.clone() for k, v in self._visual_prototypes.items()
                    }
                if self._seen_text_anchors:
                    extra_ckpt["seen_text_anchors"] = {
                        k: v.clone() for k, v in self._seen_text_anchors.items()
                    }
                self.ckpt_manager.save(
                    model=self.model,
                    registry=self.registry,
                    last_completed_task_idx=task_idx,
                    task_names=task_names,
                    acc_matrix=acc_matrix,
                    task_logs=task_logs,
                    extra_state=extra_ckpt or None,
                )
            self._dist_barrier()
            cleanup_cuda()

        cl_metrics = compute_cl_metrics(acc_matrix)
        if zero_shot_scores is not None:
            cl_metrics["ZeroShot_Avg"] = float(np.mean(zero_shot_scores))
        cl_metrics["Mean_Effective_Rank"] = (
            float(np.mean([d["effective_rank"] for d in task_logs])) if task_logs else 0.0
        )
        leak_logged = [d["energy_leakage"] for d in task_logs if d.get("energy_leakage", 0.0) > 0.0]
        if leak_logged:
            cl_metrics["Mean_Energy_Leakage"] = float(np.mean(leak_logged))
        cl_metrics["Peak_VRAM_MB"] = (
            float(max([d["peak_vram_mb"] for d in task_logs])) if task_logs else 0.0
        )
        cl_metrics["Mean_Step_Ms"] = (
            float(np.mean([d["step_ms"] for d in task_logs])) if task_logs else 0.0
        )

        exported_files: Dict[str, str] = {}
        if self.hw.is_main_process:
            exported_files = self.logger.export_cl_report(
                task_names=task_names,
                acc_matrix=acc_matrix,
                cl_metrics=cl_metrics,
                task_logs=task_logs,
                metadata={
                    "method": self.method,
                    "device": self.hw.device,
                    "world_size": self.hw.world_size,
                    "precision": self.hw.amp_dtype_name,
                    "epochs_per_task": self.epochs_per_task,
                    "lr": self.lr,
                    "anchor_mu": self.mu,
                    "text_anchor_gamma": self.text_anchor_gamma,
                    "historical_text_anchor_gamma": self.historical_text_anchor_gamma,
                    "vision_orth_gamma": self.vision_orth_gamma,
                    "vision_orth_prev_gamma": self.vision_orth_prev_gamma,
                    "cov_mode": self.cov_mode,
                    "adaptive_damping": bool(self.registry.adaptive_damping) if self.registry is not None else False,
                    "label_smoothing": self.label_smoothing,
                    "ema_decay": self.ema_decay,
                    "use_visual_prototypes": self.use_visual_prototypes,
                },
                prefix=f"clip_mtil_{self.method}",
                zero_shot_scores=zero_shot_scores,
            )
            self.logger.info(
                f"CLIP MTIL Finished | Transfer={cl_metrics['Transfer']:.2f} | "
                f"Avg={cl_metrics['Average']:.2f} | Last={cl_metrics['Last']:.2f} | "
                f"BWT={cl_metrics['BWT']:.2f} | Report: {exported_files['markdown']}"
            )
        self._dist_barrier()
        return {
            "task_names": task_names,
            "zero_shot_scores": zero_shot_scores,
            "acc_matrix": acc_matrix,
            "cl_metrics": cl_metrics,
            "task_logs": task_logs,
            "exported_files": exported_files,
        }
