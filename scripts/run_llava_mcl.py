#!/usr/bin/env python3
"""
Full Continual Learning Runner for LLaVA-1.5-7B on MLLM-DCL (5 Domains) & UCIT (6 Tasks).

Engineered for Kaggle T4x2 (2x16GB FP16 + GradScaler) and A100/L4 (BF16):
- Shards LLaVA-1.5-7B across T4x2 with `device_map="auto"` and reserved activation headroom
- Enables gradient checkpointing + input-require-grads to prevent OOM
- Injects SNS-QuanTA (`16-8-8-4`, 2.75M params) into LLM `q_proj, v_proj` while freezing
  Vision Tower (CLIP ViT-L/14) & Multimodal Projector
- Collects valid visual+text token covariance (strictly excluding padding tokens) in CPU FP32
- Atomic inter-task Checkpoint & Auto-Resume + CSV/JSON/Markdown reporting
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.injector import inject_adapters
from src.data.mllm_datasets import (
    LLaVACollator,
    MLLMTaskSpec,
    SyntheticMLLMDataset,
    load_mllm_benchmark,
    validate_mllm_tasks,
)
from src.engine.trainer_llava import LLaVAContinualTrainer
from src.utils.hardware import build_llava_max_memory, detect_hardware, seed_everything
from src.utils.logging_utils import ExperimentLogger


class SyntheticLLaVAModel(nn.Module):
    """
    Lightweight multimodal CausalLM mimicking LLaVA's exact module structure:
    - frozen `vision_tower` + `multi_modal_projector` producing `visual_tokens` embeddings
    - `language_model` with `q_proj`, `k_proj`, `v_proj`, `o_proj` adapted by SNS-QuanTA
    - exact sequence length expansion `(L_vis + L_text)` to verify `expanded_attention_mask`
    """

    def __init__(self, vocab_size: int = 128, hidden_dim: int = 64, visual_tokens: int = 4, num_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.visual_tokens = visual_tokens

        self.vision_tower = nn.Conv2d(3, hidden_dim, kernel_size=8, stride=8)  # 16x16 -> 2x2 = 4 visual tokens
        self.multi_modal_projector = nn.Linear(hidden_dim, hidden_dim)

        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.Module()
            layer.norm = nn.LayerNorm(hidden_dim)
            attn = nn.Module()
            attn.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            attn.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            attn.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            attn.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            layer.self_attn = attn
            layers.append(layer)
        self.language_model.layers = layers
        self.language_model.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        pixel_values: torch.Tensor = None,
        labels: torch.Tensor = None,
    ):
        txt_emb = self.language_model.embed_tokens(input_ids)  # (B, L_txt, D)
        if pixel_values is not None:
            vis = self.vision_tower(pixel_values).flatten(2).transpose(1, 2)  # (B, L_vis, D)
            vis = self.multi_modal_projector(vis)
            x = torch.cat([vis, txt_emb], dim=1)  # (B, L_vis + L_txt, D)
            n_vis = vis.shape[1]
        else:
            x = txt_emb
            n_vis = 0

        for layer in self.language_model.layers:
            h = layer.norm(x)
            q = layer.self_attn.q_proj(h)
            k = layer.self_attn.k_proj(h)
            v = layer.self_attn.v_proj(h)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            x = x + layer.self_attn.o_proj(out)

        text_hidden = x[:, n_vis:, :]
        logits = self.language_model.lm_head(text_hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)


def _synthetic_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "expanded_attention_mask": torch.stack([b["expanded_attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "references": [b["reference"] for b in batch],
    }


def load_llava_model_and_processor(cfg: Dict[str, Any], hw):
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    model_name = cfg["model"]["model_name"]
    local_only = bool(
        cfg["model"].get("local_files_only", False)
        or os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        or Path(model_name).is_dir()
    )
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if hw.compute_capability is not None and hw.compute_capability[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(model_name, local_files_only=local_only)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    raw_device_map = cfg["model"].get("device_map", "auto")
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": hw.amp_dtype if hw.device.startswith("cuda") else torch.float32,
        "low_cpu_mem_usage": True,
        "local_files_only": local_only,
    }
    if hw.num_gpus == 1 and (
        raw_device_map in ("cuda:0", "cuda")
        or (hw.vram_gb_per_gpu and hw.vram_gb_per_gpu[0] >= 40.0)
    ):
        # Single high-VRAM GPU (e.g. RTX PRO 6000 96GB / A100-80G / H100): keep entire 7B model on cuda:0
        load_kwargs["device_map"] = {"": 0}
    elif hw.num_gpus > 0:
        reserve_gb = float(cfg["model"].get("reserve_vram_gb_per_gpu", 2.0))
        load_kwargs["device_map"] = raw_device_map
        load_kwargs["max_memory"] = build_llava_max_memory(hw, reserve_gb=reserve_gb)

    model = LlavaForConditionalGeneration.from_pretrained(model_name, **load_kwargs)

    if cfg["model"].get("gradient_checkpointing", True):
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    return model, processor


def _strip_kaggle_prefix(path_str: str) -> Optional[str]:
    """Strip `/kaggle/input/<slug>/` or `/kaggle/input/datasets/<user>/<slug>/` prefix."""
    p = path_str.replace("\\", "/")
    if p.startswith("/kaggle/input/datasets/"):
        parts = p.split("/")
        # ['', 'kaggle', 'input', 'datasets', '<user>', '<slug>', ...]
        if len(parts) >= 6:
            return "/".join(parts[6:])
    elif p.startswith("/kaggle/input/"):
        parts = p.split("/")
        # ['', 'kaggle', 'input', '<slug>', ...]
        if len(parts) >= 4:
            return "/".join(parts[4:])
    return None


def _maybe_unpack_kaggle_archives(config_dir: Path, logger: ExperimentLogger) -> Optional[Path]:
    """If Kaggle dataset uploaded with `-r tar` left .tar/.zip files unextracted, unpack them into /tmp once."""
    archives = [
        p for p in sorted(config_dir.iterdir())
        if p.is_file() and p.name.lower().endswith((".tar", ".tar.gz", ".tgz", ".zip"))
    ]
    if not archives:
        return None
    tmp_base = Path("/tmp") if Path("/tmp").exists() else Path("./_tmp_unpacked")
    unpack_dir = tmp_base / f"sns_quanta_unpacked_{config_dir.name}"
    marker = unpack_dir / ".extracted_ok"
    if marker.is_file():
        logger.info(f"Using already-unpacked Kaggle archives at {unpack_dir}")
        return unpack_dir

    unpack_dir.mkdir(parents=True, exist_ok=True)
    for arc in archives:
        low = arc.name.lower()
        stem = arc.name[:-7] if low.endswith(".tar.gz") else arc.stem
        logger.info(f"Unpacking Kaggle archive {arc} -> {unpack_dir} ...")
        if low.endswith(".zip"):
            with zipfile.ZipFile(arc, "r") as zf:
                names = [n for n in zf.namelist() if n and not n.startswith("__MACOSX/")]
                top_dirs = {n.split("/")[0] for n in names if "/" in n}
                target = unpack_dir if (len(top_dirs) == 1 and stem in top_dirs) else (unpack_dir / stem)
                target.mkdir(parents=True, exist_ok=True)
                zf.extractall(target, members=names)
        else:
            with tarfile.open(arc, "r:*") as tf:
                names = [m.name.lstrip("./") for m in tf.getmembers() if m.name]
                top_dirs = {n.split("/")[0] for n in names if "/" in n}
                target = unpack_dir if (len(top_dirs) == 1 and stem in top_dirs) else (unpack_dir / stem)
                target.mkdir(parents=True, exist_ok=True)
                tf.extractall(target)
    marker.write_text("ok", encoding="utf-8")
    return unpack_dir


def _resolve_kaggle_data_paths(
    cfg: Dict[str, Any],
    config_path: str,
    task_map_key: str,
    logger: ExperimentLogger,
) -> None:
    """
    Rebase YAML paths onto the actual Kaggle dataset mount directory (e.g.
    `/kaggle/input/datasets/<user>/<slug>` vs `/kaggle/input/<slug>`) and
    transparently unpack `-r tar` archives into `/tmp` if Kaggle did not auto-extract them.
    """
    task_cfgs = cfg["data"].get(task_map_key, {})
    if not task_cfgs:
        return

    # Quick check: if every configured train_file already exists on disk, nothing to rebase
    all_exist = all(
        (not tcfg.get("train_file")) or Path(tcfg["train_file"]).is_file()
        for tcfg in task_cfgs.values()
    )
    if all_exist:
        return

    config_dir = Path(config_path).resolve().parent
    search_roots: List[Path] = [config_dir]
    # Also include existing image_roots (important when config was copied to /kaggle/working/active_llava_config.yaml)
    for orig_r in cfg["data"].get("image_roots") or []:
        rp = Path(orig_r)
        if rp.is_dir() and rp not in search_roots:
            search_roots.append(rp)
    # Also scan /kaggle/input dataset mount dirs if present
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for cand in sorted(kaggle_in.glob("*")):
            if cand.is_dir() and cand.name != "datasets" and cand not in search_roots:
                search_roots.append(cand)
        datasets_dir = kaggle_in / "datasets"
        if datasets_dir.is_dir():
            for cand in sorted(datasets_dir.glob("*/*")):
                if cand.is_dir() and cand not in search_roots:
                    search_roots.append(cand)

    # Check if rebasing to existing search_roots alone resolves at least one train_file
    def _try_resolve_file(orig: str, roots: List[Path]) -> Optional[Path]:
        if not orig:
            return None
        if Path(orig).is_file():
            return Path(orig)
        rel = _strip_kaggle_prefix(orig)
        if not rel:
            return None
        rel_path = Path(rel)
        for rt in roots:
            cand = rt / rel_path
            if cand.is_file():
                return cand
            # Also try stripping one leading directory (e.g. UCIT/ImageNet-R/... -> ImageNet-R/...)
            if len(rel_path.parts) > 1:
                cand2 = rt / Path(*rel_path.parts[1:])
                if cand2.is_file():
                    return cand2
        return None

    sample_train = next((tcfg.get("train_file", "") for tcfg in task_cfgs.values() if tcfg.get("train_file")), "")
    if sample_train and _try_resolve_file(sample_train, search_roots) is None:
        for rt in list(search_roots):
            unpack_dir = _maybe_unpack_kaggle_archives(rt, logger)
            if unpack_dir is not None and unpack_dir not in search_roots:
                search_roots.insert(0, unpack_dir)

    rebased_any = False
    for tname, tcfg in task_cfgs.items():
        for split_key in ("train_file", "eval_file"):
            orig = tcfg.get(split_key, "")
            resolved = _try_resolve_file(orig, search_roots)
            if resolved is not None and str(resolved) != orig:
                tcfg[split_key] = str(resolved)
                rebased_any = True

    # Rebase & enrich image_roots
    new_roots: List[str] = []
    seen = set()

    def _add_root(p: Path) -> None:
        s = str(p)
        if s not in seen and p.is_dir():
            seen.add(s)
            new_roots.append(s)

    for rt in search_roots:
        _add_root(rt)
        for child in sorted(rt.iterdir()):
            if child.is_dir():
                _add_root(child)

    for orig_r in cfg["data"].get("image_roots") or []:
        if Path(orig_r).is_dir():
            _add_root(Path(orig_r))
        rel = _strip_kaggle_prefix(orig_r)
        if rel is not None:
            for rt in search_roots:
                cand = (rt / rel) if rel else rt
                if cand.is_dir():
                    _add_root(cand)

    if new_roots:
        cfg["data"]["image_roots"] = new_roots

    if rebased_any:
        logger.info(f"Auto-rebased Kaggle dataset paths using roots: {[str(r) for r in search_roots]}")
    else:
        listing = [p.name for p in sorted(config_dir.iterdir())] if config_dir.is_dir() else []
        logger.info(f"Config dir {config_dir} contents: {listing}")


def main(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.model_name:
        cfg["model"]["model_name"] = args.model_name
    if args.local_files_only:
        cfg["model"]["local_files_only"] = True
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.no_grad_ckpt:
        cfg["model"]["gradient_checkpointing"] = False

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    seed_everything(seed)

    benchmark = args.benchmark or cfg["data"]["benchmark"]
    method = args.method or cfg["adapter"]["method"]
    precision = args.precision or cfg.get("precision", "auto")
    hw = detect_hardware(precision_override=precision)

    out_dir = args.output_dir or str(
        Path(cfg.get("output_dir", "./outputs/llava_mcl")) / f"{benchmark}_{method}_s{seed}"
    )
    logger = ExperimentLogger(out_dir, experiment_name=f"llava_{benchmark}_{method}")
    logger.info(f"Hardware config: {hw.to_dict()}")

    if args.synthetic:
        task_names = args.tasks or ["SynthDomain1", "SynthDomain2"]
        tasks = [
            MLLMTaskSpec(
                name=tname,
                train_dataset=SyntheticMLLMDataset(num_samples=32, vocab_size=128, seq_len=16, visual_tokens=4, seed=seed, task_id=i),
                eval_dataset=SyntheticMLLMDataset(num_samples=16, vocab_size=128, seq_len=16, visual_tokens=4, seed=seed + 50, task_id=i),
                metric_type="accuracy",
            )
            for i, tname in enumerate(task_names)
        ]
        model = SyntheticLLaVAModel(vocab_size=128, hidden_dim=64, visual_tokens=4, num_layers=2).to(hw.torch_device)
        processor = None
        train_collator = _synthetic_collate
        eval_collator = _synthetic_collate
        per_dim = [4, 4, 2, 2]
        r_null = min(16, args.r_null or 16)
        eval_mode = "teacher_forcing"
    else:
        task_map_key = "mllm_dcl_tasks" if benchmark.lower() in ("mllm_dcl", "mllm-dcl", "dcl") else "ucit_tasks"
        _resolve_kaggle_data_paths(cfg, args.config, task_map_key, logger)
        tasks = load_mllm_benchmark(
            benchmark=benchmark,
            task_configs=cfg["data"][task_map_key],
            image_roots=cfg["data"].get("image_roots"),
            subset_tasks=args.tasks or cfg["data"].get("subset_tasks"),
            max_train_samples=args.max_train_samples or cfg["data"].get("max_train_samples"),
            max_eval_samples=args.max_eval_samples or cfg["data"].get("max_eval_samples"),
            seed=seed,
        )
        validate_mllm_tasks(tasks, sample_limit_train=64, sample_limit_eval=None, logger=logger)
        model, processor = load_llava_model_and_processor(cfg, hw)
        img_tok_idx = int(getattr(model.config, "image_token_index", cfg["model"].get("image_token_index", 32000)))
        num_img_toks = int(cfg["model"].get("num_image_tokens", 576))
        max_len = int(cfg["data"].get("max_length", 1024))

        train_collator = LLaVACollator(
            processor=processor,
            max_length=max_len,
            image_token_index=img_tok_idx,
            num_image_tokens=num_img_toks,
            is_eval=False,
        )
        eval_collator = LLaVACollator(
            processor=processor,
            max_length=max_len,
            image_token_index=img_tok_idx,
            num_image_tokens=num_img_toks,
            is_eval=True,
        )
        per_dim = cfg["adapter"]["per_dim_features"]
        r_null = args.r_null if args.r_null is not None else cfg["adapter"]["r_null"]
        eval_mode = cfg["training"].get("eval_mode", "generate")

    damping_lambda = args.damping_lambda if args.damping_lambda is not None else cfg["adapter"]["damping_lambda"]
    anchor_mu = args.anchor_mu if args.anchor_mu is not None else cfg["adapter"]["anchor_mu"]
    lora_r = args.lora_r if args.lora_r is not None else cfg["adapter"].get("lora_r", 4)
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else cfg["adapter"].get("lora_alpha", float(lora_r * 2))
    materialize_threshold = (
        args.materialize_threshold
        if args.materialize_threshold is not None
        else cfg["adapter"].get("materialize_threshold", 2048)
    )

    init_mode = args.init_mode or str(cfg["adapter"].get("init_mode", "orthogonal"))
    alpha_schedule = cfg["adapter"].get("alpha_schedule", "uniform")
    alpha_min_ratio = float(cfg["adapter"].get("alpha_min_ratio", 0.2))
    depth_global_indexing = bool(cfg["adapter"].get("depth_global_indexing", True))
    merge_denoising_energy = float(cfg["adapter"].get("merge_denoising_energy", 1.0))
    merge_denoising_mode = str(cfg["adapter"].get("merge_denoising_mode", "garrote"))

    inject_adapters(
        model=model,
        method=method,
        target_modules=cfg["model"]["target_modules"],
        prefix_filter=cfg["model"].get("prefix_filter", "language_model"),
        per_dim_features=per_dim,
        alpha=cfg["adapter"].get("alpha", 1.0),
        alpha_schedule=alpha_schedule,
        alpha_min_ratio=alpha_min_ratio,
        depth_global_indexing=depth_global_indexing,
        r_null=r_null,
        damping_lambda=damping_lambda,
        quanta_dropout=cfg["adapter"].get("quanta_dropout", 0.0),
        init_mode=init_mode,
        merge_denoising_energy=merge_denoising_energy,
        merge_denoising_mode=merge_denoising_mode,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=cfg["adapter"].get("lora_dropout", 0.0),
        share_qkv_covariance=cfg["adapter"].get("share_qkv_covariance", True),
        fp32_master=cfg["adapter"].get("fp32_master", True),
        materialize_threshold=materialize_threshold,
        use_opt_einsum=cfg["adapter"].get("use_opt_einsum", True),
    )

    hard_core_energy = (
        args.hard_core_energy
        if args.hard_core_energy is not None
        else float(cfg["adapter"].get("hard_core_energy", 0.0))
    )
    adaptive_damping = (
        False
        if args.no_adaptive_damping
        else bool(args.adaptive_damping or cfg["adapter"].get("adaptive_damping", False))
    )
    cov_mode = args.cov_mode or str(cfg["training"].get("cov_mode", "input"))
    ema_decay = (
        args.ema_decay
        if args.ema_decay is not None
        else float(cfg["training"].get("ema_decay", 0.0))
    )

    train_cfg = {
        "method": method,
        "anchor_mu": anchor_mu,
        "lr": args.lr if args.lr is not None else cfg["training"]["lr"],
        "weight_decay": cfg["training"].get("weight_decay", 0.0),
        "ema_decay": ema_decay,
        "ema_start_ratio": float(cfg["training"].get("ema_start_ratio", 0.7)),
        "cov_mode": cov_mode,
        "epochs_per_task": args.epochs if args.epochs is not None else cfg["training"]["epochs_per_task"],
        "micro_batch_size": (
            4 if args.synthetic else (args.micro_batch_size or cfg["training"]["micro_batch_size"])
        ),
        "grad_accum_steps": (
            2 if args.synthetic else (args.grad_accum_steps or cfg["training"]["grad_accum_steps"])
        ),
        "eval_batch_size": (
            4 if args.synthetic else (args.eval_batch_size or cfg["training"]["eval_batch_size"])
        ),
        "num_workers": (
            0
            if args.synthetic
            else (args.num_workers if args.num_workers is not None else cfg["training"]["num_workers"])
        ),
        "warmup_ratio": cfg["training"].get("warmup_ratio", 0.03),
        "max_grad_norm": cfg["training"].get("max_grad_norm", 1.0),
        "cov_max_samples": 32 if args.synthetic else cfg["training"].get("cov_max_samples", 512),
        "cov_eps": cfg["training"].get("cov_eps", 1e-6),
        "trace_normalize": cfg["adapter"].get("trace_normalize", True),
        "projection_mode": args.projection_mode or cfg["adapter"].get("projection_mode", "soft"),
        "time_scaling": cfg["adapter"].get("time_scaling", "none"),
        "tail_floor_damping": bool(cfg["adapter"].get("tail_floor_damping", False)),
        "hard_core_energy": 0.0 if args.synthetic else hard_core_energy,
        "hard_core_damping": float(cfg["adapter"].get("hard_core_damping", 0.95)),
        "max_hard_core_ratio": float(cfg["adapter"].get("max_hard_core_ratio", 0.25)),
        "adaptive_damping": False if args.synthetic else adaptive_damping,
        "open_ratio": float(cfg["adapter"].get("open_ratio", 0.75)),
        "open_gain_threshold": float(cfg["adapter"].get("open_gain_threshold", 0.5)),
        "pretrained_energy": 0.0 if args.synthetic else float(cfg["adapter"].get("pretrained_energy", 0.0)),
        "pretrained_prior_beta": cfg["adapter"].get("pretrained_prior_beta", 0.0),
        "eigh_device": args.eigh_device or cfg["training"].get("eigh_device", "cpu"),
        "erank_device": args.eigh_device or cfg["training"].get("erank_device", cfg["training"].get("eigh_device", "cpu")),
        "log_interval_steps": (
            args.log_interval_steps
            if args.log_interval_steps is not None
            else cfg["training"].get("log_interval_steps", 10)
        ),
        "max_new_tokens": cfg["training"].get("max_new_tokens", 32),
        "eval_mode": eval_mode,
        "seed": seed,
        "keep_per_task_checkpoints": cfg["training"].get("keep_per_task_checkpoints", False),
        "max_steps_per_task": args.max_steps or cfg["training"].get("max_steps_per_task"),
    }

    trainer = LLaVAContinualTrainer(
        model=model,
        tasks=tasks,
        hw=hw,
        config=train_cfg,
        logger=logger,
        train_collator=train_collator,
        eval_collator=eval_collator,
        processor=processor,
    )
    auto_resume = (not args.no_resume) and bool(cfg["training"].get("auto_resume", True))
    return trainer.run(auto_resume=auto_resume)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaVA-1.5-7B MCL Benchmark (MLLM-DCL / UCIT)")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "configs/llava_mcl.yaml"))
    parser.add_argument("--benchmark", type=str, choices=["mllm_dcl", "ucit"], default=None)
    parser.add_argument(
        "--method",
        type=str,
        choices=["sns_quanta", "vanilla_quanta", "lora", "null_space_lora", "keeplora"],
        default=None,
    )
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank r (for lora / null_space_lora / keeplora)")
    parser.add_argument("--lora-alpha", type=float, default=None, help="Override LoRA alpha scaling")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--r-null", type=int, default=None)
    parser.add_argument("--damping-lambda", type=float, default=None)
    parser.add_argument("--anchor-mu", type=float, default=None)
    parser.add_argument("--init-mode", type=str, choices=["orthogonal", "kaiming"], default=None)
    parser.add_argument("--hard-core-energy", type=float, default=None)
    parser.add_argument("--adaptive-damping", action="store_true", help="Enable spectrum-adaptive openness-guaranteed damping")
    parser.add_argument("--no-adaptive-damping", action="store_true", help="Disable spectrum-adaptive damping")
    parser.add_argument("--cov-mode", type=str, choices=["input", "fisher", "gsw", "causal_mask"], default=None)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--projection-mode", type=str, choices=["soft", "hard", "none"], default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--model-name", type=str, default=None, help="Override HF model id or local offline model directory")
    parser.add_argument("--local-files-only", action="store_true", help="Strict offline mode (no HuggingFace network calls)")
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (faster on 48-96GB GPUs)")
    parser.add_argument("--eigh-device", type=str, default=None, help="Device for eigendecomposition & erank (e.g. cuda:0, cpu, auto)")
    parser.add_argument("--materialize-threshold", type=int, default=None, help="Token threshold for Dual-Path Tensor Core GEMM")
    parser.add_argument("--log-interval-steps", type=int, default=None, help="Log training progress every N optimizer steps")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
