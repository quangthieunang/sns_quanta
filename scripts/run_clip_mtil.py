#!/usr/bin/env python3
"""
Full Continual Learning Runner for CLIP ViT-B/16 on MTIL (11 Tasks, Order-I / Order-II).

Supports:
- SNS-QuanTA, Vanilla QuanTA, and Sequential LoRA baselines
- HuggingFace CLIP (`openai/clip-vit-base-patch16`) and OpenAI/open_clip (`DecomposedMultiheadAttention`)
- Automatic GPU precision selection (T4/P100 FP16+GradScaler; L4/A100 BF16)
- Atomic inter-task Checkpoint & Auto-Resume for Kaggle 12h sessions
- Automatic CSV, JSON, and Markdown report generation
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_phase0_sanity import SyntheticDualEncoder, _build_synthetic_text_fn
from src.core.injector import inject_adapters
from src.data.mtil_datasets import MTILTaskData, SyntheticMTILDataset, build_mtil_tasks
from src.engine.trainer_clip import CLIPContinualTrainer
from src.utils.hardware import (
    destroy_distributed_if_needed,
    detect_hardware,
    init_distributed_if_needed,
    seed_everything,
)
from src.utils.logging_utils import ExperimentLogger


def load_clip_backbone(cfg: Dict[str, Any], hw):
    backend = cfg["model"].get("backend", "huggingface").lower()
    if backend == "huggingface":
        from transformers import CLIPModel, CLIPProcessor

        model_name = cfg["model"]["model_name"]
        local_only = bool(
            cfg["model"].get("local_files_only", False)
            or os.environ.get("HF_HUB_OFFLINE") == "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            or Path(model_name).is_dir()
        )
        processor = CLIPProcessor.from_pretrained(model_name, local_files_only=local_only)
        model = CLIPModel.from_pretrained(model_name, local_files_only=local_only)
        # Keep CLIP ViT-B/16 (149M, ~600MB) in FP32 so PyTorch AMP autocast(fp16/bf16) keeps
        # LayerNorm, residual streams, and logit_scale overflow-free on T4/P100 FP16!
        model.to(device=hw.torch_device, dtype=torch.float32)
        return model, processor, cfg["model"].get("prefix_filter", "vision_model")

    if backend == "open_clip":
        import open_clip

        model_name = cfg["model"].get("open_clip_model", "ViT-B-16")
        pretrained = cfg["model"].get("open_clip_pretrained", "openai")
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(model_name)
        model.to(device=hw.torch_device, dtype=torch.float32)
        return model, tokenizer, "visual"

    raise ValueError(f"Unsupported CLIP backend={backend!r}")


def main(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.model_name:
        cfg["model"]["model_name"] = args.model_name
    if args.local_files_only:
        cfg["model"]["local_files_only"] = True
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    seed_everything(seed)

    method = args.method or cfg["adapter"]["method"]
    order = args.order or cfg["data"]["order"]
    precision = args.precision or cfg.get("precision", "auto")
    hw = detect_hardware(precision_override=precision)
    hw = init_distributed_if_needed(hw)

    out_dir = args.output_dir or str(Path(cfg.get("output_dir", "./outputs/clip_mtil")) / f"{method}_{order}_s{seed}")
    logger = ExperimentLogger(out_dir, experiment_name=f"clip_mtil_{method}_{order}", enabled=hw.is_main_process)
    logger.info(f"Hardware config: {hw.to_dict()}")

    try:
        if args.synthetic:
            task_names = args.tasks or ["Synth1", "Synth2", "Synth3"]
            tasks = [
                MTILTaskData(
                    name=tname,
                    train_dataset=SyntheticMTILDataset(num_samples=64, num_classes=5, image_size=32, seed=seed, task_offset=i),
                    test_dataset=SyntheticMTILDataset(num_samples=32, num_classes=5, image_size=32, seed=seed + 100, task_offset=i),
                    class_names=[f"cls_{c}" for c in range(5)],
                    templates=["{}"],
                )
                for i, tname in enumerate(task_names)
            ]
            model = SyntheticDualEncoder(hidden_dim=64, num_layers=2, image_size=32).to(hw.torch_device)
            processor = None
            text_fn = _build_synthetic_text_fn(64, seed)
            prefix_filter = "vision_model"
            per_dim = [4, 4, 2, 2]
            r_null = min(16, args.r_null or 16)
        else:
            # Under DDP, let rank 0 download/prepare datasets & HF backbone first to avoid disk races
            def _load_data_and_model(allow_download: bool):
                tks = build_mtil_tasks(
                    order=order,
                    data_root=args.data_root or cfg["data"]["data_root"],
                    kaggle_input_map=cfg["data"].get("kaggle_input_map"),
                    subset_tasks=args.tasks or cfg["data"].get("subset_tasks"),
                    image_size=cfg["data"].get("image_size", 224),
                    download=allow_download,
                    max_train_samples=args.max_train_samples or cfg["data"].get("max_train_samples"),
                    max_test_samples=args.max_test_samples or cfg["data"].get("max_test_samples"),
                    seed=seed,
                )
                mdl, proc, pfx = load_clip_backbone(cfg, hw)
                return tks, mdl, proc, pfx

            if hw.is_distributed:
                import torch.distributed as dist

                if hw.is_main_process:
                    tasks, model, processor, prefix_filter = _load_data_and_model(cfg["data"].get("download", True))
                dist.barrier()
                if not hw.is_main_process:
                    tasks, model, processor, prefix_filter = _load_data_and_model(cfg["data"].get("download", True))
                dist.barrier()
            else:
                tasks, model, processor, prefix_filter = _load_data_and_model(cfg["data"].get("download", True))

            text_fn = None
            per_dim = cfg["adapter"]["per_dim_features"]
            r_null = args.r_null if args.r_null is not None else cfg["adapter"]["r_null"]

        damping_lambda = args.damping_lambda if args.damping_lambda is not None else cfg["adapter"]["damping_lambda"]
        anchor_mu = args.anchor_mu if args.anchor_mu is not None else cfg["adapter"]["anchor_mu"]
        lora_r = args.lora_r if args.lora_r is not None else cfg["adapter"].get("lora_r", 4)
        lora_alpha = args.lora_alpha if args.lora_alpha is not None else cfg["adapter"].get("lora_alpha", float(lora_r * 2))
        alpha_schedule = cfg["adapter"].get("alpha_schedule", "uniform")
        alpha_min_ratio = float(cfg["adapter"].get("alpha_min_ratio", 0.5))
        init_mode = str(cfg["adapter"].get("init_mode", "kaiming"))
        merge_denoising_energy = float(cfg["adapter"].get("merge_denoising_energy", 1.0))
        merge_denoising_mode = str(cfg["adapter"].get("merge_denoising_mode", "hard"))
        dense_projector_max_dim = int(cfg["adapter"].get("dense_projector_max_dim", 1024))
        proj_alpha_scale = cfg["adapter"].get("proj_alpha_scale", None)
        depth_global_indexing = bool(cfg["adapter"].get("depth_global_indexing", True))

        inject_adapters(
            model=model,
            method=method,
            target_modules=cfg["model"]["target_modules"],
            prefix_filter=prefix_filter,
            per_dim_features=per_dim,
            alpha=cfg["adapter"].get("alpha", 1.0),
            alpha_schedule=alpha_schedule,
            alpha_min_ratio=alpha_min_ratio,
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
            materialize_threshold=cfg["adapter"].get("materialize_threshold", 2048),
            dense_projector_max_dim=dense_projector_max_dim,
            use_opt_einsum=cfg["adapter"].get("use_opt_einsum", True),
            freeze_base=True,
            min_layer_idx=cfg["model"].get("vision_min_layer_idx", None),
            proj_alpha_scale=proj_alpha_scale,
            depth_global_indexing=depth_global_indexing,
        )

        # Optional SNS-QuanTA++ Deep Vision MLP/FFN adaptation (e.g. fc1 on layers 6..11, d_in=768 -> 0.115M params)
        adapt_vision_mlp = (not args.synthetic) and bool(cfg["model"].get("adapt_vision_mlp", False))
        if adapt_vision_mlp:
            vmlp_targets = cfg["model"].get("vision_mlp_target_modules", ["fc1"])
            vmlp_min_layer = cfg["model"].get("vision_mlp_min_layer_idx", 6)
            vmlp_max_layer = cfg["model"].get("vision_mlp_max_layer_idx", None)
            vmlp_per_dim = cfg["adapter"].get("vision_mlp_per_dim_features", None)
            vmlp_alpha = float(cfg["adapter"].get("vision_mlp_alpha", 0.35))
            vmlp_r_null = int(cfg["adapter"].get("vision_mlp_r_null", r_null))
            inject_adapters(
                model=model,
                method=method,
                target_modules=vmlp_targets,
                prefix_filter=prefix_filter,
                per_dim_features=vmlp_per_dim,
                alpha=vmlp_alpha,
                alpha_schedule=alpha_schedule,
                alpha_min_ratio=alpha_min_ratio,
                r_null=vmlp_r_null,
                damping_lambda=damping_lambda,
                quanta_dropout=cfg["adapter"].get("quanta_dropout", 0.0),
                init_mode=init_mode,
                merge_denoising_energy=merge_denoising_energy,
                merge_denoising_mode=merge_denoising_mode,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=cfg["adapter"].get("lora_dropout", 0.0),
                share_qkv_covariance=False,
                fp32_master=cfg["adapter"].get("fp32_master", True),
                materialize_threshold=cfg["adapter"].get("materialize_threshold", 2048),
                dense_projector_max_dim=dense_projector_max_dim,
                use_opt_einsum=cfg["adapter"].get("use_opt_einsum", True),
                freeze_base=False,
                min_layer_idx=vmlp_min_layer,
                max_layer_idx=vmlp_max_layer,
                depth_global_indexing=depth_global_indexing,
            )

        # Optional Phase 2 Dual-Encoder adaptation: Text Encoder adapters (Option 2B: full 12 blocks or 2A: 6..11)
        adapt_text = (not args.synthetic) and bool(cfg["model"].get("adapt_text_encoder", False))
        if adapt_text:
            text_prefix = cfg["model"].get(
                "text_prefix_filter",
                "text_model" if cfg["model"].get("backend", "huggingface").lower() == "huggingface" else "transformer",
            )
            text_targets = cfg["model"].get("text_target_modules", ["q_proj", "v_proj"])
            text_min_layer_idx = cfg["model"].get("text_min_layer_idx", None)
            text_per_dim = cfg["adapter"].get("text_per_dim_features", None)
            text_alpha = float(cfg["adapter"].get("text_alpha", 0.25))
            text_r_null = int(cfg["adapter"].get("text_r_null", 512))
            inject_adapters(
                model=model,
                method=method,
                target_modules=text_targets,
                prefix_filter=text_prefix,
                per_dim_features=text_per_dim,
                alpha=text_alpha,
                alpha_schedule=alpha_schedule,
                alpha_min_ratio=alpha_min_ratio,
                r_null=text_r_null,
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
                materialize_threshold=cfg["adapter"].get("materialize_threshold", 2048),
                dense_projector_max_dim=dense_projector_max_dim,
                use_opt_einsum=cfg["adapter"].get("use_opt_einsum", True),
                freeze_base=False,
                min_layer_idx=text_min_layer_idx,
                depth_global_indexing=depth_global_indexing,
            )

        eigh_dev = cfg["training"].get("eigh_device", "auto")
        if eigh_dev == "auto":
            eigh_dev = hw.recommended_eigh_device
        elif eigh_dev.startswith("cuda") and hw.is_distributed:
            eigh_dev = hw.device

        text_anchor_gamma = (
            args.text_anchor_gamma
            if args.text_anchor_gamma is not None
            else float(cfg["adapter"].get("text_anchor_gamma", 0.0))
        )
        historical_text_anchor_gamma = (
            args.historical_text_anchor_gamma
            if args.historical_text_anchor_gamma is not None
            else float(cfg["adapter"].get("historical_text_anchor_gamma", 0.0))
        )
        vision_orth_gamma = (
            args.vision_orth_gamma
            if args.vision_orth_gamma is not None
            else float(cfg["adapter"].get("vision_orth_gamma", 0.0))
        )
        vision_orth_prev_gamma = (
            args.vision_orth_prev_gamma
            if args.vision_orth_prev_gamma is not None
            else float(cfg["adapter"].get("vision_orth_prev_gamma", 0.0))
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
        use_visual_prototypes = bool(
            args.use_visual_prototypes or cfg["adapter"].get("use_visual_prototypes", False)
        )
        time_scaling = args.time_scaling or cfg["adapter"].get("time_scaling", "none")

        train_cfg = {
            "method": method,
            "anchor_mu": anchor_mu,
            "text_anchor_gamma": 0.0 if args.synthetic else text_anchor_gamma,
            "historical_text_anchor_gamma": 0.0 if args.synthetic else historical_text_anchor_gamma,
            "historical_text_max_classes": int(cfg["adapter"].get("historical_text_max_classes", 64)),
            "vision_orth_gamma": 0.0 if args.synthetic else vision_orth_gamma,
            "vision_orth_prev_gamma": 0.0 if args.synthetic else vision_orth_prev_gamma,
            "vision_orth_cone_energy": float(cfg["adapter"].get("vision_orth_cone_energy", 0.99)),
            "vision_orth_max_cone_ratio": float(cfg["adapter"].get("vision_orth_max_cone_ratio", 0.65)),
            "label_smoothing": float(cfg["training"].get("label_smoothing", 0.0)),
            "ema_decay": float(cfg["training"].get("ema_decay", 0.0)),
            "ema_start_ratio": float(cfg["training"].get("ema_start_ratio", 0.7)),
            "cov_mode": "input" if args.synthetic else cov_mode,
            "fisher_temperature": float(cfg["training"].get("fisher_temperature", 35.0)),
            "hard_core_energy": 0.0 if args.synthetic else hard_core_energy,
            "hard_core_damping": float(cfg["adapter"].get("hard_core_damping", 0.95)),
            "max_hard_core_ratio": float(cfg["adapter"].get("max_hard_core_ratio", 0.25)),
            "adaptive_damping": False if args.synthetic else adaptive_damping,
            "open_ratio": float(cfg["adapter"].get("open_ratio", 0.75)),
            "open_gain_threshold": float(cfg["adapter"].get("open_gain_threshold", 0.5)),
            "use_visual_prototypes": False if args.synthetic else use_visual_prototypes,
            "proto_eval_alpha": float(cfg["adapter"].get("proto_eval_alpha", 0.5)),
            "eval_zero_shot": bool(cfg["training"].get("eval_zero_shot", True)),
            "cache_frozen_text_layers": bool(cfg["training"].get("cache_frozen_text_layers", True)),
            "lr": args.lr if args.lr is not None else cfg["training"]["lr"],
            "weight_decay": cfg["training"].get("weight_decay", 0.0),
            "epochs_per_task": args.epochs if args.epochs is not None else cfg["training"]["epochs_per_task"],
            "batch_size": 16 if args.synthetic else cfg["training"]["batch_size"],
            "eval_batch_size": 32 if args.synthetic else cfg["training"]["eval_batch_size"],
            "num_workers": 0 if args.synthetic else cfg["training"]["num_workers"],
            "warmup_ratio": cfg["training"].get("warmup_ratio", 0.05),
            "max_grad_norm": cfg["training"].get("max_grad_norm", 1.0),
            "cov_max_samples": 64 if args.synthetic else cfg["training"].get("cov_max_samples", 2048),
            "cov_eps": cfg["training"].get("cov_eps", 1e-6),
            "trace_normalize": cfg["adapter"].get("trace_normalize", True),
            "projection_mode": args.projection_mode or cfg["adapter"].get("projection_mode", "soft"),
            "time_scaling": time_scaling,
            "tail_floor_damping": cfg["adapter"].get("tail_floor_damping", False),
            "pretrained_energy_vision": 0.0 if args.synthetic else cfg["adapter"].get("pretrained_energy_vision", 0.0),
            "pretrained_energy_text": 0.0 if args.synthetic else cfg["adapter"].get("pretrained_energy_text", 0.0),
            "pretrained_prior_beta": cfg["adapter"].get("pretrained_prior_beta", 0.0),
            "eigh_device": eigh_dev,
            "seed": seed,
            "keep_per_task_checkpoints": cfg["training"].get("keep_per_task_checkpoints", False),
            "min_steps_per_task": None if args.synthetic else cfg["training"].get("min_steps_per_task"),
            "max_steps_per_task": args.max_steps or (None if args.synthetic else cfg["training"].get("max_steps_per_task")),
            "early_stop_loss": None if args.synthetic else cfg["training"].get("early_stop_loss"),
            "early_stop_min_steps": int(cfg["training"].get("early_stop_min_steps", 2500)),
        }

        trainer = CLIPContinualTrainer(
            model=model,
            tasks=tasks,
            hw=hw,
            config=train_cfg,
            logger=logger,
            text_encoder_fn=text_fn,
            processor=processor,
        )
        auto_resume = (not args.no_resume) and bool(cfg["training"].get("auto_resume", True))
        return trainer.run(auto_resume=auto_resume)
    finally:
        destroy_distributed_if_needed()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CLIP ViT-B/16 MTIL Continual Learning Benchmark")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "configs/clip_mtil.yaml"))
    parser.add_argument(
        "--method",
        type=str,
        choices=["sns_quanta", "vanilla_quanta", "lora", "null_space_lora", "keeplora"],
        default=None,
    )
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank r (for lora / null_space_lora / keeplora)")
    parser.add_argument("--lora-alpha", type=float, default=None, help="Override LoRA alpha scaling")
    parser.add_argument("--order", type=str, choices=["order1", "order2"], default=None)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--r-null", type=int, default=None)
    parser.add_argument("--damping-lambda", type=float, default=None)
    parser.add_argument("--anchor-mu", type=float, default=None)
    parser.add_argument("--text-anchor-gamma", type=float, default=None)
    parser.add_argument("--historical-text-anchor-gamma", type=float, default=None)
    parser.add_argument("--vision-orth-gamma", type=float, default=None)
    parser.add_argument("--vision-orth-prev-gamma", type=float, default=None)
    parser.add_argument("--hard-core-energy", type=float, default=None)
    parser.add_argument("--adaptive-damping", action="store_true", help="Enable spectrum-adaptive openness-guaranteed damping")
    parser.add_argument("--no-adaptive-damping", action="store_true", help="Disable spectrum-adaptive damping (fixed schedule ablation)")
    parser.add_argument("--cov-mode", type=str, choices=["input", "fisher", "gsw", "causal_mask"], default=None)
    parser.add_argument("--use-visual-prototypes", action="store_true", help="Enable SNS-QuanTA++_cls prototype head")
    parser.add_argument("--time-scaling", type=str, choices=["none", "sqrt", "linear"], default=None)
    parser.add_argument("--projection-mode", type=str, choices=["soft", "hard", "none"], default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--model-name", type=str, default=None, help="Override HF CLIP model id or local offline directory")
    parser.add_argument("--local-files-only", action="store_true", help="Strict offline mode (no HuggingFace network calls)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
