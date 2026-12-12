#!/usr/bin/env python3
"""
Phase 0: Go/No-Go Sanity Check — Single-Task Comparison of LoRA vs Vanilla QuanTA vs SNS-QuanTA.

Measures on identical hardware & task splits:
- Zero-shot accuracy vs post-adaptation accuracy (Plasticity)
- Trainable parameter count & percentage
- Effective Rank erank(Delta_W)
- Training wall-clock speed (ms/step) and speed ratio vs LoRA
- Peak GPU VRAM (MB)
- Automated Go/No-Go Gate report exported to CSV, JSON, and Markdown.

Supports real CLIP ViT-B/16 (MTIL tasks e.g. Aircraft, DTD) and `--synthetic` offline mode.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.injector import count_parameters, inject_adapters
from src.data.mtil_datasets import MTILTaskData, SyntheticMTILDataset, load_single_mtil_task
from src.engine.trainer_clip import CLIPContinualTrainer
from src.utils.hardware import cleanup_cuda, detect_hardware, seed_everything
from src.utils.logging_utils import ExperimentLogger, format_markdown_table


class SyntheticDualEncoder(nn.Module):
    """Compact Vision-Text Dual Encoder with Transformer-style q_proj/v_proj for offline sanity checks."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2, image_size: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_embed = nn.Conv2d(3, hidden_dim, kernel_size=8, stride=8)
        self.vision_model = nn.Module()
        blocks = nn.ModuleList()
        for _ in range(num_layers):
            blk = nn.Module()
            blk.norm = nn.LayerNorm(hidden_dim)
            attn = nn.Module()
            attn.q_proj = nn.Linear(hidden_dim, hidden_dim)
            attn.k_proj = nn.Linear(hidden_dim, hidden_dim)
            attn.v_proj = nn.Linear(hidden_dim, hidden_dim)
            attn.out_proj = nn.Linear(hidden_dim, hidden_dim)
            blk.self_attn = attn
            blocks.append(blk)
        self.vision_model.blocks = blocks
        self.head = nn.Linear(hidden_dim, hidden_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(pixel_values)  # (B, D, H', W')
        x = x.flatten(2).transpose(1, 2)    # (B, L, D)
        for blk in self.vision_model.blocks:
            h = blk.norm(x)
            q = blk.self_attn.q_proj(h)
            k = blk.self_attn.k_proj(h)
            v = blk.self_attn.v_proj(h)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            x = x + blk.self_attn.out_proj(out)
        return self.head(x.mean(dim=1))


def _load_clip_model_and_processor(cfg: Dict[str, Any], hw):
    from transformers import CLIPModel, CLIPProcessor

    model_name = cfg["model"]["model_name"]
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    # Keep CLIP ViT-B/16 weights in FP32 for overflow-free AMP autocast(fp16/bf16)
    model.to(device=hw.torch_device, dtype=torch.float32)
    return model, processor


def _build_synthetic_text_fn(hidden_dim: int, seed: int):
    cache: Dict[str, torch.Tensor] = {}

    def text_fn(task: MTILTaskData, device: torch.device) -> torch.Tensor:
        if task.name not in cache:
            g = torch.Generator().manual_seed(seed + abs(hash(task.name)) % 10000)
            cache[task.name] = torch.randn(len(task.class_names), hidden_dim, generator=g)
        return cache[task.name].to(device)

    return text_fn


def run_phase0(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    hw = detect_hardware(precision_override=args.precision or cfg.get("precision", "auto"))
    out_dir = Path(args.output_dir or (Path(cfg.get("output_dir", "./outputs/phase0")) / "phase0_sanity"))
    logger = ExperimentLogger(str(out_dir), experiment_name="phase0_sanity")
    logger.info(f"Hardware detected: {hw.to_dict()}")

    task_names = args.tasks or (["SynthTaskA", "SynthTaskB"] if args.synthetic else ["Aircraft", "DTD"])
    tasks: List[MTILTaskData] = []
    if args.synthetic:
        for idx, tname in enumerate(task_names):
            tr = SyntheticMTILDataset(num_samples=96, num_classes=6, image_size=32, seed=args.seed, task_offset=idx)
            te = SyntheticMTILDataset(num_samples=48, num_classes=6, image_size=32, seed=args.seed + 50, task_offset=idx)
            tasks.append(MTILTaskData(name=tname, train_dataset=tr, test_dataset=te, class_names=[f"c{i}" for i in range(6)], templates=["{}"]))
    else:
        for tname in task_names:
            tasks.append(
                load_single_mtil_task(
                    task_name=tname,
                    data_root=cfg["data"]["data_root"],
                    kaggle_input_map=cfg["data"].get("kaggle_input_map"),
                    image_size=cfg["data"].get("image_size", 224),
                    download=cfg["data"].get("download", True),
                    max_train_samples=args.max_train_samples or cfg["data"].get("max_train_samples"),
                    max_test_samples=args.max_test_samples or cfg["data"].get("max_test_samples"),
                    seed=args.seed,
                )
            )

    variants = [
        {"label": "LoRA (r=4, matched)", "method": "lora", "lora_r": 4, "lora_alpha": 8.0, "anchor_mu": 0.0},
        {"label": "LoRA (r=16)", "method": "lora", "lora_r": 16, "lora_alpha": 32.0, "anchor_mu": 0.0},
        {"label": "Vanilla QuanTA", "method": "vanilla_quanta", "anchor_mu": 0.0},
        {"label": "SNS-QuanTA", "method": "sns_quanta", "anchor_mu": cfg["adapter"].get("anchor_mu", 0.02)},
    ]

    results_rows: List[Dict[str, Any]] = []
    lora_speed_by_task: Dict[str, float] = {}

    for task in tasks:
        for var in variants:
            seed_everything(args.seed)
            if args.synthetic:
                model = SyntheticDualEncoder(hidden_dim=64, num_layers=2, image_size=32).to(hw.torch_device)
                processor = None
                text_fn = _build_synthetic_text_fn(64, args.seed)
                per_dim = [4, 4, 2, 2]
                r_null = 16
                prefix_filter = "vision_model"
            else:
                model, processor = _load_clip_model_and_processor(cfg, hw)
                text_fn = None
                per_dim = cfg["adapter"]["per_dim_features"]
                r_null = cfg["adapter"]["r_null"]
                prefix_filter = cfg["model"].get("prefix_filter", "vision_model")

            inject_adapters(
                model=model,
                method=var["method"],
                target_modules=cfg["model"]["target_modules"],
                prefix_filter=prefix_filter,
                per_dim_features=per_dim,
                alpha=cfg["adapter"].get("alpha", 1.0),
                r_null=r_null,
                damping_lambda=cfg["adapter"].get("damping_lambda", 0.75),
                lora_r=var.get("lora_r", 4),
                lora_alpha=var.get("lora_alpha", 8.0),
                fp32_master=True,
                materialize_threshold=cfg["adapter"].get("materialize_threshold", 2048),
            )
            p_stats = count_parameters(model)

            run_cfg = {
                "method": var["method"],
                "anchor_mu": var["anchor_mu"],
                "lr": args.lr or cfg["training"]["lr"],
                "weight_decay": 0.0,
                "epochs_per_task": args.epochs,
                "batch_size": 16 if args.synthetic else cfg["training"]["batch_size"],
                "eval_batch_size": 32 if args.synthetic else cfg["training"]["eval_batch_size"],
                "num_workers": 0 if args.synthetic else cfg["training"]["num_workers"],
                "cov_max_samples": 64 if args.synthetic else cfg["training"]["cov_max_samples"],
                "seed": args.seed,
                "max_steps_per_task": args.max_steps,
            }

            sub_dir = out_dir / f"{task.name}_{var['method']}_r{var.get('lora_r', 0)}"
            sub_logger = ExperimentLogger(str(sub_dir), experiment_name=f"p0_{task.name}_{var['method']}")
            trainer = CLIPContinualTrainer(
                model=model,
                tasks=[task],
                hw=hw,
                config=run_cfg,
                logger=sub_logger,
                text_encoder_fn=text_fn,
                processor=processor,
            )

            pre_acc = trainer.evaluate_task(task)
            out = trainer.run(auto_resume=False)
            tlog = out["task_logs"][0]
            post_acc = out["acc_matrix"][0][0]

            if var["label"] == "LoRA (r=4, matched)":
                lora_speed_by_task[task.name] = max(tlog["step_ms"], 1e-6)
            speed_ratio = tlog["step_ms"] / lora_speed_by_task.get(task.name, max(tlog["step_ms"], 1e-6))

            row = {
                "task": task.name,
                "variant": var["label"],
                "method": var["method"],
                "trainable_params": int(p_stats["trainable_params"]),
                "trainable_pct": round(p_stats["trainable_pct"], 4),
                "zero_shot_acc": round(pre_acc, 2),
                "post_ft_acc": round(post_acc, 2),
                "gain": round(post_acc - pre_acc, 2),
                "effective_rank": round(tlog["effective_rank"], 2),
                "step_ms": round(tlog["step_ms"], 2),
                "speed_vs_lora": round(speed_ratio, 2),
                "peak_vram_mb": round(tlog["peak_vram_mb"], 1),
            }
            results_rows.append(row)
            logger.info(
                f"[Phase 0] {task.name} | {var['label']} | "
                f"Acc: {pre_acc:.2f}% -> {post_acc:.2f}% | erank={tlog['effective_rank']:.1f} | "
                f"params={p_stats['trainable_params']:,} | {tlog['step_ms']:.2f} ms/step ({speed_ratio:.2f}x LoRA)"
            )
            del model, trainer
            cleanup_cuda()

    logger.save_csv(results_rows, "phase0_comparison.csv")
    logger.save_json({"hardware": hw.to_dict(), "results": results_rows}, "phase0_comparison.json")

    headers = ["task", "variant", "trainable_params", "zero_shot_acc", "post_ft_acc", "gain", "effective_rank", "step_ms", "speed_vs_lora", "peak_vram_mb"]
    md_rows = [[r[h] for h in headers] for r in results_rows]
    md = "# Phase 0 Go/No-Go Sanity Check Report\n\n" + format_markdown_table(headers, md_rows) + "\n"
    md_path = logger.save_markdown(md, "phase0_report.md")
    logger.info(f"Phase 0 report saved to {md_path}")
    return {"results": results_rows, "report_path": str(md_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0 Sanity Check: LoRA vs Vanilla QuanTA vs SNS-QuanTA")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "configs/clip_mtil.yaml"))
    parser.add_argument("--tasks", nargs="+", default=None, help="Task names (default: Aircraft DTD)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true", help="Run fast offline synthetic sanity check")
    return parser.parse_args()


if __name__ == "__main__":
    run_phase0(parse_args())
