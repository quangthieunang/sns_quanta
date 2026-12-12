"""
Continual Learning Training & Evaluation Engine for LLaVA-1.5-7B on MLLM-DCL & UCIT.

Engineered specifically for Kaggle T4x2 (2 x 16GB FP16) & A100/L4 (BF16) without OOM:
- Works seamlessly with multi-GPU sharded models (`device_map="auto"`).
- Supports gradient checkpointing, gradient accumulation, and AMP (`FP16+GradScaler` or `BF16`).
- Uses `expanded_attention_mask` (576 visual tokens + valid text tokens, 0% pad tokens)
  inside `CovarianceCollector` while accumulating C_task directly in CPU FP32 (0 GPU RAM overhead).
- Computes Acc/F1, Average, PostAverage, Last, BWT, Forgetting, Effective Rank, Peak VRAM, Speed.
- Atomic inter-task checkpointing & Auto-Resume against Kaggle's 12-hour runtime limit.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..core.covariance import CovarianceCollector, SharedCovarianceRegistry
from ..core.injector import (
    compute_total_tensor_anchor_loss,
    count_parameters,
    get_adapter_layers,
    get_covariance_layers,
    get_sns_quanta_layers,
)
from ..data.mllm_datasets import MLLMTaskSpec, sample_mllm_subset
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
from .metrics import (
    StepSpeedTracker,
    compute_cl_metrics,
    compute_effective_rank,
    compute_text_generation_metrics,
)


def _get_input_device(model: nn.Module, fallback_device: torch.device) -> torch.device:
    """Return the first GPU device for sharded multi-GPU models (`device_map='auto'`)."""
    if hasattr(model, "device") and isinstance(model.device, torch.device):
        return model.device
    for p in model.parameters():
        return p.device
    return fallback_device


class LLaVAContinualTrainer:
    """
    Continual Learning Trainer for LLaVA-1.5-7B (and compatible multimodal CausalLM models).
    """

    def __init__(
        self,
        model: nn.Module,
        tasks: Sequence[MLLMTaskSpec],
        hw: HardwareConfig,
        config: Dict[str, Any],
        logger: ExperimentLogger,
        train_collator: Optional[Callable] = None,
        eval_collator: Optional[Callable] = None,
        processor: Any = None,
        checkpoint_dir: Optional[str] = None,
    ):
        self.model = model
        self.tasks = list(tasks)
        self.hw = hw
        self.config = config
        self.logger = logger
        self.train_collator = train_collator
        self.eval_collator = eval_collator
        self.processor = processor

        self.method = str(config.get("method", "sns_quanta")).lower().replace("-", "_")
        self.mu = float(config.get("anchor_mu", 5e-4)) if self.method in ("sns_quanta", "vanilla_quanta") else 0.0
        self.lr = float(config.get("lr", 1e-4))
        self.weight_decay = float(config.get("weight_decay", 0.0))
        self.epochs_per_task = int(config.get("epochs_per_task", 1))
        self.micro_batch_size = int(config.get("micro_batch_size", 2))
        self.grad_accum_steps = int(config.get("grad_accum_steps", 16))
        self.eval_batch_size = int(config.get("eval_batch_size", 4))
        self.num_workers = int(config.get("num_workers", 2))
        self.warmup_ratio = float(config.get("warmup_ratio", 0.03))
        self.max_grad_norm = float(config.get("max_grad_norm", 1.0))
        self.cov_max_samples = int(config.get("cov_max_samples", 512))
        self.max_new_tokens = int(config.get("max_new_tokens", 32))
        self.eval_mode = str(config.get("eval_mode", "generate"))  # "generate" or "teacher_forcing"
        self.seed = int(config.get("seed", 42))
        raw_eigh_dev = str(config.get("eigh_device", "cpu"))
        self.eigh_device = self.hw.recommended_eigh_device if raw_eigh_dev == "auto" else raw_eigh_dev
        raw_erank_dev = str(config.get("erank_device", self.eigh_device))
        self.erank_device = self.hw.recommended_eigh_device if raw_erank_dev == "auto" else raw_erank_dev
        self.log_interval_steps = max(1, int(config.get("log_interval_steps", 10)))
        self.max_steps_per_task = config.get("max_steps_per_task", None)

        self.input_device = _get_input_device(self.model, self.hw.torch_device)
        self.sns_layers = get_sns_quanta_layers(self.model)
        self.cov_layers = get_covariance_layers(self.model)
        self.adapter_layers = get_adapter_layers(self.model)

        if self.method in ("sns_quanta", "null_space_lora", "keeplora") and self.cov_layers:
            proj_mode = "hard" if self.method == "keeplora" else str(config.get("projection_mode", "soft"))
            self.registry: Optional[SharedCovarianceRegistry] = SharedCovarianceRegistry(
                eps=float(config.get("cov_eps", 1e-6)),
                trace_normalize=bool(config.get("trace_normalize", True)),
                projection_mode=proj_mode,
                time_scaling=str(config.get("time_scaling", "none")),
            )
            self.registry.register_layers(self.cov_layers)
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

    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        moved: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                moved[k] = v.to(self.input_device, non_blocking=True)
            else:
                moved[k] = v
        return moved

    def _model_forward_kwargs(self, batch: Dict[str, Any], include_labels: bool = True) -> Dict[str, Any]:
        allowed = {"input_ids", "attention_mask", "pixel_values", "image_sizes"}
        if include_labels:
            allowed.add("labels")
        return {k: v for k, v in batch.items() if k in allowed and isinstance(v, torch.Tensor)}

    def _prepare_all_layers(self, task_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        projectors_by_group: Dict[str, Any] = {}
        spectrum_diag: Dict[str, Any] = {}
        if self.registry is not None and self.cov_layers:
            projectors_by_group, spectrum_diag = self.registry.compute_all_projectors(
                self.cov_layers,
                task_idx=task_idx + 1,
                eigh_device=self.eigh_device,
            )
        for name, layer in self.adapter_layers.items():
            if self.registry is not None and name in self.cov_layers:
                group = self.registry.get_group_for_layer(name, layer)
                U_r, d_r = projectors_by_group.get(group, (None, None))
                layer.prepare_for_task(U_r_cpu=U_r, d_r_cpu=d_r)
            else:
                layer.prepare_for_task(None, None)
        return projectors_by_group, spectrum_diag

    def _merge_all_layers(self, projectors_by_group: Dict[str, Any]) -> float:
        eranks: List[float] = []
        for name, layer in self.adapter_layers.items():
            if self.registry is not None and name in self.cov_layers:
                group = self.registry.get_group_for_layer(name, layer)
                U_r, d_r = projectors_by_group.get(group, (None, None))
                delta_w = layer.merge_after_task(U_r_cpu=U_r, d_r_cpu=d_r)
            else:
                delta_w = layer.merge_after_task(None, None)
            eranks.append(compute_effective_rank(delta_w, device=self.erank_device))
        return float(np.mean(eranks)) if eranks else 0.0

    @torch.no_grad()
    def _collect_task_covariance(self, task: MLLMTaskSpec, task_idx: int) -> Dict[str, Any]:
        """Step D: Collect valid visual+text token covariance (strictly masking out PAD tokens)."""
        if self.registry is None or not self.cov_layers:
            return {}

        self.model.eval()
        subset = sample_mllm_subset(
            task.train_dataset,
            max_samples=self.cov_max_samples,
            seed=self.seed + task_idx,
        )
        loader = DataLoader(
            subset,
            batch_size=self.micro_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.hw.device.startswith("cuda"),
            collate_fn=self.train_collator,
        )
        with CovarianceCollector(self.registry, self.cov_layers) as collector:
            for raw_batch in loader:
                batch = self._move_batch_to_device(raw_batch)
                valid_mask = batch.get("expanded_attention_mask", batch.get("attention_mask"))
                collector.set_current_mask(valid_mask)
                fwd_kwargs = self._model_forward_kwargs(batch, include_labels=False)
                with get_amp_context(self.hw):
                    _ = self.model(**fwd_kwargs)
            cov_stats = collector.finalize()
        return cov_stats

    @torch.no_grad()
    def evaluate_task(self, task: MLLMTaskSpec) -> Dict[str, float]:
        """Evaluate on an MLLM task via autoregressive generation (Acc & F1) or teacher forcing."""
        self.model.eval()
        use_gen = (
            self.eval_mode == "generate"
            and hasattr(self.model, "generate")
            and self.processor is not None
        )
        collate_fn = self.eval_collator if use_gen else self.train_collator
        loader = DataLoader(
            task.eval_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.hw.device.startswith("cuda"),
            collate_fn=collate_fn,
        )

        if use_gen:
            predictions: List[str] = []
            references: List[str] = []
            tokenizer = self.processor.tokenizer
            # Restore KV-cache during generation even if gradient_checkpointing disabled it for training
            model_cfg = getattr(self.model, "config", None)
            prev_use_cache = getattr(model_cfg, "use_cache", None) if model_cfg is not None else None
            if model_cfg is not None:
                model_cfg.use_cache = True
            try:
                for raw_batch in loader:
                    refs = raw_batch.get("references", [])
                    batch = self._move_batch_to_device(raw_batch)
                    gen_kwargs = self._model_forward_kwargs(batch, include_labels=False)
                    prompt_len = batch["input_ids"].shape[1]
                    with get_amp_context(self.hw):
                        output_ids = self.model.generate(
                            **gen_kwargs,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    new_tokens = output_ids[:, prompt_len:]
                    decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                    predictions.extend(d.strip() for d in decoded)
                    references.extend(refs)
            finally:
                if model_cfg is not None and prev_use_cache is not None:
                    model_cfg.use_cache = prev_use_cache
            return compute_text_generation_metrics(predictions, references, metric_type=task.metric_type)

        # Teacher-forcing next-token accuracy (fast fallback for synthetic / smoke models)
        correct = 0
        total = 0
        for raw_batch in loader:
            batch = self._move_batch_to_device(raw_batch)
            fwd_kwargs = self._model_forward_kwargs(batch, include_labels=True)
            with get_amp_context(self.hw):
                outputs = self.model(**fwd_kwargs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            labels = batch["labels"]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            valid = shift_labels != -100
            if valid.any():
                preds = shift_logits.argmax(dim=-1)
                correct += int((preds[valid] == shift_labels[valid]).sum().item())
                total += int(valid.sum().item())
        acc = 100.0 * correct / max(total, 1)
        return {"accuracy": acc, "f1": acc, "primary": acc}

    def _train_single_task(self, task: MLLMTaskSpec) -> Dict[str, float]:
        self.model.train()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            betas=(0.9, 0.999),
            weight_decay=self.weight_decay,
        )
        loader = DataLoader(
            task.train_dataset,
            batch_size=self.micro_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.hw.device.startswith("cuda"),
            persistent_workers=(self.num_workers > 0),
            collate_fn=self.train_collator,
        )

        micro_steps_total = len(loader) * self.epochs_per_task
        opt_steps_total = max(1, math.ceil(micro_steps_total / max(self.grad_accum_steps, 1)))
        if self.max_steps_per_task is not None:
            opt_steps_total = min(opt_steps_total, int(self.max_steps_per_task))
        warmup_steps = max(1, int(opt_steps_total * self.warmup_ratio)) if opt_steps_total > 1 else 0

        self.logger.info(
            f"  [Train] {task.name}: samples={len(task.train_dataset):,} | "
            f"micro_bs={self.micro_batch_size} x accum={self.grad_accum_steps} | "
            f"epochs={self.epochs_per_task} | opt_steps={opt_steps_total}"
        )

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, opt_steps_total - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = build_grad_scaler(self.hw)
        speed = StepSpeedTracker(sync_cuda=False)
        reset_peak_vram()

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_anchor = 0.0
        window_loss = 0.0
        window_micro = 0
        micro_count = 0
        opt_steps = 0
        t_train_start = time.perf_counter()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for _epoch in range(self.epochs_per_task):
            for raw_batch in loader:
                if self.max_steps_per_task is not None and opt_steps >= int(self.max_steps_per_task):
                    break
                batch = self._move_batch_to_device(raw_batch)
                fwd_kwargs = self._model_forward_kwargs(batch, include_labels=True)

                speed.start_step()
                with get_amp_context(self.hw):
                    outputs = self.model(**fwd_kwargs)
                    task_loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                    anchor_loss = compute_total_tensor_anchor_loss(self.model, self.mu).to(task_loss.device)
                    loss = (task_loss + anchor_loss) / float(self.grad_accum_steps)

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                micro_count += 1
                loss_val = float(task_loss.item())
                running_loss += loss_val
                window_loss += loss_val
                window_micro += 1
                running_anchor += float(anchor_loss.item())

                is_accum_boundary = (micro_count % self.grad_accum_steps == 0)
                if is_accum_boundary:
                    step_taken = True
                    if scaler is not None:
                        if self.max_grad_norm > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        step_taken = scaler.get_scale() >= scale_before
                    else:
                        if self.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if step_taken:
                        scheduler.step()
                    opt_steps += 1

                    if opt_steps == 1 or (opt_steps % self.log_interval_steps == 0) or opt_steps == opt_steps_total:
                        elapsed = time.perf_counter() - t_train_start
                        sec_per_opt = elapsed / max(opt_steps, 1)
                        eta_min = (sec_per_opt * max(0, opt_steps_total - opt_steps)) / 60.0
                        cur_lr = optimizer.param_groups[0]["lr"]
                        self.logger.info(
                            f"    step {opt_steps}/{opt_steps_total} | "
                            f"loss={window_loss / max(window_micro, 1):.4f} | "
                            f"lr={cur_lr:.2e} | {sec_per_opt:.2f}s/opt_step | "
                            f"ETA={eta_min:.1f}m | VRAM={get_peak_vram_mb():.0f}MB"
                        )
                        window_loss = 0.0
                        window_micro = 0

                speed.end_step(batch_size=batch["input_ids"].shape[0])

            if self.max_steps_per_task is not None and opt_steps >= int(self.max_steps_per_task):
                break

        # Flush remaining accumulated gradients if micro_count is not divisible by grad_accum_steps
        if micro_count % self.grad_accum_steps != 0:
            step_taken = True
            if scaler is not None:
                if self.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                step_taken = scaler.get_scale() >= scale_before
            else:
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step_taken:
                scheduler.step()
            opt_steps += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        return {
            "train_loss": running_loss / max(micro_count, 1),
            "anchor_loss": running_anchor / max(micro_count, 1),
            "opt_steps": opt_steps,
            "step_ms": speed.ms_per_step,
            "peak_vram_mb": get_peak_vram_mb(),
        }

    def run(self, auto_resume: bool = True) -> Dict[str, Any]:
        task_names = [t.name for t in self.tasks]
        T = len(self.tasks)
        acc_matrix: List[List[float]] = [[0.0] * T for _ in range(T)]
        f1_matrix: List[List[float]] = [[0.0] * T for _ in range(T)]
        task_logs: List[Dict[str, Any]] = []
        start_task_idx = 0

        if auto_resume:
            resumed = self.ckpt_manager.load_if_exists(self.model, self.registry)
            if resumed is not None:
                start_task_idx = resumed["last_completed_task_idx"] + 1
                acc_matrix = resumed["acc_matrix"]
                task_logs = resumed["task_logs"]
                f1_matrix = resumed.get("extra_state", {}).get("f1_matrix", f1_matrix)
                self.logger.info(
                    f"[Auto-Resume] Restored LLaVA checkpoint after Task {start_task_idx}/{T}. "
                    f"Resuming from Task {start_task_idx + 1}."
                )

        param_stats = count_parameters(self.model)
        self.logger.info(
            f"Starting LLaVA MCL ({self.method}) on {T} tasks | "
            f"GPUs={self.hw.num_gpus} ({self.hw.amp_dtype_name}) | "
            f"Adapter layers={len(self.adapter_layers)} | Total params={param_stats['total_params']:,}"
        )

        for task_idx in range(start_task_idx, T):
            task = self.tasks[task_idx]
            t0 = time.perf_counter()
            self.logger.info(f"=== Task {task_idx + 1}/{T}: {task.name} ===")

            projectors, _ = self._prepare_all_layers(task_idx)
            train_stats = self._train_single_task(task)

            t_merge = time.perf_counter()
            mean_erank = self._merge_all_layers(projectors)
            self.logger.info(
                f"  [Merge] Merged {len(self.adapter_layers)} layers in "
                f"{time.perf_counter() - t_merge:.1f}s (mean erank={mean_erank:.1f}, device={self.erank_device})"
            )

            t_cov = time.perf_counter()
            self._collect_task_covariance(task, task_idx)
            self.logger.info(f"  [Cov] Collected task covariance in {time.perf_counter() - t_cov:.1f}s")

            for eval_idx, eval_task in enumerate(self.tasks):
                t_ev = time.perf_counter()
                m = self.evaluate_task(eval_task)
                acc_matrix[task_idx][eval_idx] = m["primary"]
                f1_matrix[task_idx][eval_idx] = m["f1"]
                self.logger.info(
                    f"  [Eval {eval_idx + 1}/{T}] {eval_task.name}: "
                    f"Primary={m['primary']:.2f}% | F1={m['f1']:.2f}% ({time.perf_counter() - t_ev:.1f}s)"
                )

            duration_sec = time.perf_counter() - t0
            log_entry = {
                "task_idx": task_idx,
                "task_name": task.name,
                "train_loss": train_stats["train_loss"],
                "anchor_loss": train_stats["anchor_loss"],
                "eval_self": acc_matrix[task_idx][task_idx],
                "eval_self_f1": f1_matrix[task_idx][task_idx],
                "effective_rank": mean_erank,
                "step_ms": train_stats["step_ms"],
                "peak_vram_mb": train_stats["peak_vram_mb"],
                "duration_sec": round(duration_sec, 2),
            }
            task_logs.append(log_entry)
            self.logger.info(
                f"Task {task_idx + 1}/{T} ({task.name}) done in {duration_sec:.1f}s | "
                f"Primary={acc_matrix[task_idx][task_idx]:.2f}% | F1={f1_matrix[task_idx][task_idx]:.2f}% | "
                f"erank={mean_erank:.1f} | Peak VRAM={train_stats['peak_vram_mb']:.0f}MB"
            )

            self.ckpt_manager.save(
                model=self.model,
                registry=self.registry,
                last_completed_task_idx=task_idx,
                task_names=task_names,
                acc_matrix=acc_matrix,
                task_logs=task_logs,
                extra_state={"f1_matrix": f1_matrix},
            )
            self.logger.save_json(
                {
                    "last_completed_task_idx": task_idx,
                    "task_names": task_names,
                    "accuracy_matrix": acc_matrix,
                    "f1_matrix": f1_matrix,
                    "task_logs": task_logs,
                },
                filename=f"llava_mcl_{self.method}_partial.json",
            )
            cleanup_cuda()

        cl_metrics = compute_cl_metrics(acc_matrix)
        cl_metrics["Mean_Effective_Rank"] = (
            float(np.mean([d["effective_rank"] for d in task_logs])) if task_logs else 0.0
        )
        cl_metrics["Peak_VRAM_MB"] = (
            float(max([d["peak_vram_mb"] for d in task_logs])) if task_logs else 0.0
        )
        cl_metrics["Mean_Step_Ms"] = (
            float(np.mean([d["step_ms"] for d in task_logs])) if task_logs else 0.0
        )

        exported_files = self.logger.export_cl_report(
            task_names=task_names,
            acc_matrix=acc_matrix,
            cl_metrics=cl_metrics,
            task_logs=task_logs,
            metadata={
                "method": self.method,
                "num_gpus": self.hw.num_gpus,
                "precision": self.hw.amp_dtype_name,
                "epochs_per_task": self.epochs_per_task,
                "lr": self.lr,
                "anchor_mu": self.mu,
            },
            prefix=f"llava_mcl_{self.method}",
        )
        return {
            "task_names": task_names,
            "acc_matrix": acc_matrix,
            "f1_matrix": f1_matrix,
            "cl_metrics": cl_metrics,
            "task_logs": task_logs,
            "exported_files": exported_files,
        }
