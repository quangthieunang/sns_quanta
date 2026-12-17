"""
End-to-End Smoke Tests for SNS-QuanTA Benchmark Suite:
1. CLIP MTIL 2-task sequential Continual Learning with Save & Auto-Resume verification
2. LLaVA MCL 2-task sequential Continual Learning (with padding masks) + Save & Auto-Resume
3. Phase 0 Go/No-Go Sanity Check comparing LoRA vs Vanilla QuanTA vs SNS-QuanTA
4. OpenAI CLIP style DecomposedMultiheadAttention injection end-to-end
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_llava_mcl import SyntheticLLaVAModel, _synthetic_collate
from scripts.run_phase0_sanity import SyntheticDualEncoder, _build_synthetic_text_fn, run_phase0
from src.core.injector import get_sns_quanta_layers, inject_adapters
from src.data.mllm_datasets import (
    MLLMInstructionDataset,
    MLLMTaskSpec,
    SyntheticMLLMDataset,
    _extract_qa_pair,
    validate_mllm_tasks,
)
from src.data.mtil_datasets import MTILTaskData, SyntheticMTILDataset
from src.engine.trainer_clip import CLIPContinualTrainer
from src.engine.trainer_llava import LLaVAContinualTrainer
from src.utils.hardware import detect_hardware, seed_everything
from src.utils.logging_utils import ExperimentLogger


def _make_two_clip_tasks(seed: int = 42):
    return [
        MTILTaskData(
            name=f"Task{i + 1}",
            train_dataset=SyntheticMTILDataset(num_samples=48, num_classes=4, image_size=32, seed=seed, task_offset=i),
            test_dataset=SyntheticMTILDataset(num_samples=24, num_classes=4, image_size=32, seed=seed + 100, task_offset=i),
            class_names=[f"cls_{c}" for c in range(4)],
            templates=["{}"],
        )
        for i in range(2)
    ]


def test_clip_e2e_two_tasks_save_and_auto_resume(tmp_path: Path):
    """
    Run Task 1 -> stop & checkpoint -> reconstruct model from scratch -> auto-resume Task 2.
    Verify:
    - Checkpoint saves FP32 master weights, C_cum, and partial TxT matrix
    - Resumed run skips Task 1, uses restored C_cum for Task 2 projector, finishes cleanly
    - Final exported JSON, CSV, and Markdown files exist and are non-empty
    - Vision adapters stay merged (0% inference overhead) after completion
    """
    hw = detect_hardware("fp32")
    tasks = _make_two_clip_tasks(seed=42)
    text_fn = _build_synthetic_text_fn(hidden_dim=64, seed=42)
    run_dir = tmp_path / "clip_resume_test"

    base_cfg = {
        "method": "sns_quanta",
        "anchor_mu": 0.02,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs_per_task": 1,
        "batch_size": 16,
        "eval_batch_size": 24,
        "num_workers": 0,
        "cov_max_samples": 32,
        "seed": 42,
        "eigh_device": "cpu",
    }

    # --- Session 1: Run ONLY Task 1 and save checkpoint ---
    seed_everything(42)
    model_s1 = SyntheticDualEncoder(hidden_dim=64, num_layers=2, image_size=32)
    inject_adapters(
        model_s1,
        method="sns_quanta",
        target_modules=["q_proj", "v_proj"],
        prefix_filter="vision_model",
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
        damping_lambda=0.75,
        share_qkv_covariance=True,
    )
    model_s1.to(hw.device)
    # Verify non-target parameters (patch_embed, head, k_proj, out_proj) are frozen
    assert not model_s1.patch_embed.weight.requires_grad
    assert not model_s1.vision_model.blocks[0].self_attn.k_proj.weight.requires_grad

    logger_s1 = ExperimentLogger(str(run_dir), experiment_name="clip_s1")
    trainer_s1 = CLIPContinualTrainer(
        model=model_s1,
        tasks=tasks,
        hw=hw,
        config=base_cfg,
        logger=logger_s1,
        text_encoder_fn=text_fn,
    )
    # Execute Task 0 only and save checkpoint (simulating Kaggle 12h timeout after Task 1)
    projs, _ = trainer_s1._prepare_all_layers(0)
    t_stats = trainer_s1._train_single_task(tasks[0])
    erank0 = trainer_s1._merge_all_layers(projs)
    trainer_s1._collect_task_covariance(tasks[0], 0)
    row0 = [trainer_s1.evaluate_task(t) for t in tasks]
    partial_matrix = [row0, [0.0, 0.0]]
    partial_logs = [{"task_idx": 0, "task_name": "Task1", "train_loss": t_stats["train_loss"], "eval_self": row0[0], "effective_rank": erank0, "step_ms": t_stats["step_ms"], "peak_vram_mb": 0.0}]
    ckpt_path = trainer_s1.ckpt_manager.save(
        model=model_s1,
        registry=trainer_s1.registry,
        last_completed_task_idx=0,
        task_names=["Task1", "Task2"],
        acc_matrix=partial_matrix,
        task_logs=partial_logs,
    )
    assert ckpt_path.is_file()

    # Save snapshot of Task 1 merged master weight & C_cum for exact comparison after resume
    saved_w_master = {
        k: v._w_master_cpu.clone() for k, v in get_sns_quanta_layers(model_s1).items()
    }
    saved_c_cum = {
        g: trainer_s1.registry.get_c_cum(g).clone() for g in trainer_s1.registry.groups
    }
    assert trainer_s1.registry.num_tasks_accumulated == 1

    # --- Session 2: Brand-new model & trainer, Auto-Resume from Task 2 ---
    seed_everything(999)  # Different initial random weights before resume -> must be overwritten by ckpt
    model_s2 = SyntheticDualEncoder(hidden_dim=64, num_layers=2, image_size=32)
    inject_adapters(
        model_s2,
        method="sns_quanta",
        target_modules=["q_proj", "v_proj"],
        prefix_filter="vision_model",
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
        damping_lambda=0.75,
        share_qkv_covariance=True,
    )
    model_s2.to(hw.device)
    logger_s2 = ExperimentLogger(str(run_dir), experiment_name="clip_s2")
    trainer_s2 = CLIPContinualTrainer(
        model=model_s2,
        tasks=tasks,
        hw=hw,
        config=base_cfg,
        logger=logger_s2,
        text_encoder_fn=text_fn,
    )

    # Check exact restoration before Task 2 runs
    resumed_meta = trainer_s2.ckpt_manager.load_if_exists(model_s2, trainer_s2.registry)
    assert resumed_meta is not None
    assert resumed_meta["last_completed_task_idx"] == 0
    for k, layer in get_sns_quanta_layers(model_s2).items():
        assert torch.allclose(layer._w_master_cpu, saved_w_master[k], atol=1e-6)
    for g in trainer_s2.registry.groups:
        assert torch.allclose(trainer_s2.registry.get_c_cum(g), saved_c_cum[g], atol=1e-6)

    # Now run full auto_resume flow to complete Task 2
    out = trainer_s2.run(auto_resume=True)
    assert len(out["task_logs"]) == 2
    assert out["acc_matrix"][0] == row0
    assert trainer_s2.registry.num_tasks_accumulated == 2

    # Verify all layers end in merged mode (0% inference overhead)
    for layer in get_sns_quanta_layers(model_s2).values():
        assert layer.is_merged is True
        assert layer.U_r is None

    # Verify all report artifacts were generated
    for fkey in ("json", "matrix_csv", "tasks_csv", "markdown"):
        fpath = Path(out["exported_files"][fkey])
        assert fpath.is_file() and fpath.stat().st_size > 0


def test_llava_e2e_two_tasks_mask_and_resume(tmp_path: Path):
    """
    Run 2-task multimodal CausalLM continual learning with real padding masks,
    frozen vision_tower + multi_modal_projector, and checkpoint Save + Auto-Resume.
    """
    hw = detect_hardware("fp32")
    tasks = [
        MLLMTaskSpec(
            name=f"MLLM_Task{i + 1}",
            train_dataset=SyntheticMLLMDataset(num_samples=24, vocab_size=64, seq_len=12, visual_tokens=4, seed=42, task_id=i),
            eval_dataset=SyntheticMLLMDataset(num_samples=12, vocab_size=64, seq_len=12, visual_tokens=4, seed=99, task_id=i),
            metric_type="accuracy",
        )
        for i in range(2)
    ]

    run_dir = tmp_path / "llava_resume_test"
    cfg = {
        "method": "sns_quanta",
        "anchor_mu": 5e-4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs_per_task": 1,
        "micro_batch_size": 4,
        "grad_accum_steps": 2,
        "eval_batch_size": 4,
        "num_workers": 0,
        "cov_max_samples": 16,
        "eval_mode": "teacher_forcing",
        "eigh_device": "cpu",
        "seed": 42,
    }

    seed_everything(42)
    model = SyntheticLLaVAModel(vocab_size=64, hidden_dim=64, visual_tokens=4, num_layers=2)
    inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["q_proj", "v_proj"],
        prefix_filter="language_model",
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
        damping_lambda=1.5,
        share_qkv_covariance=True,
    )
    # Vision tower and projector must remain frozen
    assert not model.vision_tower.weight.requires_grad
    assert not model.multi_modal_projector.weight.requires_grad
    assert len(get_sns_quanta_layers(model)) == 4

    logger = ExperimentLogger(str(run_dir), experiment_name="llava_e2e")
    trainer = LLaVAContinualTrainer(
        model=model,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=logger,
        train_collator=_synthetic_collate,
        eval_collator=_synthetic_collate,
    )
    out = trainer.run(auto_resume=True)

    assert len(out["task_logs"]) == 2
    assert trainer.registry.num_tasks_accumulated == 2
    # Shared Q/V grouping: 2 layers -> only 2 covariance groups instead of 4!
    assert len(trainer.registry.groups) == 2
    assert "Average" in out["cl_metrics"] and "BWT" in out["cl_metrics"]

    # Re-running with auto_resume=True should immediately detect all 2 tasks completed and skip training
    model2 = SyntheticLLaVAModel(vocab_size=64, hidden_dim=64, visual_tokens=4, num_layers=2)
    inject_adapters(
        model2,
        method="sns_quanta",
        target_modules=["q_proj", "v_proj"],
        prefix_filter="language_model",
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
        damping_lambda=1.5,
        share_qkv_covariance=True,
    )
    trainer2 = LLaVAContinualTrainer(
        model=model2,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="llava_e2e_resume"),
        train_collator=_synthetic_collate,
        eval_collator=_synthetic_collate,
    )
    out_resumed = trainer2.run(auto_resume=True)
    assert out_resumed["acc_matrix"] == out["acc_matrix"]


def test_phase0_sanity_script_e2e(tmp_path: Path):
    """Smoke test scripts/run_phase0_sanity.py comparing LoRA vs Vanilla QuanTA vs SNS-QuanTA."""
    args = argparse.Namespace(
        config=str(ROOT_DIR / "configs/clip_mtil.yaml"),
        tasks=["SynthA"],
        epochs=1,
        lr=1e-3,
        max_steps=3,
        max_train_samples=None,
        max_test_samples=None,
        precision="fp32",
        output_dir=str(tmp_path / "phase0"),
        seed=42,
        synthetic=True,
    )
    res = run_phase0(args)
    assert len(res["results"]) == 4  # LoRA r=4, LoRA r=16, Vanilla QuanTA, SNS-QuanTA
    assert Path(res["report_path"]).is_file()
    assert (tmp_path / "phase0" / "phase0_comparison.csv").is_file()
    assert (tmp_path / "phase0" / "phase0_comparison.json").is_file()


def test_openai_clip_mha_injection_e2e():
    """Verify OpenAI CLIP style nn.MultiheadAttention is auto-decomposed and adapted cleanly."""
    class MiniOpenAICLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Module()
            self.visual.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.text_attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)

        def forward(self, x):
            y, _ = self.visual.attn(x, x, x, need_weights=False)
            return y

    torch.manual_seed(0)
    m = MiniOpenAICLIP()
    m.eval()
    x = torch.randn(4, 8, 64)
    y_before = m(x).detach()

    injected = inject_adapters(
        m,
        method="sns_quanta",
        target_modules=["q_proj", "v_proj"],
        prefix_filter="visual",
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
    )
    assert len(injected) == 2
    # Text attention untouched and frozen
    assert isinstance(m.text_attn, nn.MultiheadAttention)
    assert not m.text_attn.in_proj_weight.requires_grad

    for layer in injected.values():
        layer.prepare_for_task(None, None)
    y_after_init = m(x).detach()
    assert (y_after_init - y_before).abs().max().item() < 1e-5


def test_mllm_extract_qa_pair_and_preflight_validation(tmp_path: Path):
    """Verify UCIT/MLLM-DCL `text` eval schema parsing and fail-fast missing-image preflight."""
    import json
    import pytest
    from PIL import Image

    # 1. Verify UCIT & MLLM-DCL test JSON schema (`text` + `answer`) parses non-empty prompt
    sample_eval = {
        "question_id": "1",
        "image": "ImageNet-R/test/img0.jpg",
        "text": "What is the object in the image?\nAnswer using a single word.",
        "answer": "Centipede",
    }
    prompt, answer = _extract_qa_pair(sample_eval)
    assert "<image>" in prompt
    assert "What is the object in the image?" in prompt
    assert answer == "Centipede"

    # 2. Create one valid task and one missing-image task
    img_ok = tmp_path / "TaskOK" / "images" / "ok.jpg"
    img_ok.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(img_ok)

    ok_json = tmp_path / "TaskOK" / "eval.json"
    ok_json.write_text(
        json.dumps([{"image": "TaskOK/images/ok.jpg", "text": "Q?", "answer": "A"}]),
        encoding="utf-8",
    )
    missing_json = tmp_path / "TaskMissing" / "eval.json"
    missing_json.parent.mkdir(parents=True, exist_ok=True)
    missing_json.write_text(
        json.dumps([{"image": "ArxivQA/images/missing.jpg", "text": "Q?", "answer": "A"}]),
        encoding="utf-8",
    )

    ds_ok = MLLMInstructionDataset(str(ok_json), image_roots=[str(tmp_path)])
    ds_missing = MLLMInstructionDataset(str(missing_json), image_roots=[str(tmp_path)])

    # Valid task passes preflight
    validate_mllm_tasks([MLLMTaskSpec(name="TaskOK", train_dataset=ds_ok, eval_dataset=ds_ok)])

    # Missing image task fails fast before model loading / training
    with pytest.raises(FileNotFoundError, match="ArxivQA/images/missing.jpg"):
        validate_mllm_tasks([MLLMTaskSpec(name="ArxivQA", train_dataset=ds_ok, eval_dataset=ds_missing)])


def test_keeplora_and_null_space_lora_math_and_e2e(tmp_path: Path):
    """
    Verify mathematical guarantees and 2-task continual learning E2E for:
    1. KeepLoRA (`keeplora`): frozen projected A_t (A_t U_r == 0), Proposition 1 exact
       orthogonality ||Delta_W U_r|| < 1e-5 after AdamW, pre-trained prior W_p active at Task 1.
    2. Null-Space LoRA (`null_space_lora`): forward soft projector P_{t-1} with exact Tikhonov
       spectral attenuation lambda / (sigma_i + lambda) after AdamW, both A_t & B_t trainable.
    """
    from src.core.injector import LoRALinear

    torch.manual_seed(0)
    d = 64
    r_null = 16
    # Build orthonormal basis U_r and descending eigenvalues sigma_r
    q, _ = torch.linalg.qr(torch.randn(d, r_null))
    U_r = q.contiguous()
    sigma_r = torch.linspace(20.0, 1.0, r_null)
    lam = 1.5
    d_r_soft = sigma_r / (sigma_r + lam)
    d_r_hard = torch.ones_like(sigma_r)

    # --- 1. KeepLoRA Proposition 1 exact orthogonality ---
    base1 = nn.Linear(d, d, bias=False)
    kl = LoRALinear.from_linear(base1, r=4, lora_alpha=8.0, lora_mode="keeplora", r_null=r_null)
    kl.prepare_for_task(U_r_cpu=U_r, d_r_cpu=d_r_hard)
    assert kl.lora_A.requires_grad is False
    assert kl.lora_B.requires_grad is True
    opt = torch.optim.AdamW([p for p in kl.parameters() if p.requires_grad], lr=5e-2, weight_decay=0.01)
    for _ in range(30):
        opt.zero_grad()
        loss = (kl(torch.randn(16, d)) ** 2).mean()
        loss.backward()
        opt.step()
    delta_kl = kl.merge_after_task(U_r_cpu=U_r, d_r_cpu=d_r_hard)
    assert (delta_kl @ U_r).abs().max().item() < 1e-5
    assert torch.linalg.matrix_rank(delta_kl).item() <= 4

    # --- 2. Null-Space LoRA exact soft Tikhonov spectral attenuation ---
    base2 = nn.Linear(d, d, bias=False)
    nsl = LoRALinear.from_linear(base2, r=4, lora_alpha=8.0, lora_mode="null_space", r_null=r_null, damping_lambda=lam)
    nsl.prepare_for_task(U_r_cpu=U_r, d_r_cpu=d_r_soft)
    assert nsl.lora_A.requires_grad is True
    assert nsl.lora_B.requires_grad is True
    opt2 = torch.optim.AdamW([p for p in nsl.parameters() if p.requires_grad], lr=5e-2, weight_decay=0.01)
    for _ in range(30):
        opt2.zero_grad()
        loss = (nsl(torch.randn(16, d)) ** 2).mean()
        loss.backward()
        opt2.step()
    raw_delta = nsl.scaling * (nsl.lora_B.detach().cpu() @ nsl.lora_A.detach().cpu())
    delta_nsl = nsl.merge_after_task(U_r_cpu=U_r, d_r_cpu=d_r_soft)
    expected_ratios = lam / (sigma_r + lam)
    for i in range(r_null):
        lhs = delta_nsl @ U_r[:, i]
        rhs = expected_ratios[i] * (raw_delta @ U_r[:, i])
        assert torch.allclose(lhs, rhs, atol=1e-5, rtol=1e-4)
    assert torch.linalg.matrix_rank(delta_nsl).item() <= 4

    # --- 3. 2-Task CLIP E2E for both `keeplora` and `null_space_lora` ---
    hw = detect_hardware("fp32")
    tasks = _make_two_clip_tasks(seed=42)
    text_fn = _build_synthetic_text_fn(hidden_dim=64, seed=42)

    for method_name in ("keeplora", "null_space_lora"):
        seed_everything(42)
        model = SyntheticDualEncoder(hidden_dim=64, num_layers=2, image_size=32)
        inject_adapters(
            model,
            method=method_name,
            target_modules=["q_proj", "v_proj"],
            prefix_filter="vision_model",
            r_null=16,
            damping_lambda=0.75,
            lora_r=4,
            lora_alpha=8.0,
            share_qkv_covariance=True,
        )
        model.to(hw.device)
        run_dir = tmp_path / f"clip_{method_name}"
        trainer = CLIPContinualTrainer(
            model=model,
            tasks=tasks,
            hw=hw,
            config={
                "method": method_name,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "epochs_per_task": 1,
                "batch_size": 16,
                "eval_batch_size": 24,
                "num_workers": 0,
                "cov_max_samples": 32,
                "seed": 42,
                "eigh_device": "cpu",
            },
            logger=ExperimentLogger(str(run_dir), experiment_name=method_name),
            text_encoder_fn=text_fn,
        )
        assert trainer.registry is not None
        if method_name == "keeplora":
            # KeepLoRA pre-trained principal subspace prior W_p active before Task 1
            for g in trainer.registry.groups:
                assert torch.trace(trainer.registry.get_c_cum(g)).item() > 0.0
        out = trainer.run(auto_resume=False)
        assert len(out["task_logs"]) == 2
        assert trainer.registry.num_tasks_accumulated == 2
        assert (run_dir / "checkpoints" / "cl_state_latest.pt").is_file()


class _SyntheticTextEncoderBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.self_attn.v_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * (self.self_attn.q_proj(x) + self.self_attn.v_proj(x))


class _SyntheticDualVisionTextCLIP(nn.Module):
    """Minimal HuggingFace-compatible CLIP stub with both vision_model and text_model."""

    def __init__(self, vis_dim: int = 64, txt_dim: int = 32, vocab_size: int = 64):
        super().__init__()
        self._vis = SyntheticDualEncoder(hidden_dim=vis_dim, num_layers=2, image_size=32)
        self.text_model = nn.Module()
        self.text_model.embed = nn.Embedding(vocab_size, txt_dim)
        self.text_model.blocks = nn.ModuleList([_SyntheticTextEncoderBlock(txt_dim) for _ in range(2)])
        self.text_projection = nn.Linear(txt_dim, vis_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self._vis.get_image_features(pixel_values=pixel_values)

    def get_text_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.text_model.embed(input_ids)
        for blk in self.text_model.blocks:
            x = blk(x)
        mask_f = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        return self.text_projection(pooled)


class _MockCLIPProcessor:
    def __call__(self, text, return_tensors="pt", padding=True, truncation=True):
        seqs = [[(abs(hash(tok)) % 60) + 1 for tok in s.split()] or [1] for s in text]
        max_len = max(len(s) for s in seqs) + 1  # Add at least 1 PAD token to test mask exclusion
        ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_dual_encoder_clip_sns_quanta_v2_e2e_and_resume(tmp_path: Path):
    """
    End-to-end test for SNS-QuanTA v2 (Phase 1 + Phase 2):
    - Dual-Encoder injection (vision_model q/k/v/o + text_model q/v) with orthogonal gates & gamma=0.2
    - Dual-Subspace Constrained Tikhonov W_p (eps_vision=0.85, eps_text=0.20) + full-spectrum + denoising
    - Live trainable text encoder during training + PAD-masked FP32 text covariance collection
    - Checkpoint save & auto-resume preserving W_p/Q_perp subspaces
    """
    hw = detect_hardware("fp32")
    tasks = _make_two_clip_tasks(seed=42)
    processor = _MockCLIPProcessor()
    run_dir = tmp_path / "clip_dual_v2"

    def _build_model():
        m = _SyntheticDualVisionTextCLIP(vis_dim=64, txt_dim=32)
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            prefix_filter="vision_model",
            per_dim_features=[4, 4, 2, 2],
            alpha=0.5,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=64,
            damping_lambda=0.05,
            init_mode="orthogonal",
            merge_denoising_energy=0.95,
            freeze_base=True,
        )
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "v_proj"],
            prefix_filter="text_model",
            per_dim_features=[4, 2, 2, 2],
            alpha=0.25,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=32,
            damping_lambda=0.05,
            init_mode="orthogonal",
            merge_denoising_energy=0.95,
            freeze_base=False,
        )
        return m.to(hw.device)

    cfg = {
        "method": "sns_quanta",
        "anchor_mu": 0.02,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs_per_task": 1,
        "batch_size": 16,
        "eval_batch_size": 24,
        "num_workers": 0,
        "cov_max_samples": 32,
        "tail_floor_damping": True,
        "pretrained_energy_vision": 0.85,
        "pretrained_energy_text": 0.20,
        "seed": 42,
        "eigh_device": "cpu",
    }

    seed_everything(42)
    model = _build_model()
    trainer = CLIPContinualTrainer(
        model=model,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="dual_v2"),
        processor=processor,
    )
    assert trainer.has_text_adapters is True
    assert trainer.registry is not None and trainer.registry.has_pretrained_subspaces is True

    # Snapshot initial text master weights to verify Text Encoder actually trained
    init_txt_w = {
        k: v._w_master_cpu.clone()
        for k, v in get_sns_quanta_layers(model).items()
        if "text_model" in k
    }
    out = trainer.run(auto_resume=False)
    assert len(out["task_logs"]) == 2
    assert trainer.registry.num_tasks_accumulated == 2

    # Verify both vision & text covariance groups accumulated exactly 2 tasks (trace == 2 * d_in)
    for g in trainer.registry.groups:
        d_in = trainer.registry._group_dims[g]
        assert float(trainer.registry.get_c_cum(g).trace().item()) == pytest.approx(2.0 * d_in, rel=1e-3)

    # Verify text adapter weights updated AND stayed strictly orthogonal to their W_p!
    changed_text = 0
    for k, layer in get_sns_quanta_layers(model).items():
        if "text_model" in k:
            delta_total = layer._w_master_cpu - init_txt_w[k]
            if delta_total.norm().item() > 1e-6:
                changed_text += 1
            W_p = trainer.registry._pretrained_w_p[k]
            assert (delta_total @ W_p).abs().max().item() < 1e-4
    assert changed_text == len(init_txt_w)

    # Verify checkpoint restore recovers pretrained_w_p & skips completed tasks cleanly
    model2 = _build_model()
    trainer2 = CLIPContinualTrainer(
        model=model2,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="dual_v2_resume"),
        processor=processor,
    )
    out2 = trainer2.run(auto_resume=True)
    assert len(out2["task_logs"]) == 2
    assert trainer2.registry.has_pretrained_subspaces is True


def test_multi_template_text_training_and_group1_config_fixes(tmp_path: Path):
    """Verify trainable Text Encoder samples across all prompt templates during training (matching multi-template eval)
    and verify clip_mtil.yaml / SUN397 full-dataset Group-1 fixes."""
    import yaml
    from src.data.mtil_datasets import HF_MTIL_FALLBACK_MIRRORS, HF_MTIL_MIRRORS, _normalize_task_classes_and_splits

    # 1. Verify multi-template sampling during training
    seen_template_ids = set()

    class _TrackingTextModel(_SyntheticDualVisionTextCLIP):
        def get_text_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            # First token encodes the template index (1..4) in our mock processor
            if self.training:
                seen_template_ids.add(int(input_ids[0, 0].item()))
            return super().get_text_features(input_ids=input_ids, attention_mask=attention_mask)

    class _TemplateTagProcessor:
        def __call__(self, text, return_tensors="pt", padding=True, truncation=True):
            n = len(text)
            # Assign distinct tag token based on template prefix
            first_word = text[0].split()[0]
            tag = (sum(ord(c) for c in first_word) % 30) + 1
            ids = torch.full((n, 6), tag, dtype=torch.long)
            ids[:, 4:] = 0
            mask = (ids != 0).long()
            return {"input_ids": ids, "attention_mask": mask}

    hw = detect_hardware("fp32")
    task = MTILTaskData(
        name="MultiTpl",
        train_dataset=SyntheticMTILDataset(num_samples=96, num_classes=4, image_size=32, seed=7),
        test_dataset=SyntheticMTILDataset(num_samples=16, num_classes=4, image_size=32, seed=8),
        class_names=[f"c{i}" for i in range(4)],
        templates=[
            "photo of a {}.",
            "painting of a {}.",
            "sketch of a {}.",
            "sculpture of a {}.",
        ],
    )
    model = _TrackingTextModel(vis_dim=64, txt_dim=32).to(hw.torch_device)
    inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        prefix_filter="vision_model",
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
        init_mode="orthogonal",
        merge_denoising_energy=1.0,
        freeze_base=True,
    )
    inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        prefix_filter="text_model",
        per_dim_features=[4, 2, 2, 2],
        r_null=16,
        init_mode="orthogonal",
        merge_denoising_energy=1.0,
        freeze_base=False,
    )
    trainer = CLIPContinualTrainer(
        model=model,
        tasks=[task],
        hw=hw,
        config={
            "method": "sns_quanta",
            "epochs_per_task": 3,
            "batch_size": 16,
            "eval_batch_size": 16,
            "num_workers": 0,
            "lr": 1e-3,
            "seed": 42,
            "eigh_device": "cpu",
        },
        logger=ExperimentLogger(str(tmp_path / "tpl_run"), experiment_name="tpl_run"),
        processor=_TemplateTagProcessor(),
    )
    backend, tok_sets = trainer._tokenize_train_prompt_sets(task)
    assert backend == "hf" and len(tok_sets) == 4
    trainer.run(auto_resume=False)
    assert len(seen_template_ids) >= 3, f"Expected multi-template sampling during training, saw only {seen_template_ids}"

    # 2. Verify SNS-QuanTA++ Option 2B full-10-epoch config & full SUN397 mirror settings
    with open(ROOT_DIR / "configs/clip_mtil.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["model"]["text_target_modules"] == ["q_proj", "k_proj", "v_proj", "out_proj"]
    assert cfg["model"]["text_min_layer_idx"] is None  # Option 2B: full 12-block Text
    assert cfg["model"]["adapt_vision_mlp"] is True
    assert cfg["model"]["vision_mlp_target_modules"] == ["fc1"]
    assert int(cfg["model"]["vision_mlp_min_layer_idx"]) == 6
    assert int(cfg["adapter"]["r_null"]) == 768
    assert int(cfg["adapter"]["text_r_null"]) == 512
    assert cfg["adapter"]["time_scaling"] == "sqrt"
    assert float(cfg["adapter"]["hard_core_energy"]) == pytest.approx(0.65)
    assert float(cfg["adapter"]["hard_core_damping"]) == pytest.approx(0.95)
    assert float(cfg["adapter"]["max_hard_core_ratio"]) == pytest.approx(0.25)
    assert cfg["adapter"]["adaptive_damping"] is True
    assert float(cfg["adapter"]["open_ratio"]) == pytest.approx(0.75)
    assert float(cfg["adapter"]["open_gain_threshold"]) == pytest.approx(0.50)
    assert cfg["adapter"]["share_qkv_covariance"] is False
    assert float(cfg["adapter"]["historical_text_anchor_gamma"]) == pytest.approx(0.20)
    assert float(cfg["adapter"]["vision_orth_gamma"]) == pytest.approx(0.5)
    assert float(cfg["adapter"]["vision_orth_prev_gamma"]) == pytest.approx(0.25)
    assert float(cfg["adapter"]["vision_orth_cone_energy"]) == pytest.approx(0.99)
    assert float(cfg["adapter"]["vision_orth_max_cone_ratio"]) == pytest.approx(0.65)
    assert float(cfg["adapter"]["pretrained_energy_vision"]) == pytest.approx(0.85)
    assert float(cfg["adapter"]["pretrained_energy_text"]) == pytest.approx(0.20)
    assert float(cfg["adapter"]["merge_denoising_energy"]) == pytest.approx(1.0)
    assert cfg["adapter"]["merge_denoising_mode"] == "garrote"
    assert cfg["training"]["cov_mode"] == "fisher"
    assert float(cfg["training"]["fisher_temperature"]) == pytest.approx(35.0)
    assert float(cfg["training"]["label_smoothing"]) == pytest.approx(0.0)
    assert float(cfg["training"]["ema_decay"]) == pytest.approx(0.99)
    assert float(cfg["training"]["ema_start_ratio"]) == pytest.approx(0.7)
    assert int(cfg["training"]["epochs_per_task"]) == 10
    assert cfg["training"]["max_steps_per_task"] is None
    assert cfg["training"]["early_stop_loss"] is None
    assert HF_MTIL_MIRRORS["SUN397"] == "dpdl-benchmark/sun397"
    assert "tanganke/sun397" in HF_MTIL_FALLBACK_MIRRORS["SUN397"]

    # 3. Verify uniform ImageFolder/HF-disk class normalization helper
    ds = SyntheticMTILDataset(num_samples=15, num_classes=3, image_size=16, seed=0)
    _, _, euro_clean = _normalize_task_classes_and_splits("EuroSAT", ds, ds, ["AnnualCrop", "SeaLake", "Forest"])
    assert euro_clean == ["annual crop land", "lake or sea", "forest"]


def test_p0_zero_shot_eval_text_anchor_and_frozen_text_layer_cache_e2e(tmp_path: Path):
    """Verify P0 features end-to-end on a HF-style CLIP stub with 4 text encoder layers:
    1. Zero-Shot (Task 0) evaluation recorded in JSON/Markdown & preserved on Auto-Resume.
    2. Zero-Shot Text Prototype Anchor (text_anchor_gamma > 0) active & anchored to Task-0 weights.
    3. Frozen shallow text layers (layers 0..1) cached once per task and skipped during training steps,
       while deep text layers (layers 2..3) update cleanly with full gradients."""

    class _HFStyleTextLayer(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(dim, dim)
            self.self_attn.k_proj = nn.Linear(dim, dim)
            self.self_attn.v_proj = nn.Linear(dim, dim)
            self.self_attn.out_proj = nn.Linear(dim, dim)
            self.train_calls = 0

        def forward(self, hidden_states: torch.Tensor, attention_mask=None, causal_attention_mask=None):
            if self.training:
                self.train_calls += 1
            h = self.self_attn.out_proj(
                0.25 * (self.self_attn.q_proj(hidden_states) + self.self_attn.k_proj(hidden_states) + self.self_attn.v_proj(hidden_states))
            )
            return (hidden_states + h,)

    class _HFStyleCLIPStub(nn.Module):
        def __init__(self, vis_dim: int = 64, txt_dim: int = 32, vocab_size: int = 64):
            super().__init__()
            self._vis = SyntheticDualEncoder(hidden_dim=vis_dim, num_layers=2, image_size=32)
            self.text_model = nn.Module()
            self.text_model.eos_token_id = 2
            self.text_model.embeddings = nn.Embedding(vocab_size, txt_dim)
            self.text_model.encoder = nn.Module()
            self.text_model.encoder.layers = nn.ModuleList([_HFStyleTextLayer(txt_dim) for _ in range(4)])
            self.text_model.final_layer_norm = nn.LayerNorm(txt_dim)
            self.text_projection = nn.Linear(txt_dim, vis_dim, bias=False)
            self.logit_scale = nn.Parameter(torch.tensor(2.3))

        def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self._vis.get_image_features(pixel_values=pixel_values)

        def get_text_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            h = self.text_model.embeddings(input_ids)
            for blk in self.text_model.encoder.layers:
                h = blk(h, attention_mask=attention_mask, causal_attention_mask=None)[0]
            h = self.text_model.final_layer_norm(h)
            pooled = h[torch.arange(h.shape[0], device=h.device), input_ids.argmax(dim=-1)]
            return self.text_projection(pooled)

    hw = detect_hardware("fp32")
    tasks = _make_two_clip_tasks(seed=42)
    processor = _MockCLIPProcessor()
    run_dir = tmp_path / "p0_e2e"

    def _build():
        m = _HFStyleCLIPStub(vis_dim=64, txt_dim=32)
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            prefix_filter="vision_model",
            per_dim_features=[4, 4, 2, 2],
            alpha=0.5,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=64,
            damping_lambda=0.45,
            init_mode="orthogonal",
            freeze_base=True,
        )
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            prefix_filter="text_model",
            min_layer_idx=2,
            per_dim_features=[4, 2, 2, 2],
            alpha=0.15,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=32,
            damping_lambda=0.45,
            init_mode="orthogonal",
            freeze_base=False,
        )
        return m.to(hw.torch_device)

    cfg = {
        "method": "sns_quanta",
        "anchor_mu": 0.04,
        "text_anchor_gamma": 1.0,
        "eval_zero_shot": True,
        "cache_frozen_text_layers": True,
        "time_scaling": "sqrt",
        "pretrained_energy_vision": 0.85,
        "pretrained_energy_text": 0.75,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs_per_task": 2,
        "batch_size": 16,
        "eval_batch_size": 24,
        "num_workers": 0,
        "cov_max_samples": 32,
        "seed": 42,
        "eigh_device": "cpu",
    }

    seed_everything(42)
    model = _build()
    trainer = CLIPContinualTrainer(
        model=model,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="p0_e2e"),
        processor=processor,
    )
    # Strictly-online Task-0 text teacher: ZERO future tasks precomputed at Step 0
    assert trainer._teacher_t0 is not None
    assert len(trainer._pretrained_text_anchors) == 0

    out = trainer.run(auto_resume=False)
    assert len(trainer._pretrained_text_anchors) == 2
    # 1. Frozen shallow text layers 0 & 1 must NEVER be executed during training steps!
    assert model.text_model.encoder.layers[0].train_calls == 0
    assert model.text_model.encoder.layers[1].train_calls == 0
    assert model.text_model.encoder.layers[2].train_calls > 0
    assert model.text_model.encoder.layers[3].train_calls > 0

    # 2. Zero-Shot (Task 0) scores exported to output, JSON, and Markdown
    assert out["zero_shot_scores"] is not None and len(out["zero_shot_scores"]) == 2
    assert "ZeroShot_Avg" in out["cl_metrics"]
    md_text = Path(out["exported_files"]["markdown"]).read_text(encoding="utf-8")
    assert "Zero-Shot (Task 0)" in md_text

    # 3. Text anchor loss tracked in logs
    assert all("text_anchor_loss" in entry for entry in out["task_logs"])
    assert any(entry["text_anchor_loss"] > 0.0 for entry in out["task_logs"])

    # 4. Auto-resume restores zero_shot_scores cleanly
    seed_everything(42)
    model2 = _build()
    trainer2 = CLIPContinualTrainer(
        model=model2,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="p0_e2e_resume"),
        processor=processor,
    )
    out2 = trainer2.run(auto_resume=True)
    assert out2["zero_shot_scores"] == out["zero_shot_scores"]


def test_mtil_class_name_normalization_sun397_eurosat():
    """Ensure SUN397 strips both '/a/abbey' (dpdl-benchmark HF) and 'a/abbey' prefixes cleanly."""
    from src.data.mtil_datasets import clean_mtil_class_name

    assert clean_mtil_class_name("SUN397", "/a/abbey") == "abbey"
    assert clean_mtil_class_name("SUN397", "a/abbey") == "abbey"
    assert clean_mtil_class_name("SUN397", "/a/apartment_building/outdoor") == "apartment building outdoor"
    assert clean_mtil_class_name("SUN397", "/b/bakery/shop") == "bakery shop"
    assert clean_mtil_class_name("SUN397", "/z/zoo") == "zoo"
    assert clean_mtil_class_name("EuroSAT", "HerbaceousVegetation") == "brushland or shrubland"
    assert clean_mtil_class_name("EuroSAT", "SeaLake") == "lake or sea"


def test_sns_quanta_pp_e2e_fisher_orth_kd_ema_garrote_and_cls_resume(tmp_path: Path):
    """End-to-end verification of all SNS-QuanTA++ upgrades on a dual-encoder CLIP stub:
    1. Vision Attn + Vision MLP fc1 + Full Text Attn (Option 2B) injection & zero-shock init.
    2. Causal Fisher Covariance (`cov_mode='fisher'`) + Hybrid Hard-Core/Soft-Tail projector.
    3. Dual Orthogonal Semantic Distillation (`L_orth-KD`) with exact 0 gradient inside cone Q_t.
    4. Intra-task Gate EMA + Non-Negative Garrote Merge Denoising + Label Smoothing.
    5. Optional Track-2 Visual Prototypes (`use_visual_prototypes=True`) persisted across Auto-Resume."""

    class _MiniTextBlk(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(dim, dim)
            self.self_attn.k_proj = nn.Linear(dim, dim)
            self.self_attn.v_proj = nn.Linear(dim, dim)
            self.self_attn.out_proj = nn.Linear(dim, dim)

        def forward(self, h: torch.Tensor):
            return h + self.self_attn.out_proj(
                0.25 * (self.self_attn.q_proj(h) + self.self_attn.k_proj(h) + self.self_attn.v_proj(h))
            )

    class _MiniVisionBlk(nn.Module):
        def __init__(self, dim: int, mlp_dim: int):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(dim, dim)
            self.self_attn.k_proj = nn.Linear(dim, dim)
            self.self_attn.v_proj = nn.Linear(dim, dim)
            self.self_attn.out_proj = nn.Linear(dim, dim)
            self.mlp = nn.Module()
            self.mlp.fc1 = nn.Linear(dim, mlp_dim)
            self.mlp.fc2 = nn.Linear(mlp_dim, dim)

        def forward(self, h: torch.Tensor):
            h = h + self.self_attn.out_proj(
                0.25 * (self.self_attn.q_proj(h) + self.self_attn.k_proj(h) + self.self_attn.v_proj(h))
            )
            return h + self.mlp.fc2(F.gelu(self.mlp.fc1(h)))

    class _MiniVisionTower(nn.Module):
        def __init__(self, vis_dim: int, mlp_dim: int):
            super().__init__()
            self.patch = nn.Conv2d(3, vis_dim, kernel_size=16, stride=16)
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([_MiniVisionBlk(vis_dim, mlp_dim) for _ in range(2)])

        def forward(self, pixel_values: torch.Tensor):
            x = self.patch(pixel_values).flatten(2).transpose(1, 2)
            for blk in self.encoder.layers:
                x = blk(x)
            return type("VOut", (), {"pooler_output": x[:, 0, :]})()

    class _MiniCLIPPP(nn.Module):
        def __init__(self, vis_dim: int = 32, mlp_dim: int = 64, txt_dim: int = 32):
            super().__init__()
            self.vision_model = _MiniVisionTower(vis_dim, mlp_dim)
            self.visual_projection = nn.Linear(vis_dim, vis_dim, bias=False)

            self.text_model = nn.Module()
            self.text_model.embeddings = nn.Embedding(64, txt_dim)
            self.text_model.encoder = nn.Module()
            self.text_model.encoder.layers = nn.ModuleList([_MiniTextBlk(txt_dim) for _ in range(2)])
            self.text_projection = nn.Linear(txt_dim, vis_dim, bias=False)
            self.logit_scale = nn.Parameter(torch.tensor(2.3))

        def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.visual_projection(self.vision_model(pixel_values=pixel_values).pooler_output)

        def get_text_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            h = self.text_model.embeddings(input_ids)
            for blk in self.text_model.encoder.layers:
                h = blk(h)
            pooled = h[torch.arange(h.shape[0], device=h.device), input_ids.argmax(dim=-1)]
            return self.text_projection(pooled)

    hw = detect_hardware("fp32")
    tasks = _make_two_clip_tasks(seed=7)
    processor = _MockCLIPProcessor()
    run_dir = tmp_path / "pp_e2e"

    def _build():
        m = _MiniCLIPPP().to(hw.torch_device)
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            prefix_filter="vision_model",
            per_dim_features=[4, 2, 2, 2],
            alpha=0.55,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=32,
            damping_lambda=2.0,
            init_mode="orthogonal",
            merge_denoising_energy=0.92,
            merge_denoising_mode="garrote",
            freeze_base=True,
            depth_global_indexing=True,
        )
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["fc1"],
            prefix_filter="vision_model",
            per_dim_features=[4, 4, 2, 2],
            alpha=0.35,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=32,
            damping_lambda=2.0,
            init_mode="orthogonal",
            merge_denoising_energy=0.92,
            merge_denoising_mode="garrote",
            freeze_base=False,
            min_layer_idx=1,
            depth_global_indexing=True,
        )
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            prefix_filter="text_model",
            per_dim_features=[4, 2, 2, 2],
            alpha=0.22,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            r_null=32,
            damping_lambda=2.0,
            init_mode="orthogonal",
            merge_denoising_energy=0.92,
            merge_denoising_mode="garrote",
            freeze_base=False,
            depth_global_indexing=True,
        )
        return m

    cfg = {
        "method": "sns_quanta",
        "anchor_mu": 0.02,
        "text_anchor_gamma": 0.05,
        "vision_orth_gamma": 2.0,
        "vision_orth_prev_gamma": 1.0,
        "vision_orth_cone_energy": 0.95,
        "vision_orth_max_cone_ratio": 0.50,
        "label_smoothing": 0.1,
        "ema_decay": 0.99,
        "ema_start_ratio": 0.5,
        "cov_mode": "fisher",
        "fisher_temperature": 15.0,
        "hard_core_energy": 0.90,
        "hard_core_damping": 0.99,
        "max_hard_core_ratio": 0.45,
        "use_visual_prototypes": True,
        "proto_eval_alpha": 0.5,
        "eval_zero_shot": True,
        "epochs_per_task": 2,
        "batch_size": 16,
        "eval_batch_size": 16,
        "num_workers": 0,
        "lr": 1e-3,
        "pretrained_energy_vision": 0.85,
        "pretrained_energy_text": 0.20,
        "time_scaling": "sqrt",
        "seed": 7,
        "eigh_device": "cpu",
    }

    seed_everything(7)
    model = _build()
    trainer = CLIPContinualTrainer(
        model=model,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="pp_e2e"),
        processor=processor,
    )
    # 8 Vision Attn + 1 Vision MLP fc1 + 8 Text Attn = 17 adapters
    assert len(trainer.adapter_layers) == 17
    assert trainer._teacher_v0 is not None and trainer._teacher_prev is not None

    # Verify orthogonal cone gradient property: L_orth-KD has EXACT 0 gradient inside span(Q_t)
    Q_t = trainer._build_task_semantic_cone(tasks[0])
    assert Q_t is not None and Q_t.shape[0] == 32
    v_test = F.normalize(torch.randn(8, 32), dim=-1).requires_grad_(True)
    v_ref = F.normalize(torch.randn(8, 32), dim=-1)
    diff = v_test - v_ref
    diff_orth = diff - (diff @ Q_t) @ Q_t.T
    torch.sum(diff_orth * diff_orth, dim=-1).mean().backward()
    assert (v_test.grad @ Q_t).abs().max().item() < 1e-5

    out = trainer.run(auto_resume=False)
    assert all(entry["vision_orth_loss"] > 0.0 for entry in out["task_logs"])
    assert out["task_logs"][1]["mean_hard_core"] >= 1.0
    expected_names = {t.name for t in tasks}
    assert set(trainer._visual_prototypes.keys()) == expected_names

    # Auto-resume restores visual_prototypes and registry hard_core settings cleanly
    seed_everything(7)
    model2 = _build()
    trainer2 = CLIPContinualTrainer(
        model=model2,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="pp_e2e_resume"),
        processor=processor,
    )
    out2 = trainer2.run(auto_resume=True)
    assert out2["zero_shot_scores"] == out["zero_shot_scores"]
    assert set(trainer2._visual_prototypes.keys()) == expected_names
    assert trainer2.registry.hard_core_energy == pytest.approx(0.90)


def test_centered_semantic_cone_and_step_adaptive_ema(tmp_path: Path):
    """Verify SNS-QuanTA++ v2.1 fixes:
    1. Centered SVD `_build_task_semantic_cone` preserves ALL inter-class discriminative directions
       even when shared prompt prefixes give >0.92 pairwise cosine similarity (like Aircraft/DTD).
    2. `_compute_adaptive_ema_decay` prevents short-task lag (Flowers 320 steps, DTD 590 steps)
       so initial Epoch-7 weight decays to <1% before post-task merge."""
    torch.manual_seed(0)
    D, C_t, K_disc = 64, 24, 10
    # Construct fine-grained prototypes: strong shared prefix mean (norm 3.0) + 10 discriminative axes (norm ~0.6)
    Q_true, _ = torch.linalg.qr(torch.randn(D, K_disc + 1))
    mean_dir = Q_true[:, :1]  # (D, 1)
    disc_dirs = Q_true[:, 1:]  # (D, 10)
    coeffs = torch.randn(C_t, K_disc)
    coeffs = coeffs - coeffs.mean(dim=0, keepdim=True)
    raw = 3.0 * mean_dir.T + 0.25 * (coeffs @ disc_dirs.T)
    E_fine = F.normalize(raw, dim=-1)  # pairwise cosine > 0.92!

    # Confirm uncentered SVD at 0.95 would fail catastrophically (k <= 2)
    _, s_unc, _ = torch.linalg.svd(E_fine.T, full_matrices=False)
    k_unc = int((torch.cumsum(s_unc.pow(2), 0) / s_unc.pow(2).sum() < 0.95).sum().item()) + 1
    assert k_unc <= 2, f"Expected uncentered SVD to collapse on shared-prefix prompts, got k_unc={k_unc}"

    # Build minimal trainer shell with Centered SVD cone
    hw = detect_hardware("fp32")
    model = SyntheticDualEncoder(hidden_dim=D, num_layers=1, image_size=16).to(hw.torch_device)
    inject_adapters(model, method="sns_quanta", target_modules=["q_proj"], prefix_filter="vision_model", per_dim_features=[4, 4, 2, 2], r_null=16)
    task = MTILTaskData(
        name="FineGrained",
        train_dataset=SyntheticMTILDataset(num_samples=8, num_classes=C_t, image_size=16, seed=0),
        test_dataset=SyntheticMTILDataset(num_samples=8, num_classes=C_t, image_size=16, seed=1),
        class_names=[f"c{i}" for i in range(C_t)],
        templates=["{}"],
    )
    trainer = CLIPContinualTrainer(
        model=model,
        tasks=[task],
        hw=hw,
        config={
            "method": "sns_quanta",
            "vision_orth_gamma": 0.5,
            "vision_orth_cone_energy": 0.99,
            "vision_orth_max_cone_ratio": 0.65,
            "seed": 0,
        },
        logger=ExperimentLogger(str(tmp_path / "cone"), experiment_name="cone"),
        text_encoder_fn=lambda _t, dev: E_fine.to(dev),
    )
    Q_t = trainer._build_task_semantic_cone(task)
    assert Q_t is not None
    # Must retain mean + all 10 inter-class discriminative directions!
    assert Q_t.shape == (D, K_disc + 1)
    assert (Q_t.T @ Q_t - torch.eye(K_disc + 1)).abs().max().item() < 1e-5
    # Residual of EVERY fine-grained class prototype outside span(Q_t) must be ~0!
    proj_E = (E_fine @ Q_t) @ Q_t.T
    assert (E_fine - proj_E).norm(dim=-1).max().item() < 1e-4

    # Verify Step-Adaptive EMA decay across Flowers (96 EMA steps), DTD (177), Aircraft (315), CIFAR100 (2346)
    for ema_steps in (96, 177, 315):
        d = CLIPContinualTrainer._compute_adaptive_ema_decay(0.99, ema_steps)
        assert d < 0.99
        assert (d ** ema_steps) < 0.01, f"Stale initial weight too large ({d**ema_steps:.4f}) for {ema_steps} steps"
    assert CLIPContinualTrainer._compute_adaptive_ema_decay(0.99, 2346) == pytest.approx(0.99)


def test_centered_cone_dependent_mean_online_teacher_and_historical_text_anchor_e2e(tmp_path: Path):
    """Verify SNS-QuanTA++ v2.2 CLIP fixes:
    1. Centered cone handles linearly dependent mean mu_t in span(U_c) WITHOUT dropping independent columns.
    2. Strictly online Task-0 text teacher does not peek at future task labels before their turn.
    3. Historical seen-class text prototype anchoring activates for t >= 2 and persists across Auto-Resume.
    4. `cov_mode='causal_mask'` ablation baseline runs cleanly end-to-end."""
    torch.manual_seed(13)
    D, K_disc = 32, 6
    Q_true, _ = torch.linalg.qr(torch.randn(D, K_disc))
    # Construct E_dep where mean mu_t lies STRICTLY inside span(Q_true[:, :2]) (linearly dependent!)
    mu_in_span = F.normalize(Q_true[:, 0] + Q_true[:, 1], dim=0)
    # Build centered variations spanning ALL K_disc directions including Q_true[:, 2:]
    deltas = torch.cat([Q_true.T, -Q_true.T], dim=0) * 0.25  # (12, D), zero-mean, spans all 6 cols!
    E_dep = mu_in_span.unsqueeze(0) + deltas

    hw = detect_hardware("fp32")
    model_cone = SyntheticDualEncoder(hidden_dim=D, num_layers=1, image_size=16).to(hw.torch_device)
    inject_adapters(model_cone, method="sns_quanta", target_modules=["q_proj"], prefix_filter="vision_model", per_dim_features=[4, 2, 2, 2], r_null=16)
    task_dep = MTILTaskData(
        name="DepMean",
        train_dataset=SyntheticMTILDataset(num_samples=8, num_classes=12, image_size=16, seed=0),
        test_dataset=SyntheticMTILDataset(num_samples=8, num_classes=12, image_size=16, seed=1),
        class_names=[f"c{i}" for i in range(12)],
        templates=["{}"],
    )
    tr_cone = CLIPContinualTrainer(
        model=model_cone,
        tasks=[task_dep],
        hw=hw,
        config={
            "method": "sns_quanta",
            "vision_orth_gamma": 0.5,
            "vision_orth_cone_energy": 0.99,
            "vision_orth_max_cone_ratio": 0.65,
            "seed": 0,
        },
        logger=ExperimentLogger(str(tmp_path / "dep_cone"), experiment_name="dep_cone"),
        text_encoder_fn=lambda _t, dev: E_dep.to(dev),
    )
    # Must NOT have peeked at task_dep during __init__
    assert len(tr_cone._pretrained_mean_text_protos) == 0
    Q_t = tr_cone._build_task_semantic_cone(task_dep)
    assert Q_t is not None
    # Exact rank is K_disc (no extra zero column, and NONE of Q_true[:, 2:] dropped!)
    assert Q_t.shape == (D, K_disc)
    assert (Q_t.T @ Q_t - torch.eye(K_disc)).abs().max().item() < 1e-5
    assert (E_dep - (E_dep @ Q_t) @ Q_t.T).norm(dim=-1).max().item() < 1e-4

    # 2-task CLIP E2E with historical text anchoring + adaptive damping + causal_mask + Auto-Resume
    tasks = _make_two_clip_tasks(seed=19)
    processor = _MockCLIPProcessor()
    run_dir = tmp_path / "v22_hist_txt"

    def _build_dual():
        m = _SyntheticDualVisionTextCLIP(vis_dim=32, txt_dim=32).to(hw.torch_device)
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            prefix_filter="vision_model",
            per_dim_features=[4, 2, 2, 2],
            alpha=0.5,
            r_null=32,
            damping_lambda=1.2,
            init_mode="orthogonal",
            share_qkv_covariance=False,
            freeze_base=True,
        )
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "v_proj"],
            prefix_filter="text_model",
            per_dim_features=[4, 2, 2, 2],
            alpha=0.25,
            r_null=32,
            damping_lambda=1.2,
            init_mode="orthogonal",
            share_qkv_covariance=False,
            freeze_base=False,
        )
        return m

    cfg = {
        "method": "sns_quanta",
        "anchor_mu": 0.015,
        "text_anchor_gamma": 0.05,
        "historical_text_anchor_gamma": 0.25,
        "historical_text_max_classes": 2,
        "vision_orth_gamma": 0.5,
        "vision_orth_prev_gamma": 0.25,
        "cov_mode": "causal_mask",
        "hard_core_energy": 0.65,
        "hard_core_damping": 0.95,
        "max_hard_core_ratio": 0.25,
        "adaptive_damping": True,
        "open_ratio": 0.75,
        "open_gain_threshold": 0.50,
        "pretrained_energy_vision": 0.50,
        "pretrained_energy_text": 0.20,
        "time_scaling": "sqrt",
        "epochs_per_task": 2,
        "batch_size": 16,
        "eval_batch_size": 16,
        "num_workers": 0,
        "lr": 1e-3,
        "seed": 19,
        "eigh_device": "cpu",
    }
    seed_everything(19)
    m1 = _build_dual()
    tr1 = CLIPContinualTrainer(
        model=m1,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="v22_hist"),
        processor=processor,
    )
    # Zero future peeking before run()
    assert len(tr1._pretrained_text_anchors) == 0
    assert len(tr1._pretrained_mean_text_protos) == 0
    assert len(tr1._seen_text_anchors) == 0
    # Per-layer Q/K/V covariance groups (no sharing)
    assert len(tr1.registry.groups) == len(tr1.cov_layers)

    out = tr1.run(auto_resume=False)
    # Task 1 has no historical tasks -> hist_text_anchor_loss == 0; Task 2 anchors Task 1 -> > 0!
    assert out["task_logs"][0]["hist_text_anchor_loss"] == pytest.approx(0.0, abs=1e-7)
    assert out["task_logs"][1]["hist_text_anchor_loss"] > 0.0
    assert out["task_logs"][1]["mean_open_fraction"] >= 0.70
    assert set(tr1._seen_text_anchors.keys()) == {t.name for t in tasks}

    # Auto-resume restores seen_text_anchors & adaptive_damping cleanly
    m2 = _build_dual()
    tr2 = CLIPContinualTrainer(
        model=m2,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="v22_hist_resume"),
        processor=processor,
    )
    out2 = tr2.run(auto_resume=True)
    assert out2["acc_matrix"] == out["acc_matrix"]
    assert set(tr2._seen_text_anchors.keys()) == {t.name for t in tasks}
    assert tr2.registry.adaptive_damping is True


def test_llava_sns_quanta_pp_v22_parity_e2e(tmp_path: Path):
    """Verify LLaVA SNS-QuanTA++ v2.2 parity: orthogonal gates, adaptive damping + hard-core,
    W_p pretrained subspace, answer-loss GSW/Fisher covariance, Step-Adaptive Gate EMA, and Auto-Resume."""
    hw = detect_hardware("fp32")
    tasks = [
        MLLMTaskSpec(
            name=f"MLLM_V22_{i + 1}",
            train_dataset=SyntheticMLLMDataset(num_samples=24, vocab_size=64, seq_len=12, visual_tokens=4, seed=42, task_id=i),
            eval_dataset=SyntheticMLLMDataset(num_samples=12, vocab_size=64, seq_len=12, visual_tokens=4, seed=99, task_id=i),
            metric_type="accuracy",
        )
        for i in range(2)
    ]
    run_dir = tmp_path / "llava_v22_parity"
    cfg = {
        "method": "sns_quanta",
        "anchor_mu": 5e-4,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "ema_decay": 0.99,
        "ema_start_ratio": 0.5,
        "cov_mode": "fisher",
        "hard_core_energy": 0.65,
        "hard_core_damping": 0.95,
        "max_hard_core_ratio": 0.25,
        "adaptive_damping": True,
        "open_ratio": 0.75,
        "open_gain_threshold": 0.50,
        "pretrained_energy": 0.20,
        "epochs_per_task": 2,
        "micro_batch_size": 4,
        "grad_accum_steps": 1,
        "eval_batch_size": 4,
        "num_workers": 0,
        "cov_max_samples": 16,
        "eval_mode": "teacher_forcing",
        "eigh_device": "cpu",
        "seed": 42,
    }

    def _build_llava():
        m = SyntheticLLaVAModel(vocab_size=64, hidden_dim=64, visual_tokens=4, num_layers=2)
        inject_adapters(
            m,
            method="sns_quanta",
            target_modules=["q_proj", "v_proj"],
            prefix_filter="language_model",
            per_dim_features=[4, 4, 2, 2],
            alpha=1.0,
            alpha_schedule="shallow_to_deep",
            alpha_min_ratio=0.2,
            depth_global_indexing=True,
            init_mode="orthogonal",
            r_null=64,
            damping_lambda=1.5,
            share_qkv_covariance=False,
        )
        return m

    seed_everything(42)
    model = _build_llava()
    trainer = LLaVAContinualTrainer(
        model=model,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="llava_v22"),
        train_collator=_synthetic_collate,
        eval_collator=_synthetic_collate,
    )
    assert trainer.registry is not None
    assert trainer.registry.has_pretrained_subspaces is True
    assert trainer.registry.adaptive_damping is True
    assert len(trainer.registry.groups) == 4  # Separate Q and V across 2 blocks

    out = trainer.run(auto_resume=False)
    assert len(out["task_logs"]) == 2
    assert out["task_logs"][1]["mean_hard_core"] >= 1.0
    assert out["task_logs"][1]["mean_open_fraction"] >= 0.70

    # Auto-resume restores full v2.2 state cleanly
    model2 = _build_llava()
    trainer2 = LLaVAContinualTrainer(
        model=model2,
        tasks=tasks,
        hw=hw,
        config=cfg,
        logger=ExperimentLogger(str(run_dir), experiment_name="llava_v22_resume"),
        train_collator=_synthetic_collate,
        eval_collator=_synthetic_collate,
    )
    out2 = trainer2.run(auto_resume=True)
    assert out2["acc_matrix"] == out["acc_matrix"]
    assert trainer2.registry.adaptive_damping is True
    assert trainer2.registry.has_pretrained_subspaces is True
