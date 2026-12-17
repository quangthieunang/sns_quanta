"""
Rigorous mathematical unit tests verifying every theorem and acceptance criterion
in SNS_QuanTA_Proposal.md (Section 4.2 & Stage 1 Acceptance Criteria):

1. Exact QuanTA parameter counts & einsum forward/materialization equivalence
2. Dual-Path Auto-Dispatch forward & gradient exact equivalence
3. Zero-shock pre-merged initialization: ||y_SNS - y_orig||_inf < 1e-5
4. Lossless post-task merging: ||y_merged - y_unmerged||_inf < 1e-4
5. FP32 CPU master stability vs naive BF16 drift over 11 sequential tasks
6. Theorem 1: Exact Forward-Level Orthogonality after 100 AdamW steps + Tikhonov optimality
7. Theorem 2: High-Rank plasticity in the complement subspace (rank >= d - r)
8. Theorem 3: Scale-invariance of trace-normalized covariance + pad-token exclusion via attention_mask
9. Exact equivalence of DecomposedMultiheadAttention vs nn.MultiheadAttention (< 1e-6)
10. Exact Continual Learning metrics & valid Kaggle notebook schemas
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.covariance import (
    CovarianceCollector,
    FisherCovarianceCollector,
    SharedCovarianceRegistry,
    build_llava_expanded_attention_mask,
)
from src.core.injector import (
    DecomposedMultiheadAttention,
    LoRALinear,
    inject_adapters,
)
from src.core.quanta_einsum import QuantaEinsumEngine, compute_quanta_param_count
from src.core.sns_quanta_layer import SNSQuanTALinear
from src.engine.metrics import compute_cl_metrics, compute_effective_rank, compute_text_generation_metrics


def test_quanta_param_counts_match_proposal():
    """Verify exact parameter counts from Proposal Section 5.2."""
    # CLIP ViT-B/16: d=768, factorization [8, 6, 4, 4] -> 5,760 params/layer (0.13824M across 24 layers)
    assert compute_quanta_param_count([8, 6, 4, 4]) == 5_760
    assert compute_quanta_param_count([8, 6, 4, 4]) * 24 == 138_240

    # LLaVA-1.5-7B: d=4096, factorization [16, 8, 8, 4] -> 43,008 params/layer (2.752512M across 64 layers)
    assert compute_quanta_param_count([16, 8, 8, 4]) == 43_008
    assert compute_quanta_param_count([16, 8, 8, 4]) * 64 == 2_752_512


def test_einsum_forward_matches_materialized_matrix_and_fallback():
    """Verify opt_einsum contraction, sequential fallback, and F.linear(x, W_mat) agree to < 1e-5."""
    torch.manual_seed(0)
    per_dim = [4, 4, 2, 2]  # d = 64
    engine = QuantaEinsumEngine(per_dim)
    tensors = [torch.randn(shape, dtype=torch.float32) * 0.3 for shape in engine.tensor_shapes]
    x = torch.randn(19, 64, dtype=torch.float32)
    x_reshaped = x.reshape(19, *per_dim)

    y_opt = engine.contract_input(x_reshaped, tensors, use_opt_einsum=True).reshape(19, 64)
    y_seq = engine.contract_input(x_reshaped, tensors, use_opt_einsum=False).reshape(19, 64)
    w_opt = engine.materialize_matrix(tensors, use_opt_einsum=True)
    w_seq = engine.materialize_matrix(tensors, use_opt_einsum=False)
    y_mat = F.linear(x, w_opt)

    assert (y_opt - y_seq).abs().max().item() < 1e-5
    assert (w_opt - w_seq).abs().max().item() < 1e-5
    assert (y_opt - y_mat).abs().max().item() < 1e-5


def test_dual_path_auto_dispatch_matches_outputs_and_gradients():
    """Verify Path A (opt_einsum) and Path B (materialize-then-GEMM) match in forward and backward."""
    torch.manual_seed(7)
    base = nn.Linear(64, 64)
    layer_a = SNSQuanTALinear.from_linear(base, per_dim_features=[4, 4, 2, 2], materialize_threshold=10000)
    layer_b = SNSQuanTALinear.from_linear(base, per_dim_features=[4, 4, 2, 2], materialize_threshold=1)

    torch.manual_seed(123)
    layer_a.prepare_for_task(None, None)
    torch.manual_seed(123)
    layer_b.prepare_for_task(None, None)

    # Perturb trainable tensors identically so delta != 0
    with torch.no_grad():
        for k in layer_a.quanta_weights:
            noise = torch.randn_like(layer_a.quanta_weights[k]) * 0.05
            layer_a.quanta_weights[k].add_(noise)
            layer_b.quanta_weights[k].add_(noise)

    x = torch.randn(8, 5, 64)
    ya = layer_a(x)
    yb = layer_b(x)
    assert (ya - yb).abs().max().item() < 1e-5

    ya.pow(2).mean().backward()
    yb.pow(2).mean().backward()
    for k in layer_a.quanta_weights:
        ga = layer_a.quanta_weights[k].grad
        gb = layer_b.quanta_weights[k].grad
        assert (ga - gb).abs().max().item() < 1e-5


def test_zero_shock_initialization_task1_and_task2():
    """Stage 1 Criterion 1: ||y_SNS - y_orig||_inf < 1e-5 at initialization for Task 1 and Task t>=2."""
    torch.manual_seed(42)
    base = nn.Linear(64, 64)
    x = torch.randn(12, 7, 64)
    y_orig = base(x).detach()

    sns = SNSQuanTALinear.from_linear(base, per_dim_features=[4, 4, 2, 2], alpha=1.25)

    # Task 1 (P_0 = I)
    sns.prepare_for_task(None, None)
    y_t1 = sns(x).detach()
    assert (y_t1 - y_orig).abs().max().item() < 1e-5
    assert sns.tensor_anchor_loss().item() == pytest.approx(0.0, abs=1e-7)
    sns.merge_after_task(None, None)

    # Task 2 with non-trivial spectral soft projector (U_r, d_r)
    q, _ = torch.linalg.qr(torch.randn(64, 16))
    d_r = torch.linspace(0.95, 0.2, 16)
    sns.prepare_for_task(q, d_r)
    y_t2 = sns(x).detach()
    assert (y_t2 - y_orig).abs().max().item() < 1e-5
    assert sns.tensor_anchor_loss().item() == pytest.approx(0.0, abs=1e-7)


def test_lossless_post_task_merging():
    """Stage 1 Criterion 2: ||y_merged - y_unmerged||_inf < 1e-4 after training and merging."""
    torch.manual_seed(99)
    base = nn.Linear(64, 64)
    sns = SNSQuanTALinear.from_linear(base, per_dim_features=[4, 4, 2, 2], alpha=1.0)

    q, _ = torch.linalg.qr(torch.randn(64, 16))
    d_r = torch.linspace(0.9, 0.3, 16)
    sns.prepare_for_task(q, d_r)

    opt = torch.optim.AdamW(sns.quanta_weights.parameters(), lr=1e-2, weight_decay=0.0)
    x_train = torch.randn(16, 64)
    y_target = torch.randn(16, 64)
    for _ in range(15):
        opt.zero_grad()
        loss = F.mse_loss(sns(x_train), y_target) + 0.01 * sns.tensor_anchor_loss()
        loss.backward()
        opt.step()

    x_eval = torch.randn(24, 5, 64)
    with torch.no_grad():
        y_unmerged = sns(x_eval).clone()
        sns.merge_after_task(q, d_r)
        assert sns.is_merged is True
        assert sns.U_r is None and sns.d_r is None
        y_merged = sns(x_eval).clone()

    assert (y_merged - y_unmerged).abs().max().item() < 1e-4


def test_theorem1_exact_forward_orthogonality_after_100_adamw_steps_and_tikhonov():
    """
    Theorem 1 & Stage 1 Criterion 3:
    After 100 AdamW steps (with momentum, adaptive scaling, and even non-zero WD!),
    verify exact spectral attenuation along every eigenvector u_i:
        ||Delta_W u_i||_2 / ||Delta_T u_i||_2 == lambda / (sigma_i + lambda)
    Verify exact Tikhonov optimality: Delta_W (C_r + lambda I) == lambda Delta_T.
    Verify hard projection gives exact zero leakage (< 1e-6).
    """
    torch.manual_seed(2026)
    d_in, r = 64, 16
    lam = 0.75

    # Construct synthetic cumulative covariance with realistic rapid spectral decay
    q, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    evals_true = torch.cat([torch.linspace(20.0, 1.0, r), torch.linspace(0.05, 0.001, d_in - r)])
    c_cum = q @ torch.diag(evals_true) @ q.T

    sns = SNSQuanTALinear(d_in, d_in, per_dim_features=[4, 4, 2, 2], alpha=1.0, r_null=r, damping_lambda=lam)
    reg = SharedCovarianceRegistry(projection_mode="soft", trace_normalize=False)
    reg.register_layers({"layer": sns})
    reg._c_cum["layer"].copy_(c_cum)

    U_r, d_r, diag = reg.compute_projector("layer", r_null=r, damping_lambda=lam, task_idx=2)
    sigma_r = torch.tensor(diag["eigenvalues_top16"], dtype=torch.float32)

    sns.prepare_for_task(U_r, d_r)
    # Deliberately enable AdamW momentum + non-zero weight decay to prove immunity to optimizer distortion!
    opt = torch.optim.AdamW(sns.quanta_weights.parameters(), lr=2e-2, betas=(0.9, 0.999), weight_decay=0.05)
    for _ in range(100):
        opt.zero_grad()
        x = torch.randn(16, d_in)
        target = torch.randn(16, d_in)
        loss = F.mse_loss(sns(x), target)
        loss.backward()
        opt.step()

    with torch.no_grad():
        delta_T = sns.alpha * (
            sns.materialize_operator_fp32_cpu(use_anchor=False)
            - sns.materialize_operator_fp32_cpu(use_anchor=True)
        )
        delta_W = sns.get_effective_delta_w(U_r, d_r)

        # Check exact attenuation ratio along every protected eigenvector u_i
        for i in range(r):
            u_i = U_r[:, i]
            expected_ratio = (lam / (sigma_r[i] + lam)).item()
            norm_dw = torch.norm(delta_W @ u_i).item()
            norm_dt = torch.norm(delta_T @ u_i).item()
            assert norm_dt > 1e-4
            assert abs((norm_dw / norm_dt) - expected_ratio) < 1e-5

        # Check Tikhonov first-order optimality: Delta_W (C_r + lam * I) == lam * Delta_T
        C_r = U_r @ torch.diag(sigma_r) @ U_r.T
        lhs = delta_W @ (C_r + lam * torch.eye(d_in))
        rhs = lam * delta_T
        rel_err = torch.norm(lhs - rhs) / torch.norm(rhs)
        assert rel_err.item() < 1e-5

    # Verify hard projection (lambda -> 0+) gives zero leakage
    sns.merge_after_task(U_r, d_r)
    reg_hard = SharedCovarianceRegistry(projection_mode="hard", trace_normalize=False)
    reg_hard.register_layers({"layer": sns})
    reg_hard._c_cum["layer"].copy_(c_cum)
    U_h, d_h, _ = reg_hard.compute_projector("layer", r_null=r, damping_lambda=0.0)
    sns.prepare_for_task(U_h, d_h)
    with torch.no_grad():
        for p in sns.quanta_weights.values():
            p.add_(torch.randn_like(p) * 0.2)
        dw_hard = sns.get_effective_delta_w(U_h, d_h)
        max_leak = torch.norm(dw_hard @ U_h, dim=0).max().item()
        assert max_leak < 1e-5


def test_theorem2_high_rank_plasticity_vs_lora():
    """Theorem 2: SNS-QuanTA achieves rank >= d - r (high erank), breaking LoRA's low-rank ceiling."""
    torch.manual_seed(11)
    d, r_null = 64, 16
    sns = SNSQuanTALinear(d, d, per_dim_features=[4, 4, 2, 2], r_null=r_null, damping_lambda=0.5)
    q, _ = torch.linalg.qr(torch.randn(d, r_null))
    d_hard = torch.ones(r_null)
    d_soft = torch.full((r_null,), 0.8)

    # Soft projection -> full rank d
    sns.prepare_for_task(q, d_soft)
    with torch.no_grad():
        for p in sns.quanta_weights.values():
            p.add_(torch.randn_like(p) * 0.1)
    dw_soft = sns.merge_after_task(q, d_soft)
    assert int(torch.linalg.matrix_rank(dw_soft).item()) == d
    erank_soft = compute_effective_rank(dw_soft)
    assert erank_soft > 25.0  # Far beyond LoRA r=4 or r=8

    # Hard projection -> rank == d - r_null
    sns.prepare_for_task(q, d_hard)
    with torch.no_grad():
        for p in sns.quanta_weights.values():
            p.add_(torch.randn_like(p) * 0.1)
    dw_hard = sns.merge_after_task(q, d_hard)
    assert int(torch.linalg.matrix_rank(dw_hard, tol=1e-4).item()) == d - r_null

    # Compare against LoRA r=4 ceiling
    lora = LoRALinear(d, d, r=4, lora_alpha=8.0)
    lora.prepare_for_task()
    with torch.no_grad():
        lora.lora_B.add_(torch.randn_like(lora.lora_B) * 0.1)
    dw_lora = lora.merge_after_task()
    assert compute_effective_rank(dw_lora) <= 4.01


def test_theorem3_scale_invariance_and_attention_mask_pad_exclusion():
    """
    Theorem 3 & Edge Case 3:
    1. Trace-normalized covariance is invariant to positive scaling x -> c * x, with tr(C_hat) == d_in.
    2. Padding tokens (mask == 0) even with extreme magnitudes (1e4) have ZERO effect on C^(t).
    3. LLaVA expanded_attention_mask accurately expands <image> into 576 valid tokens.
    """
    torch.manual_seed(5)
    d_in = 32
    layer = SNSQuanTALinear(d_in, d_in, per_dim_features=[4, 2, 2, 2], shared_input_group="blk0._qkv")

    # 1. Scale invariance check
    x_valid = torch.randn(4, 10, d_in)
    reg1 = SharedCovarianceRegistry(trace_normalize=True, eps=1e-8)
    reg1.register_layers({"q": layer})
    with CovarianceCollector(reg1, {"q": layer}) as col1:
        _ = layer(x_valid)
        stats1 = col1.finalize()

    reg2 = SharedCovarianceRegistry(trace_normalize=True, eps=1e-8)
    reg2.register_layers({"q": layer})
    with CovarianceCollector(reg2, {"q": layer}) as col2:
        _ = layer(x_valid * 17.5)
        stats2 = col2.finalize()

    c1 = reg1.get_c_cum("blk0._qkv")
    c2 = reg2.get_c_cum("blk0._qkv")
    assert abs(stats1["blk0._qkv"]["normalized_trace"] - d_in) < 1e-3
    assert abs(stats2["blk0._qkv"]["normalized_trace"] - d_in) < 1e-3
    assert (c1 - c2).abs().max().item() < 1e-4

    # 2. Adversarial padding exclusion check
    x_padded = torch.zeros(4, 15, d_in)
    x_padded[:, :10, :] = x_valid
    x_padded[:, 10:, :] = 1e4  # Massive garbage padding activations
    mask = torch.zeros(4, 15, dtype=torch.bool)
    mask[:, :10] = True

    reg_masked = SharedCovarianceRegistry(trace_normalize=True, eps=1e-8)
    reg_masked.register_layers({"q": layer})
    with CovarianceCollector(reg_masked, {"q": layer}) as col_m:
        col_m.set_current_mask(mask)
        _ = layer(x_padded)
        col_m.finalize()

    assert (reg_masked.get_c_cum("blk0._qkv") - c1).abs().max().item() < 1e-5

    # 3. LLaVA expanded_attention_mask check (1 image token -> 576 valid tokens)
    input_ids = torch.tensor([[1, 32000, 10, 11, 0, 0], [1, 32000, 10, 0, 0, 0]])
    attn_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]])
    exp_mask = build_llava_expanded_attention_mask(
        input_ids, attn_mask, image_token_index=32000, num_image_tokens=576
    )
    assert exp_mask.shape == (2, 6 - 1 + 576)
    assert int(exp_mask[0].sum().item()) == 576 + 3
    assert int(exp_mask[1].sum().item()) == 576 + 2
    assert not exp_mask[0, -1].item()
    assert not exp_mask[1, -3:].any().item()


def test_fp32_master_eliminates_bf16_sequential_drift():
    """Ablation 6 verification: FP32 CPU master avoids BF16 rounding drift over 11 sequential tasks."""
    torch.manual_seed(3)
    base = nn.Linear(64, 64, dtype=torch.bfloat16)
    layer_fp32 = SNSQuanTALinear.from_linear(base, per_dim_features=[4, 4, 2, 2], fp32_master=True)
    layer_bf16 = SNSQuanTALinear.from_linear(base, per_dim_features=[4, 4, 2, 2], fp32_master=False)

    w_ref = base.weight.detach().float().clone()
    for _ in range(11):
        # Zero update per task (T == S): ideal weight must remain W_0 exactly!
        layer_fp32.prepare_for_task(None, None)
        layer_fp32.merge_after_task(None, None)

        layer_bf16.prepare_for_task(None, None)
        layer_bf16.merge_after_task(None, None)

    err_fp32 = (layer_fp32._w_master_cpu - w_ref).abs().max().item()
    err_bf16 = (layer_bf16.weight.float() - w_ref).abs().max().item()
    assert err_fp32 < 1e-6
    assert err_fp32 <= err_bf16


def test_decomposed_multihead_attention_exact_equivalence():
    """Edge Case 1: DecomposedMultiheadAttention matches nn.MultiheadAttention within < 1e-6."""
    torch.manual_seed(21)
    for batch_first in (True, False):
        mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, dropout=0.0, batch_first=batch_first)
        mha.eval()
        decomp = DecomposedMultiheadAttention(mha)
        decomp.eval()

        x = torch.randn(3, 10, 64) if batch_first else torch.randn(10, 3, 64)
        attn_mask = torch.triu(torch.ones((10, 10), dtype=torch.bool), diagonal=1)
        key_pad = torch.tensor([[False] * 8 + [True, True], [False] * 10, [False] * 6 + [True] * 4])

        y_orig, _ = mha(x, x, x, attn_mask=attn_mask, key_padding_mask=key_pad, need_weights=False)
        y_dec, _ = decomp(x, x, x, attn_mask=attn_mask, key_padding_mask=key_pad, need_weights=False)
        assert (y_orig - y_dec).abs().max().item() < 1e-6


def test_cl_metrics_and_text_metrics_exact():
    """Verify exact Transfer, Average, PostAverage, Last, BWT, and VQA/F1 calculations."""
    # T = 3 accuracy matrix A[i][t]
    mat = [
        [80.0, 50.0, 40.0],
        [75.0, 90.0, 45.0],
        [70.0, 85.0, 95.0],
    ]
    m = compute_cl_metrics(mat)
    # Transfer_1 = 50, Transfer_2 = (40 + 45)/2 = 42.5 -> mean = 46.25
    assert m["Transfer"] == pytest.approx(46.25, abs=1e-6)
    # Last = (70 + 85 + 95) / 3 = 83.3333...
    assert m["Last"] == pytest.approx(250.0 / 3.0, abs=1e-6)
    # Average = mean of all 9 entries = 630 / 9 = 70.0
    assert m["Average"] == pytest.approx(70.0, abs=1e-6)
    # BWT = ((70 - 80) + (85 - 90)) / 2 = -7.5
    assert m["BWT"] == pytest.approx(-7.5, abs=1e-6)
    # Forgetting = ((80 - 70) + (90 - 85)) / 2 = 7.5
    assert m["Forgetting"] == pytest.approx(7.5, abs=1e-6)

    tm = compute_text_generation_metrics(
        predictions=["(A) Paris", "The answer is 42"],
        references=["A", "42"],
        metric_type="accuracy",
    )
    assert tm["accuracy"] == pytest.approx(100.0, abs=1e-6)


def test_kaggle_notebooks_are_valid_nbformat():
    """Ensure both Kaggle .ipynb notebooks pass nbformat schema validation."""
    nb_dir = ROOT_DIR / "notebooks"
    for nb_name in ("kaggle_clip_mtil.ipynb", "kaggle_llava_mcl.ipynb"):
        nb_path = nb_dir / nb_name
        assert nb_path.is_file()
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        nbformat.validate(nb)
        assert len(nb.cells) >= 4


def test_covariance_collector_resists_amp_overflow_and_fails_on_empty():
    """
    Regression test for deep CLIP ViT FP16 autocast Gram overflow:
    - Large activation sums (N * x^2 > 65504) must accumulate cleanly in strict FP32
      even when called inside an active torch.amp.autocast context.
    - Finalizing a group that received 0 valid tokens must raise RuntimeError rather
      than silently leaving C_cum == 0.
    """
    torch.manual_seed(99)
    model = nn.Sequential(nn.Linear(64, 64))
    layers = inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["0"],
        per_dim_features=[4, 4, 2, 2],
        r_null=16,
    )
    reg = SharedCovarianceRegistry(trace_normalize=True)
    reg.register_layers(layers)

    # 256 tokens with amplitude ~30 -> sum(x^2) ~ 230,400 >> FP16 max (65,504)
    x_large = torch.randn(256, 64, dtype=torch.float32) * 30.0
    amp_device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.float16 if amp_device == "cuda" else torch.bfloat16
    if amp_device == "cuda":
        model = model.cuda()
        x_large = x_large.cuda()

    with CovarianceCollector(reg, layers) as collector:
        with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
            _ = model(x_large)
        stats = collector.finalize()

    assert len(stats) == 1
    group = reg.groups[0]
    c_cum = reg.get_c_cum(group)
    assert torch.isfinite(c_cum).all()
    assert float(c_cum.trace().item()) == pytest.approx(64.0, rel=1e-4)

    # Empty collection must raise rather than silently skip
    reg_empty = SharedCovarianceRegistry(trace_normalize=True)
    reg_empty.register_layers(layers)
    with CovarianceCollector(reg_empty, layers) as collector_empty:
        with pytest.raises(RuntimeError, match="0 valid tokens"):
            collector_empty.finalize()


def test_orthogonal_quantum_gate_isometry_and_zero_shock():
    """Verify init_mode='orthogonal' gives exact orthogonal S (||S||_2 == 1) and zero-shock init."""
    torch.manual_seed(77)
    base = nn.Linear(64, 64)
    layer = SNSQuanTALinear.from_linear(
        base,
        per_dim_features=[4, 4, 2, 2],
        alpha=0.5,
        init_mode="orthogonal",
    )
    x = torch.randn(8, 5, 64)
    y_orig = base(x).detach()

    layer.prepare_for_task(None, None)
    S = layer.materialize_operator_fp32_cpu(use_anchor=True)
    eye = torch.eye(64, dtype=torch.float32)
    # Composed 6-gate quantum operator must be exactly orthogonal: S^T S = I, ||S||_2 = 1.0
    assert (S.T @ S - eye).abs().max().item() < 1e-5
    assert float(torch.linalg.matrix_norm(S, ord=2)) == pytest.approx(1.0, abs=1e-5)
    # Zero-shock forward equivalence
    assert (layer(x) - y_orig).abs().max().item() < 1e-5


def test_dual_subspace_tikhonov_exact_wp_invariance_and_tail_floor():
    """
    Verify SNS-QuanTA v2 Dual-Subspace Constrained Tikhonov Projector:
    1. Task 1 & Task 2 enforce Delta_W_t @ W_p == 0 to machine precision even after 20 AdamW steps.
    2. Satisfies exact Constrained Tikhonov variational optimality on W_p^perp.
    3. Tail-floor damping preserves exact forward/merge equivalence and removes truncation cliffs.
    """
    torch.manual_seed(101)
    model = nn.Module()
    model.vision_model = nn.Linear(64, 64)
    layers = inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["vision_model"],
        per_dim_features=[4, 4, 2, 2],
        alpha=0.5,
        r_null=64,
        damping_lambda=0.05,
        init_mode="orthogonal",
        merge_denoising_energy=0.95,
    )
    layer = layers["vision_model"]
    reg = SharedCovarianceRegistry(trace_normalize=True, projection_mode="soft", tail_floor_damping=True)
    reg.register_layers(layers)
    ranks = reg.init_pretrained_subspaces(layers, energy_ratio_vision=0.85)
    assert ranks["vision_model"] >= 1
    W_p = reg._pretrained_w_p["vision_model"]

    # Task 1: no past covariance yet -> projector must still strictly zero out W_p
    projs1, diag1 = reg.compute_all_layer_projectors(layers, task_idx=1)
    U1, d1, tail1 = projs1["vision_model"]
    assert diag1["vision_model"]["mode"] == "dual_subspace_task1"
    layer.prepare_for_task(U_r_cpu=U1, d_r_cpu=d1, d_tail=tail1)

    opt = torch.optim.AdamW(layer.quanta_weights.parameters(), lr=5e-3, weight_decay=0.0)
    x_t1 = torch.randn(32, 64)
    for _ in range(20):
        opt.zero_grad()
        loss = (layer(x_t1) - torch.randn_like(x_t1)).pow(2).mean()
        loss.backward()
        opt.step()

    delta_w1 = layer.merge_after_task(U_r_cpu=U1, d_r_cpu=d1, d_tail=tail1)
    # Even WITH Post-Task Spectral Denoising (0.95), Delta_W1 @ W_p must be identically 0!
    assert (delta_w1 @ W_p).abs().max().item() < 1e-5
    assert delta_w1.norm().item() > 1e-3

    # Collect Task 1 covariance and run Task 2 with partial r_null + tail_floor_damping=True
    with CovarianceCollector(reg, layers) as coll:
        _ = model.vision_model(x_t1)
        coll.finalize()

    layer.r_null = 16
    layer.merge_denoising_energy = 1.0  # Disable denoising to check exact forward/merge identity with d_tail > 0
    projs2, diag2 = reg.compute_all_layer_projectors(layers, task_idx=2)
    U2, d2, tail2 = projs2["vision_model"]
    assert diag2["vision_model"]["mode"] == "dual_subspace_tikhonov"
    assert tail2 > 0.0  # Tail-floor damping active!

    layer.prepare_for_task(U_r_cpu=U2, d_r_cpu=d2, d_tail=tail2)
    opt2 = torch.optim.AdamW(layer.quanta_weights.parameters(), lr=5e-3, weight_decay=0.0)
    x_t2 = torch.randn(32, 64)
    for _ in range(15):
        opt2.zero_grad()
        loss = (layer(x_t2) - torch.randn_like(x_t2)).pow(2).mean()
        loss.backward()
        opt2.step()

    y_before = layer(x_t2).detach()
    delta_w2 = layer.merge_after_task(U_r_cpu=U2, d_r_cpu=d2, d_tail=tail2)
    y_after = layer(x_t2).detach()
    assert (y_before - y_after).abs().max().item() < 1e-4
    assert (delta_w2 @ W_p).abs().max().item() < 1e-5


def test_mtil_dataset_alignment_clean_names_caltech_filter_concat_and_mnist_hflip():
    """Verify official MTIL/ZSCL/KeepLoRA dataset alignment fixes in mtil_datasets.py."""
    from torch.utils.data import ConcatDataset
    from torchvision import transforms as T
    from src.data.mtil_datasets import (
        RemappedSubset,
        SyntheticMTILDataset,
        _extract_labels,
        _filter_caltech101_classes,
        build_clip_transforms,
        build_representative_subset,
        clean_mtil_class_name,
    )

    # 1. EuroSAT natural-language class names (fixing CamelCase zero-shot bug)
    assert clean_mtil_class_name("EuroSAT", "HerbaceousVegetation") == "brushland or shrubland"
    assert clean_mtil_class_name("EuroSAT", "SeaLake") == "lake or sea"
    assert clean_mtil_class_name("EuroSAT", "AnnualCrop") == "annual crop land"

    # 2. SUN397 slash/prefix cleanup & Flowers trailing '?' cleanup
    assert clean_mtil_class_name("SUN397", "c/church/indoor") == "church indoor"
    assert clean_mtil_class_name("SUN397", "a/airport_terminal") == "airport terminal"
    assert clean_mtil_class_name("Flowers", "pink-yellow dahlia?") == "pink-yellow dahlia"

    # 3. Caltech101 excludes BACKGROUND_Google and duplicate Faces_easy + remaps labels contiguously
    raw_caltech = ["BACKGROUND_Google", "Faces", "Faces_easy", "Motorbikes", "airplanes"]
    cleaned, lmap = _filter_caltech101_classes(raw_caltech)
    assert cleaned == ["face", "motorbike", "airplane"]
    assert lmap == {1: 0, 3: 1, 4: 2}

    base = SyntheticMTILDataset(num_samples=25, num_classes=5, image_size=16, seed=0)
    keep_idx = [i for i, y in enumerate(base.targets) if y in lmap]
    remapped = RemappedSubset(base, keep_idx, lmap, transform=None)
    assert len(remapped) == 15
    assert set(_extract_labels(remapped)) == {0, 1, 2}
    _, y0 = remapped[0]
    assert y0 in {0, 1, 2}

    # 4. ConcatDataset label extraction & representative subsetting (for DTD / Flowers train+val)
    ds_a = SyntheticMTILDataset(num_samples=20, num_classes=4, image_size=16, seed=1)
    ds_b = SyntheticMTILDataset(num_samples=20, num_classes=4, image_size=16, seed=2)
    merged = ConcatDataset([ds_a, ds_b])
    assert len(_extract_labels(merged)) == 40
    sub = build_representative_subset(merged, max_samples=16, seed=42)
    assert len(sub) == 16

    # 5. MNIST disables RandomHorizontalFlip while natural datasets keep it
    tf_mnist = build_clip_transforms(image_size=224, is_train=True, allow_hflip=False)
    tf_nat = build_clip_transforms(image_size=224, is_train=True, allow_hflip=True)
    assert not any(isinstance(op, T.RandomHorizontalFlip) for op in tf_mnist.transforms)
    assert any(isinstance(op, T.RandomHorizontalFlip) for op in tf_nat.transforms)


def test_fused_weight_space_projection_matches_input_space_with_projector():
    """Verify fused weight-space projection (M >= materialize_threshold) matches input-space projection
    in forward output, input gradient dx, and all 6 gate gradients for both d_tail=0 and d_tail>0."""
    torch.manual_seed(17)
    d = 64
    base = nn.Linear(d, d)
    U_r, _ = torch.linalg.qr(torch.randn(d, 24))
    d_r = torch.cat([torch.ones(12), torch.linspace(0.9, 0.2, 12)])

    for d_tail in (0.0, 0.15):
        layer_in = SNSQuanTALinear.from_linear(
            base, per_dim_features=[4, 4, 2, 2], alpha=0.65, init_mode="orthogonal", materialize_threshold=10000
        )
        layer_fused = SNSQuanTALinear.from_linear(
            base, per_dim_features=[4, 4, 2, 2], alpha=0.65, init_mode="orthogonal", materialize_threshold=16
        )
        torch.manual_seed(77)
        layer_in.prepare_for_task(U_r, d_r, d_tail=d_tail)
        torch.manual_seed(77)
        layer_fused.prepare_for_task(U_r, d_r, d_tail=d_tail)

        # Zero-shock holds identically under fused path
        x_zero = torch.randn(4, 8, d)
        assert (layer_fused(x_zero) - base(x_zero)).abs().max().item() < 1e-5

        # Perturb gate tensors identically so delta != 0
        with torch.no_grad():
            for k in layer_in.quanta_weights:
                noise = torch.randn_like(layer_in.quanta_weights[k]) * 0.08
                layer_in.quanta_weights[k].add_(noise)
                layer_fused.quanta_weights[k].add_(noise)

        x1 = torch.randn(4, 8, d, requires_grad=True)  # M = 32 >= 16 triggers fused path
        x2 = x1.detach().clone().requires_grad_(True)
        g_out = torch.randn(4, 8, d)

        y1 = layer_in(x1)
        y2 = layer_fused(x2)
        assert (y1 - y2).abs().max().item() < 1e-5

        (y1 * g_out).sum().backward()
        (y2 * g_out).sum().backward()
        assert (x1.grad - x2.grad).abs().max().item() < 1e-5
        for k in layer_in.quanta_weights:
            ga = layer_in.quanta_weights[k].grad
            gb = layer_fused.quanta_weights[k].grad
            rel_err = (ga - gb).norm().item() / ga.norm().clamp_min(1e-8).item()
            assert rel_err < 1e-5

        # Lossless merge still matches fused forward output identically
        y_before = layer_fused(x_zero).detach()
        layer_fused.merge_after_task(U_r, d_r, d_tail=d_tail)
        y_after = layer_fused(x_zero).detach()
        assert (y_before - y_after).abs().max().item() < 1e-4


def test_dense_precomputed_projector_exact_equivalence_and_full_spectrum_leakage():
    """Verify dense 1-GEMM P_proj matches factored (U_r, d_r) 2-GEMM in forward, dx, gate grads, and merge,
    and verify Full-Spectrum Dual-Subspace Tikhonov strictly reduces energy_leakage_ratio vs truncation."""
    torch.manual_seed(2026)
    d = 64
    base = nn.Linear(d, d)
    U_r, _ = torch.linalg.qr(torch.randn(d, d))  # Full spectrum r == d
    d_r = torch.cat([torch.ones(20), torch.linspace(0.95, 0.05, d - 20)])

    for mat_thresh in (10000, 16):  # Path A (input-space) and Path B (fused weight-space)
        for d_tail in (0.0, 0.12):
            layer_factored = SNSQuanTALinear.from_linear(
                base,
                per_dim_features=[4, 4, 2, 2],
                alpha=0.5,
                init_mode="orthogonal",
                materialize_threshold=mat_thresh,
                dense_projector_max_dim=0,
            )
            layer_dense = SNSQuanTALinear.from_linear(
                base,
                per_dim_features=[4, 4, 2, 2],
                alpha=0.5,
                init_mode="orthogonal",
                materialize_threshold=mat_thresh,
                dense_projector_max_dim=1024,
            )
            torch.manual_seed(55)
            layer_factored.prepare_for_task(U_r, d_r, d_tail=d_tail)
            torch.manual_seed(55)
            layer_dense.prepare_for_task(U_r, d_r, d_tail=d_tail)
            assert layer_dense.P_proj is not None and layer_dense.U_r is None
            assert layer_factored.P_proj is None and layer_factored.U_r is not None

            # Zero-shock holds identically
            x0 = torch.randn(4, 8, d)
            assert (layer_dense(x0) - base(x0)).abs().max().item() < 1e-5

            with torch.no_grad():
                for k in layer_dense.quanta_weights:
                    delta = torch.randn_like(layer_dense.quanta_weights[k]) * 0.07
                    layer_factored.quanta_weights[k].add_(delta)
                    layer_dense.quanta_weights[k].add_(delta)

            x1 = torch.randn(4, 8, d, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            g_out = torch.randn(4, 8, d)
            y1 = layer_factored(x1)
            y2 = layer_dense(x2)
            assert (y1 - y2).abs().max().item() < 1e-5

            (y1 * g_out).sum().backward()
            (y2 * g_out).sum().backward()
            assert (x1.grad - x2.grad).abs().max().item() < 1e-5
            for k in layer_dense.quanta_weights:
                g1 = layer_factored.quanta_weights[k].grad
                g2 = layer_dense.quanta_weights[k].grad
                assert (g1 - g2).norm().item() / g1.norm().clamp_min(1e-8).item() < 1e-5

            # Lossless merge clears P_proj and matches unmerged output
            y_pre = layer_dense(x0).detach()
            dw_dense = layer_dense.merge_after_task()
            dw_fact = layer_factored.merge_after_task()
            assert layer_dense.P_proj is None and layer_dense.is_merged
            assert (dw_dense - dw_fact).abs().max().item() < 1e-5
            assert (layer_dense(x0).detach() - y_pre).abs().max().item() < 1e-4

    # Full-spectrum Dual-Subspace Tikhonov strictly cuts energy_leakage_ratio vs truncated r_null
    m = nn.Module()
    m.vision_model = nn.Linear(d, d)
    layers = inject_adapters(
        m,
        method="sns_quanta",
        target_modules=["vision_model"],
        per_dim_features=[4, 4, 2, 2],
        r_null=d,
        damping_lambda=0.45,
        init_mode="orthogonal",
    )
    reg = SharedCovarianceRegistry(trace_normalize=True, projection_mode="soft", time_scaling="sqrt")
    reg.register_layers(layers)
    reg.init_pretrained_subspaces(layers, energy_ratio_vision=0.50)
    with CovarianceCollector(reg, layers) as col:
        _ = m.vision_model(torch.randn(256, d))
        col.finalize()

    _, _, _, diag_trunc = reg.compute_layer_projector("vision_model", "vision_model", r_null=8, damping_lambda=0.45, task_idx=5)
    _, _, _, diag_full = reg.compute_layer_projector("vision_model", "vision_model", r_null=d, damping_lambda=0.45, task_idx=5)
    assert diag_full["full_spectrum"] is True
    assert diag_trunc["full_spectrum"] is False
    assert diag_full["energy_leakage_ratio"] < diag_trunc["energy_leakage_ratio"]


def test_block_aligned_alpha_min_layer_idx_and_vectorized_anchor_loss():
    """Verify block-aligned alpha_schedule, proj_alpha_scale, min_layer_idx filtering,
    and NaN-free vectorized compute_total_tensor_anchor_loss."""
    from src.core.injector import compute_total_tensor_anchor_loss

    class _MiniEncoder(nn.Module):
        def __init__(self, n_blocks: int = 4, dim: int = 32):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList()
            for _ in range(n_blocks):
                blk = nn.Module()
                attn = nn.Module()
                attn.q_proj = nn.Linear(dim, dim)
                attn.k_proj = nn.Linear(dim, dim)
                attn.v_proj = nn.Linear(dim, dim)
                attn.out_proj = nn.Linear(dim, dim)
                blk.self_attn = attn
                self.encoder.layers.append(blk)

    model = _MiniEncoder(n_blocks=4, dim=32)
    injected = inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        per_dim_features=[4, 2, 2, 2],
        alpha=0.50,
        alpha_schedule="shallow_to_deep",
        alpha_min_ratio=0.2,
        proj_alpha_scale={"v_proj": 0.85, "out_proj": 0.85},
        min_layer_idx=1,
        init_mode="orthogonal",
    )
    # Block 0 must be completely skipped & frozen; blocks 1, 2, 3 adapted (3 * 4 = 12 layers)
    assert len(injected) == 12
    assert not model.encoder.layers[0].self_attn.q_proj.weight.requires_grad
    assert not isinstance(model.encoder.layers[0].self_attn.q_proj, SNSQuanTALinear)

    # Inside block 1 (shallowest adapted block, frac=0.0): q_proj == k_proj == 0.2 * 0.50 = 0.10
    b1 = model.encoder.layers[1].self_attn
    assert b1.q_proj.alpha == pytest.approx(0.10, abs=1e-6)
    assert b1.k_proj.alpha == pytest.approx(0.10, abs=1e-6)
    assert b1.v_proj.alpha == pytest.approx(0.10 * 0.85, abs=1e-6)
    assert b1.out_proj.alpha == pytest.approx(0.10 * 0.85, abs=1e-6)

    # Inside block 3 (deepest adapted block, frac=1.0): q_proj == k_proj == 0.50
    b3 = model.encoder.layers[3].self_attn
    assert b3.q_proj.alpha == pytest.approx(0.50, abs=1e-6)
    assert b3.k_proj.alpha == pytest.approx(0.50, abs=1e-6)
    assert b3.v_proj.alpha == pytest.approx(0.50 * 0.85, abs=1e-6)
    assert b3.out_proj.alpha == pytest.approx(0.50 * 0.85, abs=1e-6)

    # Vectorized anchor loss: zero & NaN-free gradients at initialization (T == S)
    layer_list = list(injected.values())
    for lyr in layer_list:
        lyr.prepare_for_task(None, None)
    loss_init = compute_total_tensor_anchor_loss(model, mu=0.04, layers=layer_list)
    assert loss_init.item() == pytest.approx(0.0, abs=1e-7)
    loss_init.backward()
    for lyr in layer_list:
        for p in lyr.quanta_weights.values():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().max().item() == pytest.approx(0.0, abs=1e-7)
            p.grad = None

    # After perturbation, vectorized anchor loss matches per-layer sum identically
    with torch.no_grad():
        for lyr in layer_list:
            for p in lyr.quanta_weights.values():
                p.add_(torch.randn_like(p) * 0.05)
    loss_vec = compute_total_tensor_anchor_loss(model, mu=0.04, layers=layer_list)
    loss_ref = 0.04 * sum(lyr.tensor_anchor_loss() for lyr in layer_list)
    assert abs(loss_vec.item() - loss_ref.item()) < 1e-5
    loss_vec.backward()
    for lyr in layer_list:
        for p in lyr.quanta_weights.values():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm().item() > 0.0


def test_fisher_covariance_zeros_discarded_tokens_and_hybrid_hard_core():
    """Verify SNS-QuanTA++ Pillar 1:
    1. FisherCovarianceCollector assigns EXACT 0.0 weight to discarded tokens (mimicking CLIP ViT
       Block 11 where 196/197 spatial tokens are dropped and only token 0 [CLS] feeds the head).
    2. Hybrid Hard-Core / Soft-Tail enforces >= hard_core_damping on the compact causal core,
       respects max_hard_core_ratio cap, keeps non-causal tail open, and preserves W_p orthogonality."""
    torch.manual_seed(17)
    d = 64
    base = nn.Linear(d, d, bias=False)
    layer = SNSQuanTALinear.from_linear(
        base,
        per_dim_features=[4, 4, 2, 2],
        alpha=0.5,
        r_null=64,
        damping_lambda=2.0,
        init_mode="orthogonal",
    )
    head = nn.Linear(d, 5, bias=False)
    for p in head.parameters():
        p.requires_grad = False
    layers = {"vision_model.encoder.layers.11.self_attn.out_proj": layer}

    reg_fisher = SharedCovarianceRegistry(
        trace_normalize=True,
        projection_mode="soft",
        time_scaling="sqrt",
        hard_core_energy=0.90,
        hard_core_damping=0.99,
        max_hard_core_ratio=0.45,
    )
    reg_fisher.register_layers(layers)
    reg_fisher.init_pretrained_subspaces(layers, energy_ratio_vision=0.50)

    # Construct inputs where token 0 ([CLS]) lives strictly in a clean low-rank subspace
    # while tokens 1..15 are 100x-amplitude orthogonal garbage (discarded before head).
    B, L = 16, 16
    basis, _ = torch.linalg.qr(torch.randn(d, 8))
    cls_tok = torch.randn(B, 1, 4) @ basis[:, :4].T
    garbage_tok = 100.0 * (torch.randn(B, L - 1, 4) @ basis[:, 4:].T)
    x = torch.cat([cls_tok, garbage_tok], dim=1).detach().requires_grad_(True)
    labels = torch.randint(0, 5, (B,))

    with FisherCovarianceCollector(reg_fisher, layers) as collector:
        y = layer(x)
        # Only token 0 ([CLS]) passes to head — tokens 1..15 are literally discarded
        logits = head(y[:, 0, :])
        loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
        loss.backward()
        stats = collector.finalize()

    grp = reg_fisher.groups[0]
    assert stats[grp]["fisher_weighted"] == 1.0
    c_fish = reg_fisher.get_c_cum(grp)
    # Energy of C_fisher in the garbage subspace (basis[:, 4:]) MUST be ~0 (exact zero weight on discarded tokens)
    garbage_energy = float(torch.trace(basis[:, 4:].T @ c_fish @ basis[:, 4:]).item())
    cls_energy = float(torch.trace(basis[:, :4].T @ c_fish @ basis[:, :4]).item())
    assert cls_energy > 10.0
    assert garbage_energy < 1e-4 * cls_energy

    # Verify Hybrid Hard-Core / Soft-Tail projector diagnostics & safety cap
    lname = list(layers.keys())[0]
    U_uni, d_uni, d_tail, diag = reg_fisher.compute_layer_projector(
        lname, grp, r_null=64, damping_lambda=2.0, task_idx=2
    )
    assert diag["active"] is True
    assert diag["m_hard_core"] >= 1
    d_res = reg_fisher._pretrained_q_perp[lname].shape[1]
    assert diag["m_hard_core"] <= int(0.45 * d_res)
    p = diag["p_pretrained"]
    # Dominant causal core receives >= 0.99 damping, while non-causal tail stays wide open
    assert float(d_uni[p].item()) >= 0.99 - 1e-6
    assert float(d_uni[-1].item()) < 0.10
    assert diag["energy_leakage_ratio"] < 0.05
    # Exact W_p invariance still holds after random gate updates
    layer.prepare_for_task(U_uni, d_uni, d_tail=d_tail)
    with torch.no_grad():
        for k in layer.quanta_weights:
            layer.quanta_weights[k].add_(torch.randn_like(layer.quanta_weights[k]) * 0.05)
    dw = layer.get_effective_delta_w()
    w_p = reg_fisher._pretrained_w_p[lname]
    assert (dw @ w_p).abs().max().item() < 1e-5


def test_garrote_and_soft_svt_merge_denoising_and_global_depth_indexing():
    """Verify Garrote & Soft-SVT merge denoising on rectangular MLP fc1 (64->256) preserve exact W_p
    orthogonality, remove noise tails, and Garrote preserves signal singular values better than Soft-SVT;
    also verify depth_global_indexing=True fixes blk_min=0 on partial deep subsets."""
    torch.manual_seed(23)
    d_in, d_out = 64, 256
    base = nn.Linear(d_in, d_out, bias=True)
    _, _, Vh = torch.linalg.svd(base.weight.detach(), full_matrices=True)
    w_p = Vh[:24, :].T.contiguous()
    d_wp = torch.ones(24, dtype=torch.float32)

    # Create a controlled noisy update strictly in W_p^perp
    q_perp = Vh[24:, :].T.contiguous()
    U_rand, _ = torch.linalg.qr(torch.randn(d_out, 40))
    V_rand, _ = torch.linalg.qr(torch.randn(40, 40))
    sv = torch.cat([torch.linspace(5.0, 2.0, 6), torch.linspace(0.25, 0.02, 34)])
    delta_raw = (U_rand * sv) @ (q_perp @ V_rand).T  # exact delta_raw @ w_p == 0

    dw_garrote = SNSQuanTALinear._spectral_denoise_delta_w(delta_raw, energy_ratio=0.985, mode="garrote")
    dw_soft = SNSQuanTALinear._spectral_denoise_delta_w(delta_raw, energy_ratio=0.985, mode="soft_svt")

    # Both preserve exact W_p orthogonality
    assert (dw_garrote @ w_p).abs().max().item() < 1e-5
    assert (dw_soft @ w_p).abs().max().item() < 1e-5

    sv_g = torch.linalg.svdvals(dw_garrote)
    sv_s = torch.linalg.svdvals(dw_soft)
    # Tail removed (effective rank sharply reduced from 40)
    assert int((sv_g > 1e-5).sum().item()) <= 10
    # Garrote preserves strong top signal singular value much closer to 5.0 than Soft-SVT
    assert float(sv_g[0].item()) > float(sv_s[0].item())
    assert float(sv_g[0].item()) > 4.95

    # Verify rectangular fc1 layer merge end-to-end with Garrote denoising
    fc1_layer = SNSQuanTALinear.from_linear(
        base,
        per_dim_features=[4, 4, 4, 4],
        alpha=0.35,
        init_mode="orthogonal",
        merge_denoising_energy=0.90,
        merge_denoising_mode="garrote",
    )
    fc1_layer.prepare_for_task(w_p, d_wp)
    with torch.no_grad():
        for k in fc1_layer.quanta_weights:
            fc1_layer.quanta_weights[k].add_(torch.randn_like(fc1_layer.quanta_weights[k]) * 0.04)
    dw_merged = fc1_layer.merge_after_task(w_p, d_wp)
    assert dw_merged.shape == (d_out, d_in)
    assert (dw_merged @ w_p).abs().max().item() < 1e-5

    # Verify depth_global_indexing=True keeps true global depth for blocks 6..11 of a 12-block encoder
    class _TwelveBlockMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList()
            for _ in range(12):
                blk = nn.Module()
                blk.mlp = nn.Module()
                blk.mlp.fc1 = nn.Linear(32, 64)
                self.encoder.layers.append(blk)

    m12 = _TwelveBlockMLP()
    inj = inject_adapters(
        m12,
        method="sns_quanta",
        target_modules=["fc1"],
        per_dim_features=[4, 4, 2, 2],
        alpha=0.35,
        alpha_schedule="shallow_to_deep",
        alpha_min_ratio=0.2,
        min_layer_idx=6,
        depth_global_indexing=True,
        init_mode="orthogonal",
    )
    assert len(inj) == 6
    expected_b6 = 0.35 * (0.2 + 0.8 * (6.0 / 11.0))
    assert m12.encoder.layers[6].mlp.fc1.alpha == pytest.approx(expected_b6, abs=1e-6)
    assert m12.encoder.layers[11].mlp.fc1.alpha == pytest.approx(0.35, abs=1e-6)


def test_adaptive_spectral_damping_fixes_flat_spectrum_counterexample():
    """
    Verify SNS-QuanTA++ v2.2 Spectrum-Adaptive Openness-Guaranteed Damping against
    the flat-spectrum counterexample (sigma_i = t - 1 at t = 11, lambda_0 = 1.2, sqrt):
    - Fixed `sqrt` collapses pass-through gain to ~27.5% (< 50%) on ALL residual dims.
    - `adaptive_damping=True` (`open_ratio=0.75, open_gain_threshold=0.50`) strictly
      guarantees >= floor(0.75 * d_res) dims have gain a_i >= 0.50 while keeping Hard-Core
      damping >= 0.95 and exact W_p invariance (< 1e-5).
    """
    torch.manual_seed(123)
    d = 64
    model = nn.Module()
    model.vision_model = nn.Linear(d, d, bias=False)
    layers = inject_adapters(
        model,
        method="sns_quanta",
        target_modules=["vision_model"],
        per_dim_features=[4, 4, 2, 2],
        alpha=0.65,
        r_null=d,
        damping_lambda=1.2,
        init_mode="orthogonal",
    )
    layer = layers["vision_model"]

    # Flat spectrum at Task 11: C_cum = 10 * I (every eigenvalue sigma_i == 10.0)
    c_flat = 10.0 * torch.eye(d, dtype=torch.float32)

    reg_fixed = SharedCovarianceRegistry(
        trace_normalize=False,
        projection_mode="soft",
        time_scaling="sqrt",
        hard_core_energy=0.65,
        hard_core_damping=0.95,
        max_hard_core_ratio=0.25,
        adaptive_damping=False,
    )
    reg_fixed.register_layers(layers)
    reg_fixed.init_pretrained_subspaces(layers, energy_ratio_vision=0.50)
    reg_fixed._c_cum["vision_model"].copy_(c_flat)
    _, d_fix, _, diag_fix = reg_fixed.compute_layer_projector(
        "vision_model", "vision_model", r_null=d, damping_lambda=1.2, task_idx=11
    )
    # Fixed sqrt fails openness on flat spectrum: a_i = 1.2*sqrt(10)/(10 + 1.2*sqrt(10)) ~= 27.5%
    assert diag_fix["free_dims_open"] == 0
    assert diag_fix["open_fraction"] == 0.0

    reg_adapt = SharedCovarianceRegistry(
        trace_normalize=False,
        projection_mode="soft",
        time_scaling="sqrt",
        hard_core_energy=0.65,
        hard_core_damping=0.95,
        max_hard_core_ratio=0.25,
        adaptive_damping=True,
        open_ratio=0.75,
        open_gain_threshold=0.50,
    )
    reg_adapt.register_layers(layers)
    reg_adapt.init_pretrained_subspaces(layers, energy_ratio_vision=0.50)
    reg_adapt._c_cum["vision_model"].copy_(c_flat)
    U_ad, d_ad, tail_ad, diag_ad = reg_adapt.compute_layer_projector(
        "vision_model", "vision_model", r_null=d, damping_lambda=1.2, task_idx=11
    )
    p = diag_ad["p_pretrained"]
    d_res = d - p
    k_open = int(0.75 * d_res)
    gains_res = 1.0 - d_ad[p:]
    assert int((gains_res >= 0.50 - 1e-6).sum().item()) >= k_open
    assert diag_ad["free_dims_open"] >= k_open
    assert diag_ad["open_fraction"] >= float(k_open) / float(d_res) - 1e-6
    # Hard-Core still stays tightly locked (>= 0.95) on top non-open dimensions
    assert diag_ad["m_hard_core"] >= 1
    assert diag_ad["m_hard_core"] <= d_res - k_open
    assert float(d_ad[p].item()) >= 0.95 - 1e-6

    # Exact W_p invariance still holds under adaptive projector
    layer.prepare_for_task(U_ad, d_ad, d_tail=tail_ad)
    with torch.no_grad():
        for k in layer.quanta_weights:
            layer.quanta_weights[k].add_(torch.randn_like(layer.quanta_weights[k]) * 0.05)
    dw = layer.get_effective_delta_w()
    w_p = reg_adapt._pretrained_w_p["vision_model"]
    assert (dw @ w_p).abs().max().item() < 1e-5

    # State dict round-trip preserves adaptive_damping settings
    sd = reg_adapt.state_dict()
    reg_restored = SharedCovarianceRegistry()
    reg_restored.load_state_dict(sd)
    assert reg_restored.adaptive_damping is True
    assert reg_restored.open_ratio == pytest.approx(0.75)
    assert reg_restored.open_gain_threshold == pytest.approx(0.50)


def test_gsw_covariance_separate_qkv_exact_online_scale_causal_mask_and_zero_grad_fallback():
    """
    Verify all SNS-QuanTA++ v2.2 FisherCovarianceCollector fixes:
    1. Separate per-layer Q/K/V GSW covariance isolates token-0 [CLS] sensitivity on q_proj
       while preserving full attended patch sensitivity on k_proj/v_proj.
    2. Exact online max-scale rescaling matches ground-truth global sum(w_n x_n x_n^T)/sum(w_n)
       across batches with 10,000x gradient scale jumps AND across shared Q/K/V without dilution.
    3. Cauchy-Schwarz upper bound holds: sum_n (g_n^T dW x_n)^2 <= (sum_n w_n) tr(dW C_GSW dW^T).
    4. `binary_mask=True` (`causal_mask` ablation) drops discarded tokens with equal weight 1 on active tokens.
    5. `all w_n == 0` gracefully falls back to unweighted input covariance when fallback_to_input=True.
    """
    torch.manual_seed(31)
    d = 32
    q_lin = SNSQuanTALinear(d, d, per_dim_features=[4, 2, 2, 2], shared_input_group="blk.q_proj", bias=False)
    k_lin = SNSQuanTALinear(d, d, per_dim_features=[4, 2, 2, 2], shared_input_group="blk.k_proj", bias=False)
    v_lin = SNSQuanTALinear(d, d, per_dim_features=[4, 2, 2, 2], shared_input_group="blk.v_proj", bias=False)
    layers_sep = {"blk.q_proj": q_lin, "blk.k_proj": k_lin, "blk.v_proj": v_lin}

    # Build orthonormal subspaces: token 0 lives in B_cls, tokens 1..7 live in orthogonal B_patch
    B, L = 8, 8
    Q_basis, _ = torch.linalg.qr(torch.randn(d, 8))
    B_cls = Q_basis[:, :4]
    B_patch = Q_basis[:, 4:]
    x_cls = torch.randn(B, 1, 4) @ B_cls.T
    x_patch = 5.0 * (torch.randn(B, L - 1, 4) @ B_patch.T)
    x = torch.cat([x_cls, x_patch], dim=1).detach().requires_grad_(True)

    # 1. Separate Q/K/V: CLS attends to all tokens via K and V, but only CLS query is used!
    reg_sep = SharedCovarianceRegistry(trace_normalize=True)
    reg_sep.register_layers(layers_sep)
    with FisherCovarianceCollector(reg_sep, layers_sep) as col:
        q_out = q_lin(x)
        k_out = k_lin(x)
        v_out = v_lin(x)
        # CLS query (token 0 only) attends to all keys/values (tokens 0..7)
        scores = torch.matmul(q_out[:, :1, :], k_out.transpose(-2, -1)) / (d ** 0.5)
        cls_attn = torch.matmul(torch.softmax(scores, dim=-1), v_out).squeeze(1)
        loss = cls_attn.pow(2).sum()
        loss.backward()
        col.finalize()

    c_q = reg_sep.get_c_cum("blk.q_proj")
    c_k = reg_sep.get_c_cum("blk.k_proj")
    c_v = reg_sep.get_c_cum("blk.v_proj")
    # q_proj MUST have ~0 energy on non-CLS patch subspace, while k_proj & v_proj capture B_patch!
    q_patch_e = float(torch.trace(B_patch.T @ c_q @ B_patch).item())
    q_cls_e = float(torch.trace(B_cls.T @ c_q @ B_cls).item())
    k_patch_e = float(torch.trace(B_patch.T @ c_k @ B_patch).item())
    v_patch_e = float(torch.trace(B_patch.T @ c_v @ B_patch).item())
    assert q_cls_e > 10.0
    assert q_patch_e < 1e-4 * q_cls_e
    assert k_patch_e > 1.0 and v_patch_e > 1.0

    # 2. Exact online max-scale rescaling across 2 batches with 100x gradient amplitude jump (10,000x w jump)
    lin = SNSQuanTALinear(d, d, per_dim_features=[4, 2, 2, 2], shared_input_group="g", bias=False)
    reg_exact = SharedCovarianceRegistry(trace_normalize=False)
    reg_exact.register_layers({"g": lin})

    x1 = torch.randn(4, 5, d)
    g1 = torch.randn(4, 5, d) * 1e-2  # tiny gradient batch
    x2 = torch.randn(4, 5, d)
    g2 = torch.randn(4, 5, d) * 1.0   # 100x larger gradient batch (10,000x weight!)
    with FisherCovarianceCollector(reg_exact, {"g": lin}) as col:
        for xb, gb in ((x1, g1), (x2, g2)):
            xb_req = xb.detach().clone().requires_grad_(True)
            yb = lin(xb_req)
            (yb * gb).sum().backward()
        col.finalize()

    # Ground-truth exact double-precision weighted covariance + Cauchy-Schwarz check
    x_all = torch.cat([x1.reshape(-1, d), x2.reshape(-1, d)], dim=0).double()
    g_all = torch.cat([g1.reshape(-1, d), g2.reshape(-1, d)], dim=0).double()
    w_all = (g_all * g_all).sum(dim=-1)
    c_gt = ((x_all.T * w_all) @ x_all) / w_all.sum()
    c_got = reg_exact.get_c_cum("g").double()
    assert (c_got - c_gt).abs().max().item() < 1e-4

    # Verify Cauchy-Schwarz upper bound numerically for arbitrary Delta_W
    dw_rand = torch.randn(d, d, dtype=torch.float64) * 0.1
    lhs_cs = ((g_all * (x_all @ dw_rand.T)).sum(dim=-1).pow(2)).sum().item()
    rhs_cs = float(w_all.sum().item()) * float(torch.trace(dw_rand @ c_got @ dw_rand.T).item())
    assert lhs_cs <= rhs_cs + 1e-5

    # 3. `binary_mask=True` (`causal_mask`) ignores gradient magnitude among active tokens while zeroing dead tokens
    reg_mask = SharedCovarianceRegistry(trace_normalize=False)
    reg_mask.register_layers({"g": lin})
    x_m = torch.randn(4, 6, d).detach().requires_grad_(True)
    g_m = torch.zeros(4, 6, d)
    g_m[:, 0, :] = 0.01   # tiny nonzero grad
    g_m[:, 1, :] = 100.0  # huge nonzero grad (both should get identical weight 1.0 under binary_mask!)
    with FisherCovarianceCollector(reg_mask, {"g": lin}, binary_mask=True) as col:
        (lin(x_m) * g_m).sum().backward()
        col.finalize()
    x_active = x_m.detach()[:, :2, :].reshape(-1, d)
    c_mask_gt = (x_active.T @ x_active) / float(x_active.shape[0])
    assert (reg_mask.get_c_cum("g") - c_mask_gt).abs().max().item() < 1e-5

    # 4. Graceful fallback when output.requires_grad=True but ALL gradients are 0 (`all w_n == 0`)
    reg_zero = SharedCovarianceRegistry(trace_normalize=True)
    reg_zero.register_layers({"g": lin})
    x_z = torch.randn(4, 6, d).detach().requires_grad_(True)
    with FisherCovarianceCollector(reg_zero, {"g": lin}, fallback_to_input=True) as col:
        y_z = lin(x_z)
        (y_z * 0.0).sum().backward()
        stats_z = col.finalize()
    assert stats_z["g"]["fisher_weighted"] == 0.0
    assert float(reg_zero.get_c_cum("g").trace().item()) == pytest.approx(float(d), rel=1e-4)


def test_constructive_rank_attainability_and_telescoping_tensor_anchor_bounds():
    """
    Verify corrected Theorem 2 (constructive high-rank attainability via T^(1) = c * S^(1))
    and corrected Theorem 4 (exact telescoping spectral & Frobenius Tensor-Anchor bounds).
    """
    torch.manual_seed(42)

    # 1. Constructive rank attainability for BOTH square Attention (64x64) and rectangular fc1 (256x64)
    for d_out, d_in, pdf in ((64, 64, [4, 4, 2, 2]), (256, 64, [4, 4, 4, 4])):
        base = nn.Linear(d_in, d_out, bias=False)
        layer = SNSQuanTALinear.from_linear(
            base, per_dim_features=pdf, alpha=0.5, init_mode="orthogonal"
        )
        p = 16
        Q_full, _ = torch.linalg.qr(torch.randn(d_in, d_in))
        W_p = Q_full[:, :p]
        V_res = Q_full[:, p:]
        U_uni = torch.cat([W_p, V_res], dim=1)
        d_uni = torch.cat([torch.ones(p), torch.full((d_in - p,), 0.4)])

        layer.prepare_for_task(U_uni, d_uni)
        with torch.no_grad():
            first_key = layer._gate_keys[0]
            layer.quanta_weights[first_key].mul_(2.5)  # c = 2.5 != 1 -> T - S = 1.5 * S

        T_mat = layer.materialize_operator_fp32_cpu(use_anchor=False)
        S_mat = layer.materialize_operator_fp32_cpu(use_anchor=True)
        A_t = T_mat - S_mat
        assert int(torch.linalg.matrix_rank(A_t, tol=1e-4).item()) == d_in
        dw = layer.get_effective_delta_w(U_uni, d_uni)
        assert int(torch.linalg.matrix_rank(dw, tol=1e-4).item()) == d_in - p
        assert (dw @ W_p).abs().max().item() < 1e-5

    # 2. Exact telescoping spectral and Frobenius Tensor-Anchor bounds
    d = 64
    pdf = [4, 4, 2, 2]
    layer = SNSQuanTALinear(d, d, per_dim_features=pdf, alpha=1.0, init_mode="orthogonal")
    layer.prepare_for_task(None, None)
    with torch.no_grad():
        for k in layer._gate_keys:
            layer.quanta_weights[k].add_(torch.randn_like(layer.quanta_weights[k]) * 0.03)

    T_mat = layer.materialize_operator_fp32_cpu(use_anchor=False)
    S_mat = layer.materialize_operator_fp32_cpu(use_anchor=True)
    diff_op = T_mat - S_mat

    spec_norms = []
    frob_diffs = []
    gate_dims = []
    for k in layer._gate_keys:
        t_mat = layer.quanta_weights[k].detach().cpu().float()
        s_mat = getattr(layer, f"anchor_{k}").detach().cpu().float()
        s0, s1, s2, s3 = t_mat.shape
        d_gate = s0 * s1
        t2 = t_mat.reshape(d_gate, d_gate)
        s2_m = s_mat.reshape(d_gate, d_gate)
        spec_norms.append(float(torch.linalg.matrix_norm(t2, ord=2).item()))
        frob_diffs.append(float(torch.linalg.matrix_norm(t2 - s2_m, ord="fro").item()))
        gate_dims.append(d_gate)

    M_T = max(spec_norms)
    n_t = len(gate_dims)
    sum_sq = sum(f * f for f in frob_diffs)
    bound_spec = (sum(M_T ** (2 * a) for a in range(n_t)) ** 0.5) * (sum_sq ** 0.5)
    bound_frob = (
        sum((d / float(gate_dims[a])) * (M_T ** (2 * a)) for a in range(n_t)) ** 0.5
    ) * (sum_sq ** 0.5)

    actual_spec = float(torch.linalg.matrix_norm(diff_op, ord=2).item())
    actual_frob = float(torch.linalg.matrix_norm(diff_op, ord="fro").item())
    assert actual_spec <= bound_spec + 1e-5
    assert actual_frob <= bound_frob + 1e-5


def test_rectangular_quanta_materialization_matches_full_forward_and_backward():
    """Verify 4x memory-efficient rectangular QuanTA materialization matches full materialization + slice
    in both forward output and all gate gradients (exact algebraic equivalence)."""
    torch.manual_seed(55)
    for out_f, in_f, pdf in (
        (128, 32, [4, 4, 4, 2]),   # Exact fc1-style 4x input slice (32 = 1 * 32 vs 128 = 4 * 32)
        (128, 45, [4, 4, 4, 2]),   # Non-multiple input slice (k_in = 2 -> 64 -> slice 45)
        (32, 128, [4, 4, 4, 2]),   # Exact 4x output slice
    ):
        engine = QuantaEinsumEngine(pdf)
        base_tensors = [torch.randn(s, dtype=torch.float32) * 0.25 for s in engine.tensor_shapes]
        g_out = torch.randn(out_f, in_f, dtype=torch.float32)

        for use_oe in (True, False):
            t_full = [t.clone().requires_grad_(True) for t in base_tensors]
            t_rect = [t.clone().requires_grad_(True) for t in base_tensors]

            m_full = engine.materialize_matrix(t_full, use_opt_einsum=use_oe)[:out_f, :in_f]
            m_rect = engine.materialize_rectangular_matrix(
                t_rect, out_features=out_f, in_features=in_f, use_opt_einsum=use_oe
            )
            assert m_rect.shape == (out_f, in_f)
            assert (m_rect - m_full).abs().max().item() < 1e-5

            (m_full * g_out).sum().backward()
            (m_rect * g_out).sum().backward()
            for tf, tr in zip(t_full, t_rect):
                assert (tf.grad - tr.grad).abs().max().item() < 1e-5
