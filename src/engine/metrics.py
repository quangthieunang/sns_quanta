"""
Continual learning and diagnostic metrics for CLIP (MTIL) and LLaVA (MLLM-DCL / UCIT).

Implements exact formulas from SNS_QuanTA_Proposal.md Section 6.2 & 7.2:
- Transfer, Average, PostAverage, Last, Backward Transfer (BWT), Forgetting
- Roy-Vetterli Effective Rank: erank(Delta_W) = exp(-sum_i p_i ln p_i)
- Text / VQA metrics (Exact Match, Token F1, Multiple-Choice Extraction Accuracy)
- Wall-clock step timing & Peak VRAM aggregation
"""

from __future__ import annotations

import math
import re
import string
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch


def compute_cl_metrics(acc_matrix: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """
    Compute standard Continual Learning metrics from a T x T evaluation matrix A,
    where A[i][t] = a_t^(i) is the score on task `t` after finishing training task `i`.

    Exact formulas synchronized with Proposal Section 6.2 & KeepLoRA/KeepLoRA++:
      - Transfer_t    = (1 / t) * sum_{i=0}^{t-1} A[i, t]   for t >= 1
      - Average_t     = (1 / T) * sum_{i=0}^{T-1} A[i, t]
      - PostAverage_t = (1 / (T - t)) * sum_{i=t}^{T-1} A[i, t]
      - Last_t        = A[T - 1, t]
      - BWT           = (1 / (T - 1)) * sum_{t=0}^{T-2} (A[T - 1, t] - A[t, t])
      - Forgetting    = (1 / (T - 1)) * sum_{t=0}^{T-2} (max_{i >= t} A[i, t] - A[T - 1, t])
    """
    mat = np.asarray(acc_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        raise ValueError(f"Expected non-empty square T x T matrix, got shape {mat.shape}.")

    T = mat.shape[0]
    per_task_average = [float(np.mean(mat[:, t])) for t in range(T)]
    per_task_post_average = [float(np.mean(mat[t:, t])) for t in range(T)]
    per_task_last = [float(mat[T - 1, t]) for t in range(T)]

    per_task_transfer: List[Optional[float]] = [None]
    for t in range(1, T):
        per_task_transfer.append(float(np.mean(mat[:t, t])))

    valid_transfers = [v for v in per_task_transfer if v is not None]
    transfer = float(np.mean(valid_transfers)) if valid_transfers else 0.0
    average = float(np.mean(per_task_average))
    post_average = float(np.mean(per_task_post_average))
    last = float(np.mean(per_task_last))

    if T >= 2:
        bwt_vals = [float(mat[T - 1, t] - mat[t, t]) for t in range(T - 1)]
        forg_vals = [float(np.max(mat[t:, t]) - mat[T - 1, t]) for t in range(T - 1)]
        bwt = float(np.mean(bwt_vals))
        forgetting = float(np.mean(forg_vals))
    else:
        bwt = 0.0
        forgetting = 0.0

    return {
        "Transfer": transfer,
        "Average": average,
        "PostAverage": post_average,
        "Last": last,
        "BWT": bwt,
        "Forgetting": forgetting,
        "per_task_transfer": per_task_transfer,
        "per_task_average": per_task_average,
        "per_task_post_average": per_task_post_average,
        "per_task_last": per_task_last,
    }


@torch.no_grad()
def compute_effective_rank(
    matrix: torch.Tensor,
    eps: float = 1e-12,
    device: str = "cpu",
) -> float:
    """
    Compute the Roy-Vetterli Effective Rank (Proposal Section 7.2):
        p_i = s_i / sum_j s_j,    erank(M) = exp(-sum_i p_i ln p_i)
    where s_i are singular values of M.
    """
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix for effective rank, got shape {tuple(matrix.shape)}.")
    use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_gpu:
        try:
            mat = matrix.detach().to(device=device, dtype=torch.float32)
            svals = torch.linalg.svdvals(mat)
        except RuntimeError:
            torch.cuda.empty_cache()
            mat = matrix.detach().to(device="cpu", dtype=torch.float32)
            svals = torch.linalg.svdvals(mat)
    else:
        mat = matrix.detach().to(device="cpu", dtype=torch.float32)
        svals = torch.linalg.svdvals(mat)
    total = float(svals.sum().item())
    if total <= eps:
        return 0.0
    probs = (svals / total).clamp_min(eps)
    entropy = -float(torch.sum(probs * torch.log(probs)).item())
    return float(math.exp(entropy))


def normalize_answer(text: str) -> str:
    """Standard SQuAD / VQA text normalization (lowercase, strip punctuation & articles)."""
    text = text.lower().strip()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between normalized prediction and reference."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_tokens)
    rec = num_same / len(gold_tokens)
    return 2.0 * prec * rec / (prec + rec)


def extract_choice_letter(text: str) -> Optional[str]:
    """Extract multiple-choice option letter (A-E) if answer follows choice format."""
    cleaned = text.strip()
    m = re.match(r"^\(?([A-Ea-e])\)?(?:[\.\:\)\s]|$)", cleaned)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-Ea-e])\)?\b", cleaned, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return None


def compute_text_generation_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    metric_type: str = "auto",
) -> Dict[str, float]:
    """
    Evaluate generated answers against ground truths (returns percentage scores in [0, 100]).

    Args:
        metric_type: "accuracy" (EM / choice match), "f1" (token F1), or "auto".
    """
    if len(predictions) != len(references) or len(predictions) == 0:
        return {"accuracy": 0.0, "f1": 0.0, "primary": 0.0}

    em_scores: List[float] = []
    f1_scores: List[float] = []

    for pred, ref in zip(predictions, references):
        norm_p = normalize_answer(pred)
        norm_r = normalize_answer(ref)

        # Check multiple-choice letter match if ground truth is a single choice letter
        ref_choice = extract_choice_letter(ref) if len(ref.strip()) <= 4 else None
        if ref_choice is not None:
            pred_choice = extract_choice_letter(pred)
            em = 1.0 if (pred_choice == ref_choice or norm_p == norm_r) else 0.0
        else:
            em = 1.0 if (norm_p == norm_r or (norm_r and norm_r in norm_p and len(norm_r) >= 2)) else 0.0

        em_scores.append(em)
        f1_scores.append(compute_token_f1(pred, ref))

    acc = 100.0 * float(np.mean(em_scores))
    f1 = 100.0 * float(np.mean(f1_scores))
    primary = f1 if metric_type == "f1" else acc
    return {"accuracy": acc, "f1": f1, "primary": primary}


class StepSpeedTracker:
    """Lightweight wall-clock timer for measuring ms/step and samples/sec."""

    def __init__(self, sync_cuda: bool = True):
        self.sync_cuda: bool = bool(sync_cuda)
        self.total_time: float = 0.0
        self.total_steps: int = 0
        self.total_samples: int = 0
        self._start: Optional[float] = None

    def start_step(self) -> None:
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.perf_counter()

    def end_step(self, batch_size: int = 1) -> None:
        if self._start is None:
            return
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.total_time += time.perf_counter() - self._start
        self.total_steps += 1
        self.total_samples += int(batch_size)
        self._start = None

    @property
    def ms_per_step(self) -> float:
        return 1000.0 * self.total_time / max(self.total_steps, 1)

    @property
    def samples_per_sec(self) -> float:
        return self.total_samples / max(self.total_time, 1e-9)
