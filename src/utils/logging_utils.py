"""
Structured experiment logging: exports metrics to CSV, JSON, and Markdown tables automatically.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def setup_console_logger(name: str = "sns_quanta", log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def format_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Format a clean GitHub-Flavored Markdown table."""
    str_headers = [str(h) for h in headers]
    str_rows = [[str(c) for c in row] for row in rows]
    lines = [
        "| " + " | ".join(str_headers) + " |",
        "| " + " | ".join(["---"] * len(str_headers)) + " |",
    ]
    for row in str_rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


class ExperimentLogger:
    """
    Manages output directory and automatically writes JSON, CSV, and Markdown summaries.
    """

    def __init__(self, output_dir: str, experiment_name: str = "run", enabled: bool = True):
        self.output_dir = Path(output_dir)
        self.enabled = bool(enabled)
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.logger = (
            setup_console_logger(
                name=f"sns_quanta.{experiment_name}",
                log_file=str(self.output_dir / f"{experiment_name}.log"),
            )
            if self.enabled
            else None
        )

    def info(self, msg: str) -> None:
        if self.enabled and self.logger is not None:
            self.logger.info(msg)

    def warning(self, msg: str) -> None:
        if self.enabled and self.logger is not None:
            self.logger.warning(msg)

    def save_json(self, data: Dict[str, Any], filename: str = "results.json") -> Path:
        path = self.output_dir / filename
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return path

    def save_csv(self, rows: List[Dict[str, Any]], filename: str = "results.csv") -> Path:
        path = self.output_dir / filename
        if not rows:
            return path
        fieldnames: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
        return path

    def save_markdown(self, content: str, filename: str = "summary.md") -> Path:
        path = self.output_dir / filename
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
        return path

    def export_cl_report(
        self,
        task_names: Sequence[str],
        acc_matrix: List[List[float]],
        cl_metrics: Dict[str, Any],
        task_logs: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
        prefix: str = "cl_results",
        zero_shot_scores: Optional[Sequence[float]] = None,
    ) -> Dict[str, str]:
        """
        Export complete Continual Learning benchmark report to JSON, CSV, and Markdown.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        payload = {
            "experiment": self.experiment_name,
            "timestamp": timestamp,
            "metadata": metadata or {},
            "task_names": list(task_names),
            "zero_shot_scores": [float(v) for v in zero_shot_scores] if zero_shot_scores is not None else None,
            "accuracy_matrix": acc_matrix,
            "cl_metrics": cl_metrics,
            "task_logs": task_logs,
        }
        json_path = self.save_json(payload, f"{prefix}.json")

        # Save TxT accuracy matrix as CSV (with optional Zero-Shot baseline row kept strictly separate
        # if callers parse TxT rows directly; keep matrix_csv purely T rows for backward compatibility)
        matrix_rows: List[Dict[str, Any]] = []
        for i, row in enumerate(acc_matrix):
            entry: Dict[str, Any] = {"after_task": task_names[i]}
            for t, val in enumerate(row):
                entry[task_names[t]] = round(float(val), 4)
            matrix_rows.append(entry)
        matrix_csv_path = self.save_csv(matrix_rows, f"{prefix}_matrix.csv")

        # Save per-task diagnostics as CSV
        diag_csv_path = self.save_csv(task_logs, f"{prefix}_tasks.csv")

        # Build Markdown report
        md_sections = [
            f"# SNS-QuanTA Benchmark Report: `{self.experiment_name}`",
            f"- Generated: `{timestamp}`",
        ]
        if metadata:
            meta_str = ", ".join(f"`{k}={v}`" for k, v in metadata.items() if not isinstance(v, (dict, list)))
            if meta_str:
                md_sections.append(f"- Config: {meta_str}")

        md_sections.append("\n## Summary Metrics\n")
        summary_headers = ["Metric", "Value"]
        summary_rows = []
        for k in [
            "ZeroShot_Avg",
            "Transfer",
            "Average",
            "PostAverage",
            "Last",
            "BWT",
            "Forgetting",
            "Mean_Effective_Rank",
            "Mean_Energy_Leakage",
            "Peak_VRAM_MB",
            "Mean_Step_Ms",
        ]:
            if k in cl_metrics and cl_metrics[k] is not None:
                val = cl_metrics[k]
                summary_rows.append([k, f"{val:.4f}" if isinstance(val, float) else str(val)])
        md_sections.append(format_markdown_table(summary_headers, summary_rows))

        md_sections.append("\n## Accuracy Matrix ($T \\times T$)\n")
        mat_headers = ["After Task \\ Eval Task"] + list(task_names)
        mat_md_rows = []
        if zero_shot_scores is not None and len(zero_shot_scores) == len(task_names):
            mat_md_rows.append(["Zero-Shot (Task 0)"] + [f"{float(v):.2f}" for v in zero_shot_scores])
        for i, row in enumerate(acc_matrix):
            mat_md_rows.append([task_names[i]] + [f"{v:.2f}" for v in row])
        md_sections.append(format_markdown_table(mat_headers, mat_md_rows))

        if task_logs:
            md_sections.append("\n## Per-Task Training & Diagnostic Stats\n")
            keys = [
                "task_name",
                "steps",
                "train_loss",
                "anchor_loss",
                "vision_orth_loss",
                "text_anchor_loss",
                "eval_self",
                "effective_rank",
                "mean_hard_core",
                "energy_leakage",
                "step_ms",
                "peak_vram_mb",
                "duration_sec",
            ]
            avail_keys = [k for k in keys if any(k in d for d in task_logs)]
            diag_rows = []
            for d in task_logs:
                row = []
                for k in avail_keys:
                    v = d.get(k, "")
                    row.append(f"{v:.3f}" if isinstance(v, float) else str(v))
                diag_rows.append(row)
            md_sections.append(format_markdown_table(avail_keys, diag_rows))

        md_path = self.save_markdown("\n".join(md_sections) + "\n", f"{prefix}.md")
        return {
            "json": str(json_path),
            "matrix_csv": str(matrix_csv_path),
            "tasks_csv": str(diag_csv_path),
            "markdown": str(md_path),
        }
