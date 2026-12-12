"""
Standardized Multimodal Continual Learning dataset loaders for MLLM-DCL and UCIT on LLaVA-1.5-7B.

Supports:
- MLLM-DCL (5 domains): RemoteSensing -> Medical -> Driving -> Science -> Finance
- UCIT (6 tasks): ImageNet-R -> ArxivQA -> VizWiz-Caption -> IconQA -> CLEVR-Math -> Flickr30k
- Unified parsing for JSON and JSONL annotations (both LLaVA `conversations` format and
  flat `question`/`answer` format), with automatic Kaggle `/kaggle/input` image path lookup.
- `LLaVACollator` with exact assistant-only label masking (`-100` on prompt and padding) and
  multimodal `expanded_attention_mask` generation for 576 visual tokens + valid text tokens.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset

from ..core.covariance import build_llava_expanded_attention_mask

MLLM_DCL_ORDER: List[str] = [
    "RemoteSensing",
    "Medical",
    "Driving",
    "Science",
    "Finance",
]

UCIT_ORDER: List[str] = [
    "ImageNet-R",
    "ArxivQA",
    "VizWiz-Caption",
    "IconQA",
    "CLEVR-Math",
    "Flickr30k",
]


@dataclass
class MLLMTaskSpec:
    name: str
    train_dataset: Dataset
    eval_dataset: Dataset
    metric_type: str = "accuracy"  # "accuracy" or "f1"


def _load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl" or (text[0] == "{" and "\n{" in text):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and "data" in data:
        return list(data["data"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unrecognized JSON structure in {path}")


def _extract_qa_pair(item: Dict[str, Any]) -> Tuple[str, str]:
    """Normalize LLaVA `conversations` format or flat Q/A dicts into (prompt, answer)."""
    if "conversations" in item and isinstance(item["conversations"], list):
        human_turns: List[str] = []
        gpt_turns: List[str] = []
        for turn in item["conversations"]:
            role = str(turn.get("from", turn.get("role", ""))).lower()
            val = str(turn.get("value", turn.get("content", "")))
            if role in ("human", "user"):
                human_turns.append(val)
            elif role in ("gpt", "assistant"):
                gpt_turns.append(val)
        prompt = human_turns[0] if human_turns else ""
        answer = gpt_turns[0] if gpt_turns else ""
    else:
        prompt = str(
            item.get(
                "question",
                item.get(
                    "text",
                    item.get("prompt", item.get("instruction", "")),
                ),
            )
        )
        raw_ans = item.get(
            "answer",
            item.get(
                "label",
                item.get(
                    "output",
                    item.get("caption", item.get("ground_truth", "")),
                ),
            ),
        )
        if isinstance(raw_ans, list):
            answer = str(raw_ans[0]) if raw_ans else ""
        else:
            answer = str(raw_ans)

    # Ensure standard LLaVA `<image>` placeholder is present when an image exists
    if item.get("image") and "<image>" not in prompt:
        prompt = f"<image>\n{prompt}"
    return prompt.strip(), answer.strip()


def _resolve_image_path(image_field: Optional[str], image_roots: Sequence[Path]) -> Optional[Path]:
    if not image_field:
        return None
    p = Path(image_field)
    if p.is_file():
        return p
    for root in image_roots:
        cand = root / image_field
        if cand.is_file():
            return cand
    return None


class MLLMInstructionDataset(Dataset):
    """
    Dataset returning normalized dicts:
        {"image": PIL.Image (RGB), "prompt": str, "answer": str, "id": str}
    """

    def __init__(
        self,
        annotation_file: str,
        image_roots: Optional[Sequence[str]] = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        fallback_blank_image: bool = False,
    ):
        self.annotation_path = Path(annotation_file)
        roots = [self.annotation_path.parent]
        if image_roots:
            roots.extend(Path(r) for r in image_roots)
        if Path("/kaggle/input").exists():
            roots.append(Path("/kaggle/input"))
        self.image_roots = roots
        self.fallback_blank_image = fallback_blank_image

        records = _load_json_or_jsonl(self.annotation_path)
        if max_samples is not None and max_samples > 0 and len(records) > max_samples:
            rng = np.random.default_rng(seed)
            idx = sorted(rng.choice(len(records), size=max_samples, replace=False).tolist())
            records = [records[i] for i in idx]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def validate_images(self, sample_limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Fast fail-fast preflight check verifying image paths exist on disk and prompts parse non-empty.
        Uses evenly spaced indices when `sample_limit` is smaller than dataset size.
        """
        n = len(self.records)
        if n == 0:
            return {"checked": 0, "found": 0, "missing_examples": [], "empty_prompts": 0}
        if sample_limit is not None and sample_limit > 0 and n > sample_limit:
            indices = np.linspace(0, n - 1, num=sample_limit, dtype=int).tolist()
        else:
            indices = list(range(n))

        checked = 0
        found = 0
        empty_prompts = 0
        missing_examples: List[str] = []
        for idx in indices:
            item = self.records[idx]
            prompt, _ = _extract_qa_pair(item)
            if not prompt.replace("<image>", "").strip():
                empty_prompts += 1
            img_field = item.get("image")
            if not img_field:
                continue
            checked += 1
            if _resolve_image_path(img_field, self.image_roots) is not None or self.fallback_blank_image:
                found += 1
            elif len(missing_examples) < 3:
                missing_examples.append(str(img_field))

        return {
            "checked": checked,
            "found": found,
            "missing_examples": missing_examples,
            "empty_prompts": empty_prompts,
            "image_roots": [str(r) for r in self.image_roots],
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.records[idx]
        prompt, answer = _extract_qa_pair(item)
        img_path = _resolve_image_path(item.get("image"), self.image_roots)
        if img_path is not None:
            image = Image.open(img_path).convert("RGB")
        elif self.fallback_blank_image or not item.get("image"):
            image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        else:
            raise FileNotFoundError(
                f"Image {item.get('image')!r} not found under {[str(r) for r in self.image_roots]}"
            )

        return {
            "id": str(item.get("id", idx)),
            "image": image,
            "prompt": prompt,
            "answer": answer,
        }


class LLaVACollator:
    """
    Collator for LLaVA-1.5-7B instruction tuning and covariance extraction.

    - Formats prompt as `USER: <prompt> ASSISTANT: <answer></s>`
    - Masks user prompt tokens and pad tokens with `-100` in `labels`
    - Produces `expanded_attention_mask` matching the post-vision-fusion sequence length
      (576 visual tokens + valid text tokens, zero padding tokens) for `CovarianceCollector`.
    """

    def __init__(
        self,
        processor: Any,
        max_length: int = 1024,
        image_token_index: int = 32000,
        num_image_tokens: int = 576,
        is_eval: bool = False,
    ):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.image_token_index = image_token_index
        self.num_image_tokens = num_image_tokens
        self.is_eval = is_eval

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @staticmethod
    def format_prompt_only(prompt: str) -> str:
        return f"USER: {prompt}\nASSISTANT:"

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [b["image"] for b in batch]
        prompts_only = [self.format_prompt_only(b["prompt"]) for b in batch]
        answers = [b["answer"] for b in batch]
        eos = self.tokenizer.eos_token or ""

        if self.is_eval:
            # Left padding is standard for batched autoregressive generation
            orig_side = self.tokenizer.padding_side
            self.tokenizer.padding_side = "left"
            encoded = self.processor(
                text=prompts_only,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            self.tokenizer.padding_side = orig_side
            encoded["references"] = answers
            encoded["prompts"] = prompts_only
            return encoded

        full_texts = [f"{p} {a}{eos}" for p, a in zip(prompts_only, answers)]
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        encoded = self.processor(
            text=full_texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        self.tokenizer.padding_side = orig_side

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        labels = input_ids.clone()
        pad_id = self.tokenizer.pad_token_id

        # Mask prompt tokens, image placeholder tokens & pad tokens with -100
        for i, p_text in enumerate(prompts_only):
            p_ids = self.tokenizer(p_text, add_special_tokens=True).input_ids
            # Account for HF transformers >= 4.46 where LlavaProcessor expands `<image>` -> 576 tokens in `input_ids`
            n_img_in = int((input_ids[i] == self.image_token_index).sum().item())
            n_img_prompt = sum(1 for tok in p_ids if tok == self.image_token_index)
            extra_img_tokens = max(0, n_img_in - n_img_prompt)
            prompt_len = min(len(p_ids) + extra_img_tokens, labels.shape[1])
            labels[i, :prompt_len] = -100
            labels[i, input_ids[i] == self.image_token_index] = -100
            if pad_id is not None:
                labels[i, input_ids[i] == pad_id] = -100
            labels[i, attention_mask[i] == 0] = -100

        encoded["labels"] = labels
        encoded["expanded_attention_mask"] = build_llava_expanded_attention_mask(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_token_index=self.image_token_index,
            num_image_tokens=self.num_image_tokens,
        )
        return encoded


def load_mllm_benchmark(
    benchmark: str,
    task_configs: Dict[str, Dict[str, Any]],
    image_roots: Optional[Sequence[str]] = None,
    subset_tasks: Optional[Sequence[str]] = None,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    seed: int = 42,
) -> List[MLLMTaskSpec]:
    """Load all tasks for MLLM-DCL or UCIT from config-specified JSON/JSONL paths."""
    bench_l = benchmark.lower()
    if subset_tasks:
        order = list(subset_tasks)
    elif bench_l in ("mllm-dcl", "mllm_dcl", "dcl"):
        order = list(MLLM_DCL_ORDER)
    elif bench_l == "ucit":
        order = list(UCIT_ORDER)
    else:
        raise ValueError(f"Unknown MLLM benchmark={benchmark!r}. Use 'mllm_dcl' or 'ucit'.")

    specs: List[MLLMTaskSpec] = []
    for tname in order:
        if tname not in task_configs:
            raise KeyError(f"Task {tname!r} missing from task_configs in YAML.")
        tcfg = task_configs[tname]
        roots = list(image_roots or [])
        if tcfg.get("image_root"):
            roots.insert(0, tcfg["image_root"])

        train_ds = MLLMInstructionDataset(
            annotation_file=tcfg["train_file"],
            image_roots=roots,
            max_samples=max_train_samples,
            seed=seed,
        )
        eval_ds = MLLMInstructionDataset(
            annotation_file=tcfg["eval_file"],
            image_roots=roots,
            max_samples=max_eval_samples,
            seed=seed + 1,
        )
        specs.append(
            MLLMTaskSpec(
                name=tname,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                metric_type=tcfg.get("metric", "accuracy"),
            )
        )
    return specs


def validate_mllm_tasks(
    tasks: Sequence[MLLMTaskSpec],
    sample_limit_train: int = 64,
    sample_limit_eval: Optional[int] = None,
    logger: Optional[Any] = None,
) -> None:
    """
    Preflight-validate all tasks before loading LLaVA weights or starting training.
    Prevents discovering missing images hours into a continual learning run.
    """
    errors: List[str] = []
    for task in tasks:
        for split_name, ds, limit in (
            ("train", task.train_dataset, sample_limit_train),
            ("eval", task.eval_dataset, sample_limit_eval),
        ):
            if not isinstance(ds, MLLMInstructionDataset):
                continue
            stats = ds.validate_images(sample_limit=limit)
            msg = (
                f"  [Preflight] {task.name} ({split_name}): "
                f"images {stats['found']}/{stats['checked']} OK"
            )
            if stats["empty_prompts"] > 0:
                msg += f" | WARN empty_prompts={stats['empty_prompts']}"
            if logger is not None:
                logger.info(msg)
            if stats["checked"] > 0 and stats["found"] < stats["checked"]:
                missing_cnt = stats["checked"] - stats["found"]
                errors.append(
                    f"- {task.name} [{split_name}]: {missing_cnt}/{stats['checked']} checked images missing "
                    f"(e.g. {stats['missing_examples']}) under {stats['image_roots']}"
                )
    if errors:
        detail = "\n".join(errors)
        raise FileNotFoundError(
            "Dataset preflight validation failed BEFORE training (missing images):\n"
            f"{detail}\n"
            "Hint: HaiyangGuo/UCIT on HuggingFace only bundles images for ImageNet-R and Flickr30k "
            "(ArxivQA, VizWiz, IconQA, CLEVR-Math images must be downloaded separately from their "
            "upstream sources, or use --tasks ImageNet-R Flickr30k / benchmark mllm_dcl)."
        )


def sample_mllm_subset(dataset: Dataset, max_samples: int = 512, seed: int = 42) -> Dataset:
    n = len(dataset)
    if max_samples <= 0 or n <= max_samples:
        return dataset
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(n, size=max_samples, replace=False).tolist())
    return Subset(dataset, idx)


class SyntheticMLLMDataset(Dataset):
    """
    Lightweight tokenized multimodal dataset for fast offline E2E smoke tests.
    Includes real padding tokens (`attention_mask == 0`) to exercise mask-aware covariance!
    """

    def __init__(
        self,
        num_samples: int = 32,
        vocab_size: int = 128,
        seq_len: int = 16,
        visual_tokens: int = 4,
        seed: int = 42,
        task_id: int = 0,
    ):
        g = torch.Generator().manual_seed(seed + task_id * 997)
        self.samples: List[Dict[str, Any]] = []
        for i in range(num_samples):
            valid_len = int(torch.randint(seq_len // 2, seq_len + 1, (1,), generator=g).item())
            input_ids = torch.zeros(seq_len, dtype=torch.long)
            # Keep token IDs distinctive per task
            base_tok = 4 + (task_id * 15) % (vocab_size - 20)
            input_ids[:valid_len] = torch.randint(base_tok, base_tok + 12, (valid_len,), generator=g)
            attention_mask = torch.zeros(seq_len, dtype=torch.long)
            attention_mask[:valid_len] = 1

            labels = input_ids.clone()
            labels[: max(1, valid_len // 2)] = -100
            labels[attention_mask == 0] = -100

            # Expanded mask includes visual_tokens prepended valid positions
            expanded_mask = torch.cat([torch.ones(visual_tokens, dtype=torch.bool), attention_mask.bool()])
            pixel_values = torch.randn(3, 16, 16, generator=g) + 0.5 * task_id

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "expanded_attention_mask": expanded_mask,
                    "labels": labels,
                    "pixel_values": pixel_values,
                    "reference": f"answer_{task_id}_{i % 3}",
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]
