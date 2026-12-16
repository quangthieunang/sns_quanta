"""
MTIL (Multi-Task Incremental Learning) 11-dataset loader for CLIP ViT-B/16.

Supports:
- Order-I (Alphabetical) and Order-II (Random) from ZSCL / KeepLoRA / Proposal Section 6.2.
- Automatic path lookup in `/kaggle/input/*` before falling back to `torchvision` auto-download.
- Deterministic stratified train/test splitting for datasets lacking official splits
  (Caltech101, EuroSAT, SUN397) and RGB conversion for grayscale datasets (MNIST).
- Standard CLIP zero-shot prompt templates per dataset.
- Stratified representative subset sampling (<= 2,048 images/task) for C^(t) estimation.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, Subset
from torchvision import datasets, transforms

MTIL_ORDER_I: List[str] = [
    "Aircraft",
    "Caltech101",
    "CIFAR100",
    "DTD",
    "EuroSAT",
    "Flowers",
    "Food",
    "MNIST",
    "OxfordPet",
    "StanfordCars",
    "SUN397",
]

MTIL_ORDER_II: List[str] = [
    "StanfordCars",
    "Food",
    "MNIST",
    "OxfordPet",
    "Flowers",
    "SUN397",
    "Aircraft",
    "Caltech101",
    "DTD",
    "EuroSAT",
    "CIFAR100",
]

MTIL_TEMPLATES: Dict[str, List[str]] = {
    "Aircraft": [
        "a photo of a {}, a type of aircraft.",
        "a photo of the {}, a type of aircraft.",
    ],
    "Caltech101": [
        "a photo of a {}.",
        "a painting of a {}.",
        "a plastic {}.",
        "a sculpture of a {}.",
        "a sketch of a {}.",
        "a tattoo of a {}.",
        "a toy {}.",
        "a rendition of a {}.",
        "a photo of the {}.",
    ],
    "CIFAR100": [
        "a photo of a {}.",
        "a blurry photo of a {}.",
        "a black and white photo of a {}.",
        "a low contrast photo of a {}.",
        "a high contrast photo of a {}.",
        "a bad photo of a {}.",
        "a good photo of a {}.",
        "a photo of a small {}.",
        "a photo of a big {}.",
        "a photo of the {}.",
    ],
    "DTD": [
        "a photo of a {} texture.",
        "a photo of a {} pattern.",
        "a photo of a {} thing.",
        "a photo of a {} object.",
        "a photo of the {} texture.",
        "a photo of the {} pattern.",
    ],
    "EuroSAT": [
        "a centered satellite photo of {}.",
        "a centered satellite photo of a {}.",
        "a centered satellite photo of the {}.",
    ],
    "Flowers": [
        "a photo of a {}, a type of flower.",
        "a photo of the {}, a type of flower.",
    ],
    "Food": [
        "a photo of {}, a type of food.",
        "a photo of a {}, a type of food.",
    ],
    "MNIST": [
        "a photo of the number: \"{}\".",
        "a handwritten digit \"{}\".",
    ],
    "OxfordPet": [
        "a photo of a {}, a type of pet.",
        "a photo of the {}, a type of pet.",
    ],
    "StanfordCars": [
        "a photo of a {}.",
        "a photo of the {}.",
        "a photo of my {}.",
        "i love my {}!",
        "a photo of my dirty {}.",
        "a photo of my clean {}.",
        "a photo of my new {}.",
        "a photo of my old {}.",
    ],
    "SUN397": [
        "a photo of a {}.",
        "a photo of the {}.",
    ],
}

# Official 0-indexed Oxford 102 Flowers class names matching torchvision.datasets.Flowers102
FLOWERS102_CLASSES: List[str] = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise",
    "monkshood", "globe thistle", "snapdragon", "colt's foot",
    "king protea", "spear thistle", "yellow iris", "globe-flower",
    "purple coneflower", "peruvian lily", "balloon flower", "giant white arum lily",
    "fire lily", "pincushion flower", "fritillary", "red ginger",
    "grape hyacinth", "corn poppy", "prince of wales feathers", "stemless gentian",
    "artichoke", "sweet william", "carnation", "garden phlox",
    "love in the mist", "mexican aster", "alpine sea holly", "ruby-lipped cattleya",
    "cape flower", "great masterwort", "siam tulip", "lenten rose",
    "barbeton daisy", "daffodil", "sword lily", "poinsettia",
    "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy",
    "primula", "sunflower", "pelargonium", "bishop of llandaff",
    "gaura", "geranium", "orange dahlia", "pink-yellow dahlia",
    "cautleya spicata", "japanese anemone", "black-eyed susan", "silverbush",
    "californian poppy", "osteospermum", "spring crocus", "bearded iris",
    "windflower", "tree poppy", "gazania", "azalea",
    "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium",
    "frangipani", "clematis", "hibiscus", "columbine",
    "desert-rose", "tree mallow", "magnolia", "cyclamen",
    "watercress", "canna lily", "hippeastrum", "bee balm",
    "ball moss", "foxglove", "bougainvillea", "camellia",
    "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
]

# Official OpenAI CLIP / ZSCL / KeepLoRA natural-language EuroSAT class names
# (fixes raw torchvision CamelCase names like 'HerbaceousVegetation', 'SeaLake', 'PermanentCrop')
EUROSAT_CLASS_MAP: Dict[str, str] = {
    "annualcrop": "annual crop land",
    "forest": "forest",
    "herbaceousvegetation": "brushland or shrubland",
    "highway": "highway or road",
    "industrial": "industrial buildings or commercial buildings",
    "pasture": "pasture land",
    "permanentcrop": "permanent crop land",
    "residential": "residential buildings or homes or apartments",
    "river": "river",
    "sealake": "lake or sea",
}

# Standard CoOp / ZSCL / KeepLoRA Caltech101 filtering & class-name cleanup:
# Removes clutter ('BACKGROUND_Google') and duplicate cropped faces ('Faces_easy') -> 100 clean classes.
CALTECH101_EXCLUDE = {"background_google", "faces_easy"}
CALTECH101_RENAME_MAP: Dict[str, str] = {
    "faces": "face",
    "leopards": "leopard",
    "motorbikes": "motorbike",
    "airplanes": "airplane",
    "snoopy": "snoopy (cartoon beagle)",
    "yin_yang": "yin and yang symbol",
}


def clean_mtil_class_name(task_name: str, raw_name: str) -> str:
    """Normalize raw dataset folder/label names into natural English matching CLIP / ZSCL / KeepLoRA."""
    name = str(raw_name).strip()
    t_low = task_name.lower()

    if t_low == "eurosat":
        key = re.sub(r"[\s_\-]+", "", name.lower())
        if key in EUROSAT_CLASS_MAP:
            return EUROSAT_CLASS_MAP[key]

    if t_low == "caltech101":
        key = name.lower().replace(" ", "_")
        if key in CALTECH101_RENAME_MAP:
            return CALTECH101_RENAME_MAP[key]
        return name.replace("_", " ").strip()

    if t_low == "sun397":
        # Strip optional leading '/' and single-letter directory prefix (e.g. '/a/abbey' or 'a/abbey' -> 'abbey')
        name = re.sub(r"^/?[a-zA-Z]/", "", name)
        return name.replace("/", " ").replace("_", " ").strip()

    if t_low == "flowers":
        return name.rstrip("?").replace("_", " ").strip()

    return name.replace("_", " ").strip()


# Reliable Hugging Face mirrors for MTIL datasets whose torchvision/Oxford VGG URLs are broken/flaky/huge
HF_MTIL_MIRRORS: Dict[str, str] = {
    "StanfordCars": "tanganke/stanford_cars",
    "SUN397": "dpdl-benchmark/sun397",  # Full 108,754-img SUN397 (train 76.1k + val 10.9k = 87.0k train, 21.8k test)
    "Caltech101": "dpdl-benchmark/caltech101",
    "EuroSAT": "tanganke/eurosat",
    "Flowers": "dpdl-benchmark/oxford_flowers102",
    "Aircraft": "dpdl-benchmark/fgvc_aircraft",
    "DTD": "tanganke/dtd",
    "OxfordPet": "dpdl-benchmark/oxford_iiit_pet",
}
HF_MTIL_FALLBACK_MIRRORS: Dict[str, List[str]] = {
    "SUN397": ["tanganke/sun397"],
}

# Common Kaggle dataset slugs for auto-discovery under /kaggle/input/
DEFAULT_KAGGLE_SLUGS: Dict[str, List[str]] = {
    "Aircraft": ["fgvc-aircraft", "aircraft", "mtil-datasets/Aircraft"],
    "Caltech101": ["caltech101", "caltech-101", "mtil-datasets/Caltech101"],
    "CIFAR100": ["cifar100", "cifar-100", "mtil-datasets/CIFAR100"],
    "DTD": ["dtd", "describable-textures-dataset", "mtil-datasets/DTD"],
    "EuroSAT": ["eurosat", "eurosat-dataset", "mtil-datasets/EuroSAT"],
    "Flowers": ["flowers102", "oxford-102-flower-pytorch", "mtil-datasets/Flowers"],
    "Food": ["food101", "food-101", "mtil-datasets/Food"],
    "MNIST": ["mnist", "mtil-datasets/MNIST"],
    "OxfordPet": ["oxford-iiit-pet", "oxfordpet", "mtil-datasets/OxfordPet"],
    "StanfordCars": ["stanford-cars-dataset", "stanford-cars", "mtil-datasets/StanfordCars"],
    "SUN397": ["sun397", "sun397-dataset", "mtil-datasets/SUN397"],
}


def get_mtil_task_order(order: str = "order1", subset_tasks: Optional[Sequence[str]] = None) -> List[str]:
    if subset_tasks:
        return list(subset_tasks)
    order_l = order.lower()
    if order_l in ("order1", "order-i", "order_1", "alphabetical"):
        return list(MTIL_ORDER_I)
    if order_l in ("order2", "order-ii", "order_2", "random"):
        return list(MTIL_ORDER_II)
    raise ValueError(f"Unknown MTIL order={order!r}. Use 'order1' or 'order2'.")


def _to_rgb(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return img


def build_clip_transforms(
    image_size: int = 224,
    is_train: bool = True,
    allow_hflip: bool = True,
) -> transforms.Compose:
    """Standard OpenAI CLIP ViT-B/16 image transforms (RGB-safe; disables horizontal flip for MNIST)."""
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    if is_train:
        ops: List[Any] = [
            transforms.Lambda(_to_rgb),
            transforms.RandomResizedCrop(
                image_size, scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC
            ),
        ]
        if allow_hflip:
            ops.append(transforms.RandomHorizontalFlip())
        ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        return transforms.Compose(ops)
    return transforms.Compose(
        [
            transforms.Lambda(_to_rgb),
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class TransformSubset(Dataset):
    """Subset wrapper that applies its own transform cleanly (e.g., train vs eval split)."""

    def __init__(self, base_dataset: Dataset, indices: Sequence[int], transform: Optional[Callable] = None):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        img, label = self.base_dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(label)


class RemappedSubset(Dataset):
    """Subset wrapper that excludes filtered classes, remaps label IDs to 0..C-1, and applies transform."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: Sequence[int],
        label_map: Dict[int, int],
        transform: Optional[Callable] = None,
    ):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.label_map = dict(label_map)
        self.transform = transform
        raw_labels = _extract_labels(base_dataset)
        self.targets: List[int] = [self.label_map[int(raw_labels[i])] for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        img, label = self.base_dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.label_map[int(label)]


class HFImageClassificationDataset(Dataset):
    """Lightweight PyTorch Dataset wrapper around a Hugging Face image classification split."""

    def __init__(self, hf_ds: Any, transform: Optional[Callable] = None, image_col: str = "image", label_col: str = "label"):
        self.hf_ds = hf_ds
        self.transform = transform
        self.image_col = image_col
        self.label_col = label_col
        # Extract labels directly from Arrow column without decoding any images
        self.targets: List[int] = [int(y) for y in hf_ds[label_col]]

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        row = self.hf_ds[int(idx)]
        img = row[self.image_col]
        if isinstance(img, Image.Image):
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row[self.label_col])


def _extract_labels(dataset: Dataset) -> List[int]:
    """Fast label extraction without loading images when metadata attributes exist."""
    for attr in ("targets", "_labels", "labels"):
        if hasattr(dataset, attr):
            vals = getattr(dataset, attr)
            if vals is not None and len(vals) == len(dataset):
                return [int(v) for v in vals]
    if hasattr(dataset, "y"):
        vals = getattr(dataset, "y")
        if vals is not None and len(vals) == len(dataset):
            return [int(v) for v in vals]
    if isinstance(dataset, ConcatDataset):
        out_labels: List[int] = []
        for sub in dataset.datasets:
            out_labels.extend(_extract_labels(sub))
        return out_labels
    if isinstance(dataset, Subset):
        parent_labels = _extract_labels(dataset.dataset)
        return [parent_labels[i] for i in dataset.indices]
    if isinstance(dataset, TransformSubset):
        parent_labels = _extract_labels(dataset.base_dataset)
        return [parent_labels[i] for i in dataset.indices]
    if hasattr(dataset, "samples"):
        return [int(s[1]) for s in dataset.samples]
    return [int(dataset[i][1]) for i in range(len(dataset))]


def _filter_caltech101_classes(
    classes: Sequence[str],
) -> Tuple[List[str], Dict[int, int]]:
    """
    Filter out 'BACKGROUND_Google' and duplicate 'Faces_easy' from Caltech101 (matching CoOp/ZSCL/KeepLoRA).
    Returns `(cleaned_class_names, old_to_new_label_map)`.
    """
    cleaned: List[str] = []
    label_map: Dict[int, int] = {}
    for old_idx, raw_name in enumerate(classes):
        norm_key = str(raw_name).strip().lower().replace(" ", "_")
        # Strip optional numeric prefixes like '101_background_google'
        norm_key_no_num = re.sub(r"^\d+_?", "", norm_key)
        if norm_key in CALTECH101_EXCLUDE or norm_key_no_num in CALTECH101_EXCLUDE:
            continue
        label_map[old_idx] = len(cleaned)
        cleaned.append(clean_mtil_class_name("Caltech101", raw_name))
    return cleaned, label_map


def _stratified_split_indices(labels: Sequence[int], train_ratio: float = 0.8, seed: int = 42) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx, y in enumerate(labels):
        by_class[int(y)].append(idx)

    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls_id in sorted(by_class.keys()):
        cls_indices = by_class[cls_id]
        rng.shuffle(cls_indices)
        n_train = max(1, int(round(len(cls_indices) * train_ratio)))
        if n_train >= len(cls_indices) and len(cls_indices) > 1:
            n_train = len(cls_indices) - 1
        train_idx.extend(cls_indices[:n_train])
        test_idx.extend(cls_indices[n_train:])
    return train_idx, test_idx


def build_representative_subset(
    dataset: Dataset,
    max_samples: int = 2048,
    seed: int = 42,
) -> Dataset:
    """
    Build a stratified representative subset D_tilde_t of size <= max_samples
    for estimating C^(t) (Proposal Section 6.2).
    """
    n = len(dataset)
    if max_samples <= 0 or n <= max_samples:
        return dataset

    rng = np.random.default_rng(seed)
    labels = _extract_labels(dataset)
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx, y in enumerate(labels):
        by_class[int(y)].append(idx)

    num_classes = max(len(by_class), 1)
    per_class = max(1, max_samples // num_classes)
    selected: List[int] = []
    leftover: List[int] = []

    for cls_id in sorted(by_class.keys()):
        cls_indices = list(by_class[cls_id])
        rng.shuffle(cls_indices)
        take = min(per_class, len(cls_indices))
        selected.extend(cls_indices[:take])
        leftover.extend(cls_indices[take:])

    if len(selected) < max_samples and leftover:
        rng.shuffle(leftover)
        selected.extend(leftover[: max_samples - len(selected)])
    elif len(selected) > max_samples:
        rng.shuffle(selected)
        selected = selected[:max_samples]

    return Subset(dataset, sorted(selected))


@dataclass
class MTILTaskData:
    name: str
    train_dataset: Dataset
    test_dataset: Dataset
    class_names: List[str]
    templates: List[str]

    def build_prompts(self) -> List[str]:
        template = self.templates[0] if self.templates else "a photo of a {}."
        return [template.format(clean_mtil_class_name(self.name, c)) for c in self.class_names]

    def build_prompt_sets(self) -> List[List[str]]:
        """Return per-template prompt lists `[num_templates][num_classes]` for CLIP ensembling."""
        tmpls = self.templates if self.templates else ["a photo of a {}."]
        cleaned = [clean_mtil_class_name(self.name, c) for c in self.class_names]
        return [[t.format(c) for c in cleaned] for t in tmpls]


def resolve_dataset_root(
    task_name: str,
    data_root: str = "./data",
    kaggle_input_map: Optional[Dict[str, str]] = None,
) -> Tuple[Path, bool]:
    """
    Resolve where a dataset lives:
    1. Explicit path in `kaggle_input_map[task_name]`
    2. Auto-discovered directory under `/kaggle/input/<slug>`
    3. Local `data_root` (download=True allowed)

    Returns:
        (resolved_path, is_preloaded_kaggle_path)
    """
    if kaggle_input_map and task_name in kaggle_input_map:
        p = Path(kaggle_input_map[task_name])
        if p.exists():
            return p, True

    kaggle_base = Path("/kaggle/input")
    if kaggle_base.exists():
        slugs = DEFAULT_KAGGLE_SLUGS.get(task_name, [task_name.lower()])
        for slug in slugs:
            cand = kaggle_base / slug
            if cand.exists():
                return cand, True
        # Also support newer Kaggle mount path: /kaggle/input/datasets/<user>/<slug>/...
        ds_base = kaggle_base / "datasets"
        if ds_base.is_dir():
            for user_dir in sorted(ds_base.iterdir()):
                if not user_dir.is_dir():
                    continue
                for slug in slugs:
                    cand = user_dir / slug
                    if cand.exists():
                        return cand, True

    local_dir = Path(data_root) / task_name
    local_dir.mkdir(parents=True, exist_ok=True)
    return local_dir, False


def _normalize_task_classes_and_splits(
    task_name: str,
    train_ds: Dataset,
    test_ds: Dataset,
    raw_names: Sequence[str],
) -> Tuple[Dataset, Dataset, List[str]]:
    """Apply canonical MTIL class-name normalization and Caltech101 100-class filtering uniformly across loaders."""
    names_list = list(raw_names)
    if task_name == "Flowers" and (
        len(names_list) != len(FLOWERS102_CLASSES) or all(str(n).isdigit() for n in names_list)
    ):
        return train_ds, test_ds, list(FLOWERS102_CLASSES)
    if task_name == "Caltech101" and names_list:
        classes, label_map = _filter_caltech101_classes(names_list)
        if len(label_map) < len(names_list):
            tr_labels = _extract_labels(train_ds)
            te_labels = _extract_labels(test_ds)
            tr_keep = [i for i, y in enumerate(tr_labels) if y in label_map]
            te_keep = [i for i, y in enumerate(te_labels) if y in label_map]
            train_ds = RemappedSubset(train_ds, tr_keep, label_map, transform=None)
            test_ds = RemappedSubset(test_ds, te_keep, label_map, transform=None)
        return train_ds, test_ds, classes
    return train_ds, test_ds, [clean_mtil_class_name(task_name, c) for c in names_list]


def _try_load_hf_disk_pair(
    root: Path,
    train_transform: Callable,
    eval_transform: Callable,
    task_name: str,
) -> Optional[MTILTaskData]:
    """Support pre-saved Hugging Face `DatasetDict` on disk (train/ + test/ Arrow directories)."""
    train_dir = root / "train"
    test_dir = root / "test"
    if (train_dir / "dataset_info.json").is_file() and (test_dir / "dataset_info.json").is_file():
        from datasets import load_from_disk

        tr_hf = load_from_disk(str(train_dir))
        te_hf = load_from_disk(str(test_dir))
        raw_names = list(tr_hf.features["label"].names)
        train_ds: Dataset = HFImageClassificationDataset(tr_hf, transform=train_transform)
        test_ds: Dataset = HFImageClassificationDataset(te_hf, transform=eval_transform)
        train_ds, test_ds, classes = _normalize_task_classes_and_splits(task_name, train_ds, test_ds, raw_names)
        return MTILTaskData(
            name=task_name,
            train_dataset=train_ds,
            test_dataset=test_ds,
            class_names=classes,
            templates=MTIL_TEMPLATES.get(task_name, ["a photo of a {}."]),
        )
    return None


def _load_from_hf_mirror(
    task_name: str,
    cache_dir: Path,
    train_transform: Callable,
    eval_transform: Callable,
) -> MTILTaskData:
    """Download/load a Hugging Face mirror (`train` [+ `val` for DTD/Flowers/Aircraft/SUN397] + `test`)."""
    from datasets import load_dataset

    candidates = [HF_MTIL_MIRRORS[task_name]] + list(HF_MTIL_FALLBACK_MIRRORS.get(task_name, []))
    hf_cache = str(cache_dir / "hf_cache")
    last_exc: Optional[Exception] = None
    tr_hf = None
    te_hf = None
    used_repo = candidates[0]
    for repo_id in candidates:
        try:
            cand_tr = load_dataset(repo_id, split="train", cache_dir=hf_cache)
            cand_te = load_dataset(repo_id, split="test", cache_dir=hf_cache)
            if "image" not in cand_tr.column_names or "label" not in cand_tr.column_names:
                raise KeyError(f"{repo_id} missing 'image'/'label' columns: {cand_tr.column_names}")
            cand_lfeat = cand_tr.features.get("label")
            cand_names = list(cand_lfeat.names) if (cand_lfeat is not None and hasattr(cand_lfeat, "names") and cand_lfeat.names) else []
            if task_name != "Flowers" and not cand_names:
                raise ValueError(f"{repo_id} has no ClassLabel names for {task_name}")
            tr_hf, te_hf = cand_tr, cand_te
            used_repo = repo_id
            break
        except Exception as exc:
            last_exc = exc
            continue
    if tr_hf is None or te_hf is None:
        raise RuntimeError(f"Failed loading HF mirrors {candidates} for {task_name}") from last_exc

    train_ds: Dataset = HFImageClassificationDataset(tr_hf, transform=train_transform)
    test_ds: Dataset = HFImageClassificationDataset(te_hf, transform=eval_transform)

    # Merge official validation split into training (DTD/Flowers/Aircraft/SUN397 -> full 87k SUN397 train!)
    if task_name in ("DTD", "Flowers", "Aircraft", "SUN397"):
        for val_split in ("validation", "val"):
            try:
                val_hf = load_dataset(used_repo, split=val_split, cache_dir=hf_cache)
                if len(val_hf) > 0:
                    val_ds = HFImageClassificationDataset(val_hf, transform=train_transform)
                    train_ds = ConcatDataset([train_ds, val_ds])
                break
            except Exception:
                continue

    label_feat = tr_hf.features.get("label")
    raw_names = (
        list(label_feat.names)
        if (label_feat is not None and hasattr(label_feat, "names") and label_feat.names)
        else []
    )
    train_ds, test_ds, classes = _normalize_task_classes_and_splits(task_name, train_ds, test_ds, raw_names)

    return MTILTaskData(
        name=task_name,
        train_dataset=train_ds,
        test_dataset=test_ds,
        class_names=classes,
        templates=MTIL_TEMPLATES.get(task_name, ["a photo of a {}."]),
    )


def _try_load_imagefolder_pair(
    root: Path,
    train_transform: Callable,
    eval_transform: Callable,
    task_name: str,
) -> Optional[MTILTaskData]:
    """Support pre-organized Kaggle folders containing `train/` and `test/` (or `val/`)."""
    train_dir = root / "train"
    test_dir = root / "test" if (root / "test").is_dir() else root / "val"
    if train_dir.is_dir() and test_dir.is_dir():
        train_ds: Dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
        test_ds: Dataset = datasets.ImageFolder(str(test_dir), transform=eval_transform)
        train_ds, test_ds, classes = _normalize_task_classes_and_splits(
            task_name, train_ds, test_ds, list(train_ds.classes)
        )
        return MTILTaskData(
            name=task_name,
            train_dataset=train_ds,
            test_dataset=test_ds,
            class_names=classes,
            templates=MTIL_TEMPLATES.get(task_name, ["a photo of a {}."]),
        )
    return None


def load_single_mtil_task(
    task_name: str,
    data_root: str = "./data",
    kaggle_input_map: Optional[Dict[str, str]] = None,
    image_size: int = 224,
    download: bool = True,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    seed: int = 42,
) -> MTILTaskData:
    """Load one MTIL dataset cleanly with automatic Kaggle mapping or torchvision download."""
    # Never horizontally flip handwritten digits in MNIST (e.g., 2 <-> 5, 6, 9)
    train_tf = build_clip_transforms(image_size=image_size, is_train=True, allow_hflip=(task_name != "MNIST"))
    eval_tf = build_clip_transforms(image_size=image_size, is_train=False)
    root, is_kaggle_ro = resolve_dataset_root(task_name, data_root=data_root, kaggle_input_map=kaggle_input_map)
    allow_dl = download and (not is_kaggle_ro)

    # First check if root is already structured as ImageFolder (train/ + test/) or HF disk dataset
    hf_disk_task = _try_load_hf_disk_pair(root, train_tf, eval_tf, task_name)
    if hf_disk_task is not None:
        return _maybe_cap_task(hf_disk_task, max_train_samples, max_test_samples, seed)

    folder_task = _try_load_imagefolder_pair(root, train_tf, eval_tf, task_name)
    if folder_task is not None:
        return _maybe_cap_task(folder_task, max_train_samples, max_test_samples, seed)

    templates = MTIL_TEMPLATES.get(task_name, ["a photo of a {}."])
    root_str = str(root)

    if task_name == "Aircraft":
        try:
            train_ds = datasets.FGVCAircraft(root=root_str, split="trainval", download=allow_dl, transform=train_tf)
            test_ds = datasets.FGVCAircraft(root=root_str, split="test", download=allow_dl, transform=eval_tf)
            classes = list(train_ds.classes)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "CIFAR100":
        train_ds = datasets.CIFAR100(root=root_str, train=True, download=allow_dl, transform=train_tf)
        test_ds = datasets.CIFAR100(root=root_str, train=False, download=allow_dl, transform=eval_tf)
        classes = list(train_ds.classes)
    elif task_name == "DTD":
        try:
            # Merge official train (1,880) + val (1,880) = 3,760 train images (matching ZSCL / KeepLoRA)
            tr_split = datasets.DTD(root=root_str, split="train", download=allow_dl, transform=train_tf)
            val_split = datasets.DTD(root=root_str, split="val", download=allow_dl, transform=train_tf)
            train_ds = ConcatDataset([tr_split, val_split])
            test_ds = datasets.DTD(root=root_str, split="test", download=allow_dl, transform=eval_tf)
            classes = list(tr_split.classes)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "Flowers":
        try:
            # Merge official train (1,020) + val (1,020) = 2,040 train images (matching ZSCL / KeepLoRA)
            tr_split = datasets.Flowers102(root=root_str, split="train", download=allow_dl, transform=train_tf)
            val_split = datasets.Flowers102(root=root_str, split="val", download=allow_dl, transform=train_tf)
            train_ds = ConcatDataset([tr_split, val_split])
            test_ds = datasets.Flowers102(root=root_str, split="test", download=allow_dl, transform=eval_tf)
            classes = list(FLOWERS102_CLASSES)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "Food":
        train_ds = datasets.Food101(root=root_str, split="train", download=allow_dl, transform=train_tf)
        test_ds = datasets.Food101(root=root_str, split="test", download=allow_dl, transform=eval_tf)
        classes = list(train_ds.classes)
    elif task_name == "MNIST":
        train_ds = datasets.MNIST(root=root_str, train=True, download=allow_dl, transform=train_tf)
        test_ds = datasets.MNIST(root=root_str, train=False, download=allow_dl, transform=eval_tf)
        classes = [str(i) for i in range(10)]
    elif task_name == "OxfordPet":
        try:
            train_ds = datasets.OxfordIIITPet(root=root_str, split="trainval", download=allow_dl, transform=train_tf)
            test_ds = datasets.OxfordIIITPet(root=root_str, split="test", download=allow_dl, transform=eval_tf)
            classes = list(train_ds.classes)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "StanfordCars":
        # torchvision's StanfordCars download URL is permanently dead; use local torchvision files if
        # already present, otherwise fall back cleanly to the Hugging Face mirror (tanganke/stanford_cars).
        try:
            train_ds = datasets.StanfordCars(root=root_str, split="train", download=False, transform=train_tf)
            test_ds = datasets.StanfordCars(root=root_str, split="test", download=False, transform=eval_tf)
            classes = list(train_ds.classes)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "SUN397":
        # Prefer pre-extracted full local SUN397 (108k imgs, 80/20 split -> ~87k train) if present;
        # otherwise download full 108k SUN397 from Hugging Face (`dpdl-benchmark/sun397`: train+val=87k, test=21.8k)
        # with automatic fallback to `tanganke/sun397`.
        try:
            full_ds = datasets.SUN397(root=root_str, download=False)
            classes = [clean_mtil_class_name("SUN397", c) for c in full_ds.classes]
            labels = _extract_labels(full_ds)
            tr_idx, te_idx = _stratified_split_indices(labels, train_ratio=0.8, seed=seed)
            train_ds = TransformSubset(full_ds, tr_idx, transform=train_tf)
            test_ds = TransformSubset(full_ds, te_idx, transform=eval_tf)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "Caltech101":
        try:
            full_ds = datasets.Caltech101(root=root_str, download=allow_dl)
            # Exclude 'BACKGROUND_Google' and duplicate 'Faces_easy' (standard CoOp/ZSCL/KeepLoRA -> 100 clean classes)
            classes, label_map = _filter_caltech101_classes(full_ds.categories)
            raw_labels = _extract_labels(full_ds)
            kept_indices = [i for i, y in enumerate(raw_labels) if y in label_map]
            kept_mapped_labels = [label_map[raw_labels[i]] for i in kept_indices]
            tr_rel, te_rel = _stratified_split_indices(kept_mapped_labels, train_ratio=0.8, seed=seed)
            tr_idx = [kept_indices[i] for i in tr_rel]
            te_idx = [kept_indices[i] for i in te_rel]
            train_ds = RemappedSubset(full_ds, tr_idx, label_map, transform=train_tf)
            test_ds = RemappedSubset(full_ds, te_idx, label_map, transform=eval_tf)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    elif task_name == "EuroSAT":
        try:
            full_ds = datasets.EuroSAT(root=root_str, download=allow_dl)
            classes = [clean_mtil_class_name("EuroSAT", c) for c in full_ds.classes]
            labels = _extract_labels(full_ds)
            tr_idx, te_idx = _stratified_split_indices(labels, train_ratio=0.8, seed=seed)
            train_ds = TransformSubset(full_ds, tr_idx, transform=train_tf)
            test_ds = TransformSubset(full_ds, te_idx, transform=eval_tf)
        except Exception:
            if not allow_dl:
                raise
            hf_task = _load_from_hf_mirror(task_name, root, train_tf, eval_tf)
            return _maybe_cap_task(hf_task, max_train_samples, max_test_samples, seed)
    else:
        raise ValueError(f"Unsupported MTIL task_name={task_name!r}")

    task = MTILTaskData(
        name=task_name,
        train_dataset=train_ds,
        test_dataset=test_ds,
        class_names=classes,
        templates=templates,
    )
    return _maybe_cap_task(task, max_train_samples, max_test_samples, seed)


def _maybe_cap_task(
    task: MTILTaskData,
    max_train_samples: Optional[int],
    max_test_samples: Optional[int],
    seed: int,
) -> MTILTaskData:
    if max_train_samples is not None and max_train_samples > 0:
        task.train_dataset = build_representative_subset(task.train_dataset, max_train_samples, seed=seed)
    if max_test_samples is not None and max_test_samples > 0:
        task.test_dataset = build_representative_subset(task.test_dataset, max_test_samples, seed=seed + 1)
    return task


def build_mtil_tasks(
    order: str = "order1",
    data_root: str = "./data",
    kaggle_input_map: Optional[Dict[str, str]] = None,
    subset_tasks: Optional[Sequence[str]] = None,
    image_size: int = 224,
    download: bool = True,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    seed: int = 42,
) -> List[MTILTaskData]:
    task_names = get_mtil_task_order(order=order, subset_tasks=subset_tasks)
    return [
        load_single_mtil_task(
            task_name=tname,
            data_root=data_root,
            kaggle_input_map=kaggle_input_map,
            image_size=image_size,
            download=download,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
            seed=seed,
        )
        for tname in task_names
    ]


class SyntheticMTILDataset(Dataset):
    """
    Lightweight synthetic image classification dataset for offline smoke tests & CI.
    Each class has a distinct deterministic visual pattern so models genuinely learn!
    """

    def __init__(
        self,
        num_samples: int = 64,
        num_classes: int = 5,
        image_size: int = 32,
        seed: int = 42,
        task_offset: int = 0,
    ):
        g = torch.Generator().manual_seed(seed + task_offset * 1000)
        self.num_classes = num_classes
        self.labels = [i % num_classes for i in range(num_samples)]
        # Create separable class prototypes in pixel space
        protos = torch.randn(num_classes, 3, image_size, image_size, generator=g) * 0.8
        noise = torch.randn(num_samples, 3, image_size, image_size, generator=g) * 0.25
        self.images = torch.stack([protos[y] + noise[i] for i, y in enumerate(self.labels)], dim=0)
        self.targets = list(self.labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.images[idx], self.labels[idx]
