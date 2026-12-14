#!/usr/bin/env python3
"""Full-finetune Enformer on one revised-NT or Genomic Benchmarks fold.

This is the single-task worker used by
``run_enformer_all_revised_nt_gb_onefold.sh``.  It follows the common
fine-tuning protocol described in GENERator Appendix C.4, except that only the
first of the ten deterministic folds is run by default.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import sys
import time
import types
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset, Sampler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_REPO = PROJECT_ROOT / "compared_models/models/enformer-pytorch"
DEFAULT_CHECKPOINT = DEFAULT_MODEL_REPO / "weights/enformer-official-rough"
DEFAULT_NT_ROOT = PROJECT_ROOT / "data/NT"
DEFAULT_GB_ROOT = PROJECT_ROOT / "data/GB"

NT_TASKS = (
    "H2AFZ",
    "H3K27ac",
    "H3K27me3",
    "H3K36me3",
    "H3K4me1",
    "H3K4me2",
    "H3K4me3",
    "H3K9ac",
    "H3K9me3",
    "H4K20me1",
    "enhancers",
    "enhancers_types",
    "promoter_all",
    "promoter_no_tata",
    "promoter_tata",
    "splice_sites_acceptors",
    "splice_sites_all",
    "splice_sites_donors",
)

GB_TASKS = (
    "demo_coding_vs_intergenomic_seqs",
    "demo_human_or_worm",
    "drosophila_enhancers_stark",
    "dummy_mouse_enhancers_ensembl",
    "human_enhancers_cohn",
    "human_enhancers_ensembl",
    "human_ensembl_regulatory",
    "human_nontata_promoters",
    "human_ocr_ensembl",
)

PAPER_PROTOCOL = {
    "source": "GENERator arXiv:2502.07272v4, Appendix C.4",
    "folds_constructed": 10,
    "fine_tuning": "all Enformer trunk parameters plus a new classification head",
    "representation": "final-layer Enformer embedding, valid-bin mean pooling",
    "input": "full sequence; no biological bases are truncated",
    "optimizer": "AdamW",
    "optimizer_betas": [0.9, 0.95],
    "weight_decay": 0.1,
    "gradient_clip_norm": 1.0,
    "scheduler": "ReduceLROnPlateau",
    "early_stopping_patience": 5,
    "nt_monitor": "validation MCC",
    "gb_monitor": "validation accuracy",
}

IMPLEMENTATION = {
    "version": 2,
    "requested_learning_rate": 1e-4,
    "requested_batch_size_per_single_gpu_task": 64,
    "fold_id_zero_based": 0,
    "fold_id_one_based": 1,
    "precision": "BF16 autocast with FP32 parameters and optimizer states",
    "batch_norm": "running statistics frozen; affine parameters remain trainable",
    "activation_checkpointing": False,
    "padding": (
        "right-pad only inside length-bucketed batches with the Enformer N/unknown "
        "all-zero vector; pooling excludes output bins beyond each true length"
    ),
    "unpublished_defaults": {
        "max_epochs": 1000,
        "evaluation_strategy": "epoch",
        "eval_every_epochs": 1,
        "scheduler_patience": 1,
        "scheduler_factor": 0.5,
        "seed": 42,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(value, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def torch_load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0 compatibility.
        return torch.load(path, map_location="cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "在单张 GPU 上按 GENERator C.4 风格全参数微调一个 Enformer "
            "revised-NT/GB 任务，只运行十折中的第一个 fold。"
        )
    )
    parser.add_argument("--family", choices=("nt", "gb"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--nt-root", type=Path, default=DEFAULT_NT_ROOT)
    parser.add_argument("--gb-root", type=Path, default=DEFAULT_GB_ROOT)
    parser.add_argument("--model-repo", type=Path, default=DEFAULT_MODEL_REPO)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, default=0, help="zero-based，默认 0 即 Fold 1")
    parser.add_argument("--num-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument(
        "--eval-every-epochs",
        type=int,
        default=1,
        help="每完成多少个完整 epoch 验证一次；默认 1。",
    )
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--scheduler-patience", type=int, default=1)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--bucket-size-multiplier", type=int, default=8)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="读取并校验该任务的数据与配置，但不加载模型、不使用 GPU。",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    allowed = NT_TASKS if args.family == "nt" else GB_TASKS
    if args.task not in allowed:
        raise ValueError(
            f"{args.family} 不包含任务 {args.task!r}；允许值为 {', '.join(allowed)}"
        )
    if args.num_folds < 2:
        raise ValueError("--num-folds 必须至少为 2；论文协议默认构造 10 folds")
    if not 0 <= args.fold_id < args.num_folds:
        raise ValueError("--fold-id 必须位于 [0, num-folds - 1]")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate 必须为正数")
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("--batch-size 必须为正数，--num-workers 不能为负数")
    if args.max_epochs <= 0:
        raise ValueError("--max-epochs 必须为正数")
    if args.eval_every_epochs <= 0:
        raise ValueError("--eval-every-epochs 必须为正整数")
    if args.early_stopping_patience <= 0 or args.scheduler_patience < 0:
        raise ValueError("early-stopping patience 必须为正数，scheduler patience 不能为负数")
    if not 0 < args.scheduler_factor < 1:
        raise ValueError("--scheduler-factor 必须位于 (0, 1)")
    if args.bucket_size_multiplier <= 0:
        raise ValueError("--bucket-size-multiplier 必须为正数")


@dataclass(frozen=True)
class TaskData:
    train_sequences: list[str]
    train_labels: np.ndarray
    test_sequences: list[str]
    test_labels: np.ndarray
    label_mapping: dict[str, int]
    source: str

    @property
    def num_classes(self) -> int:
        return len(self.label_mapping)


def normalize_sequence(value: Any, *, source: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"{source} 含空序列")
    sequence = "".join(str(value).split()).upper()
    if not sequence:
        raise ValueError(f"{source} 含空序列")
    invalid = set(sequence) - set("ACGTN")
    if invalid:
        raise ValueError(f"{source} 含不支持的字符：{sorted(invalid)}")
    return sequence


def normalize_labels(values: Sequence[Any], *, source: str) -> np.ndarray:
    labels = np.asarray(values, dtype=np.int64)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError(f"{source} 标签为空或不是一维")
    if int(labels.min()) < 0:
        raise ValueError(f"{source} 含负标签")
    return labels


def validate_contiguous_labels(
    train_labels: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[int, ...]:
    labels = tuple(
        sorted(set(train_labels.astype(int).tolist()) | set(test_labels.astype(int).tolist()))
    )
    expected = tuple(range(len(labels)))
    if labels != expected:
        raise ValueError(f"标签必须从 0 连续编号：expected={expected}, actual={labels}")
    if len(labels) < 2:
        raise ValueError("分类任务至少需要两个类别")
    return labels


def load_nt_task(root: Path, task: str) -> TaskData:
    task_dir = root / task
    train_path = task_dir / "train.parquet"
    test_path = task_dir / "test.parquet"
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 revised NT 文件：{path}")

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    for split_name, frame in (("train", train), ("test", test)):
        missing = {"sequence", "label"} - set(frame.columns)
        if missing:
            raise ValueError(f"{task}/{split_name} 缺少列：{sorted(missing)}")

    train_sequences = [
        normalize_sequence(value, source=f"{task}/train") for value in train["sequence"]
    ]
    test_sequences = [
        normalize_sequence(value, source=f"{task}/test") for value in test["sequence"]
    ]
    train_labels = normalize_labels(train["label"].tolist(), source=f"{task}/train")
    test_labels = normalize_labels(test["label"].tolist(), source=f"{task}/test")
    labels = validate_contiguous_labels(train_labels, test_labels)
    return TaskData(
        train_sequences=train_sequences,
        train_labels=train_labels,
        test_sequences=test_sequences,
        test_labels=test_labels,
        label_mapping={str(label): label for label in labels},
        source=str(task_dir),
    )


def load_gb_split(
    task_dir: Path,
    split: str,
    label_mapping: dict[str, int],
) -> tuple[list[str], np.ndarray]:
    split_dir = task_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"缺少 Genomic Benchmarks split：{split_dir}")
    actual_labels = {path.name for path in split_dir.iterdir() if path.is_dir()}
    if actual_labels != set(label_mapping):
        raise ValueError(
            f"{split_dir} 类别不一致：expected={sorted(label_mapping)}, "
            f"actual={sorted(actual_labels)}"
        )

    sequences: list[str] = []
    labels: list[int] = []
    for label_name in sorted(label_mapping):
        label_dir = split_dir / label_name
        paths = sorted(label_dir.glob("*.txt"), key=lambda path: path.name)
        if not paths:
            raise RuntimeError(f"{label_dir} 下没有 .txt 序列")
        for path in paths:
            sequences.append(
                normalize_sequence(path.read_text(encoding="utf-8"), source=str(path))
            )
            labels.append(label_mapping[label_name])
    return sequences, np.asarray(labels, dtype=np.int64)


def load_gb_task(root: Path, task: str) -> TaskData:
    task_dir = root / task
    train_dir = task_dir / "train"
    test_dir = task_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"GB 任务缺少 train/test 目录：{task_dir}")
    label_names = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(label_names) < 2:
        raise ValueError(f"{task} 类别数小于 2：{label_names}")
    label_mapping = {name: index for index, name in enumerate(label_names)}
    train_sequences, train_labels = load_gb_split(task_dir, "train", label_mapping)
    test_sequences, test_labels = load_gb_split(task_dir, "test", label_mapping)
    validate_contiguous_labels(train_labels, test_labels)
    return TaskData(
        train_sequences=train_sequences,
        train_labels=train_labels,
        test_sequences=test_sequences,
        test_labels=test_labels,
        label_mapping=label_mapping,
        source=str(task_dir),
    )


def load_task_data(args: argparse.Namespace) -> TaskData:
    if args.family == "nt":
        return load_nt_task(args.nt_root, args.task)
    return load_gb_task(args.gb_root, args.task)


def sequence_summary(sequences: Sequence[str]) -> dict[str, float | int]:
    lengths = np.fromiter((len(sequence) for sequence in sequences), dtype=np.int64)
    return {
        "count": int(len(lengths)),
        "min_length": int(lengths.min()),
        "max_length": int(lengths.max()),
        "mean_length": float(lengths.mean()),
        "median_length": float(np.median(lengths)),
        "sequences_with_N": int(sum("N" in sequence for sequence in sequences)),
    }


def task_summary(data: TaskData) -> dict[str, Any]:
    return {
        "source": data.source,
        "num_classes": data.num_classes,
        "label_mapping": data.label_mapping,
        "train": {
            **sequence_summary(data.train_sequences),
            "class_counts": {
                str(key): int(value)
                for key, value in sorted(Counter(data.train_labels.tolist()).items())
            },
        },
        "test": {
            **sequence_summary(data.test_sequences),
            "class_counts": {
                str(key): int(value)
                for key, value in sorted(Counter(data.test_labels.tolist()).items())
            },
        },
    }


class DNASequenceDataset(Dataset[tuple[str, int, int]]):
    def __init__(
        self,
        sequences: Sequence[str],
        labels: np.ndarray,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.sequences = sequences
        self.labels = labels
        self.indices = np.arange(len(sequences), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
        self.lengths = np.fromiter(
            (len(self.sequences[int(index)]) for index in self.indices),
            dtype=np.int64,
            count=len(self.indices),
        )

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> tuple[str, int, int]:
        source_index = int(self.indices[item])
        return (
            self.sequences[source_index],
            int(self.labels[source_index]),
            source_index,
        )


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Shuffle examples in local length buckets, then shuffle full batches."""

    def __init__(
        self,
        lengths: np.ndarray,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        bucket_size_multiplier: int,
    ) -> None:
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.bucket_size = self.batch_size * int(bucket_size_multiplier)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        ordered = np.argsort(self.lengths, kind="stable").astype(int).tolist()
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for start in range(0, len(ordered), self.bucket_size):
            bucket = ordered[start : start + self.bucket_size]
            if self.shuffle:
                rng.shuffle(bucket)
            for batch_start in range(0, len(bucket), self.batch_size):
                batches.append(bucket[batch_start : batch_start + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


class EnformerCollator:
    def __init__(self) -> None:
        lookup = torch.zeros(256, 4, dtype=torch.float32)
        for column, nucleotide in enumerate(b"ACGT"):
            lookup[nucleotide, column] = 1.0
        self.lookup = lookup

    def __call__(
        self,
        batch: list[tuple[str, int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sequences, labels, indices = zip(*batch)
        lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
        max_length = int(lengths.max().item())
        one_hot = torch.zeros(len(sequences), max_length, 4, dtype=torch.float32)
        for row, sequence in enumerate(sequences):
            encoded = torch.from_numpy(
                np.frombuffer(sequence.encode("ascii"), dtype=np.uint8).copy()
            ).long()
            one_hot[row, : len(sequence)] = self.lookup[encoded]
        return (
            one_hot,
            torch.tensor(labels, dtype=torch.long),
            lengths,
            torch.tensor(indices, dtype=torch.long),
        )


def build_loader(
    dataset: DNASequenceDataset,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    bucket_size_multiplier: int,
) -> tuple[DataLoader, LengthBucketBatchSampler]:
    sampler = LengthBucketBatchSampler(
        dataset.lengths,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        bucket_size_multiplier=bucket_size_multiplier,
    )
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "collate_fn": EnformerCollator(),
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs), sampler


def module_from_file(module_name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"不能从 {path} 加载 {module_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def ensure_enformer_modules(model_repo: Path) -> types.ModuleType:
    """Load only the local Enformer model code, without optional FASTA packages."""

    package_name = "enformer_pytorch"
    config_name = "enformer_pytorch.config_enformer"
    data_name = "enformer_pytorch.data"
    modeling_name = "enformer_pytorch.modeling_enformer"
    source_root = model_repo / "enformer_pytorch"
    for required in (
        source_root / "config_enformer.py",
        source_root / "modeling_enformer.py",
        source_root / "precomputed/tf_gammas.pt",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"缺少 Enformer 源文件：{required}")

    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(source_root)]
        sys.modules[package_name] = package

    if data_name not in sys.modules:
        data_module = types.ModuleType(data_name)

        def str_to_one_hot(values: str | list[str]) -> torch.Tensor:
            strings = [values] if isinstance(values, str) else values
            lookup = torch.zeros(256, 4)
            for column, nucleotide in enumerate(b"ACGT"):
                lookup[nucleotide, column] = 1.0
                lookup[ord(chr(nucleotide).lower()), column] = 1.0
            encoded = [
                torch.from_numpy(np.frombuffer(value.encode("ascii"), dtype=np.uint8).copy()).long()
                for value in strings
            ]
            output = lookup[torch.stack(encoded)]
            return output[0] if isinstance(values, str) else output

        def seq_indices_to_one_hot(values: torch.Tensor, padding: int = -1) -> torch.Tensor:
            is_padding = values == padding
            output = F.one_hot(values.clamp(min=0), num_classes=5)[..., :4].float()
            return output.masked_fill(is_padding[..., None], 0.25)

        data_module.str_to_one_hot = str_to_one_hot
        data_module.seq_indices_to_one_hot = seq_indices_to_one_hot
        sys.modules[data_name] = data_module

    if config_name not in sys.modules:
        module_from_file(config_name, source_root / "config_enformer.py")
    if modeling_name not in sys.modules:
        module_from_file(modeling_name, source_root / "modeling_enformer.py")
    return sys.modules[modeling_name]


class EnformerClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone.set_target_length(-1)
        self.backbone._heads = nn.ModuleDict()
        self.backbone.use_checkpointing = False
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(True)
        self.classifier = nn.Linear(int(self.backbone.config.dim) * 2, num_classes)

    def train(self, mode: bool = True) -> "EnformerClassifier":
        super().train(mode)
        if mode:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def forward(self, one_hot: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(one_hot, return_only_embeddings=True)
        valid_bins = torch.div(lengths + 127, 128, rounding_mode="floor")
        if int(valid_bins.max().item()) > hidden.shape[1]:
            raise RuntimeError(
                f"Enformer 输出 bins={hidden.shape[1]} 小于所需 valid bins="
                f"{int(valid_bins.max().item())}"
            )
        positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        mask = positions < valid_bins.unsqueeze(1)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / valid_bins.clamp(min=1).unsqueeze(1)
        return self.classifier(pooled)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_fold(num_examples: int, num_folds: int, fold_id: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    splitter = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
    for current_fold, (train_indices, valid_indices) in enumerate(
        splitter.split(np.zeros(num_examples, dtype=np.uint8))
    ):
        if current_fold == fold_id:
            return train_indices.astype(np.int64), valid_indices.astype(np.int64)
    raise RuntimeError(f"未找到 fold {fold_id}")


def parameter_groups(model: nn.Module, weight_decay: float) -> tuple[list[dict[str, Any]], dict[str, int]]:
    normalization_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)):
            normalization_ids.update(id(parameter) for parameter in module.parameters())

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            raise RuntimeError(f"全参数微调发现冻结参数：{name}")
        if name.endswith(".bias") or id(parameter) in normalization_ids:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    counts = {
        "decay": int(sum(parameter.numel() for parameter in decay)),
        "no_decay": int(sum(parameter.numel() for parameter in no_decay)),
    }
    return groups, counts


def autocast_context(precision: str):
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate(
    model: EnformerClassifier,
    loader: DataLoader,
    device: torch.device,
    precision: str,
) -> dict[str, float | int]:
    model.eval()
    labels_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    loss_sum = 0.0
    example_count = 0
    for one_hot, labels, lengths, _ in loader:
        one_hot = one_hot.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        with autocast_context(precision):
            logits = model(one_hot, lengths)
        losses = F.cross_entropy(logits.float(), labels, reduction="none")
        if not torch.isfinite(logits).all() or not torch.isfinite(losses).all():
            raise FloatingPointError("验证/测试出现 NaN 或 Inf")
        labels_all.append(labels.cpu().numpy())
        predictions_all.append(logits.argmax(dim=-1).cpu().numpy())
        loss_sum += float(losses.sum().item())
        example_count += int(labels.numel())

    labels_np = np.concatenate(labels_all)
    predictions_np = np.concatenate(predictions_all)
    metrics: dict[str, float | int] = {
        "loss": loss_sum / example_count,
        "mcc": float(matthews_corrcoef(labels_np, predictions_np)),
        "accuracy": float(accuracy_score(labels_np, predictions_np)),
        "weighted_f1": float(
            f1_score(labels_np, predictions_np, average="weighted", zero_division=0)
        ),
        "num_examples": example_count,
        "predicted_class_count": int(np.unique(predictions_np).size),
    }
    model.train()
    return metrics


def prepare_output_dir(output_dir: Path, overwrite: bool) -> str:
    success_path = output_dir / "_SUCCESS"
    best_path = output_dir / "best_valid.ckpt"
    if success_path.is_file() and best_path.is_file() and best_path.stat().st_size > 0:
        if not overwrite:
            return "skip"
        suffix = f"previous.{datetime.now().strftime('%Y%m%dT%H%M%S')}.{os.getpid()}"
        output_dir.rename(output_dir.with_name(f"{output_dir.name}.{suffix}"))
    elif output_dir.exists() and any(output_dir.iterdir()):
        suffix = f"incomplete.{datetime.now().strftime('%Y%m%dT%H%M%S')}.{os.getpid()}"
        output_dir.rename(output_dir.with_name(f"{output_dir.name}.{suffix}"))
    output_dir.mkdir(parents=True, exist_ok=True)
    return "run"


def validate_checkpoint_layout(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.checkpoint / "config.json"
    weight_candidates = (
        args.checkpoint / "pytorch_model.bin",
        args.checkpoint / "model.safetensors",
    )
    weight_path = next((path for path in weight_candidates if path.is_file()), None)
    if not config_path.is_file() or weight_path is None:
        raise FileNotFoundError(
            f"Enformer checkpoint 必须包含 config.json 和模型权重：{args.checkpoint}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {"depth": 11, "dim": 1536, "heads": 8, "attn_dim_key": 64}
    actual = {key: config.get(key) for key in expected}
    if actual != expected:
        raise ValueError(f"Enformer 架构不匹配：expected={expected}, actual={actual}")
    return {
        "directory": str(args.checkpoint.resolve()),
        "config": str(config_path.resolve()),
        "weights": str(weight_path.resolve()),
        "weights_bytes": weight_path.stat().st_size,
        "architecture": actual,
    }


def run_config(
    args: argparse.Namespace,
    data: TaskData,
    data_stats: dict[str, Any],
    checkpoint_info: dict[str, Any],
    train_size: int,
    valid_size: int,
) -> dict[str, Any]:
    return {
        "created_at_utc": utc_now(),
        "family": args.family,
        "task": args.task,
        "fold_id_zero_based": args.fold_id,
        "fold_id_one_based": args.fold_id + 1,
        "num_folds_constructed": args.num_folds,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "batch_size_per_single_gpu_task": args.batch_size,
        "num_workers": args.num_workers,
        "max_epochs": args.max_epochs,
        "evaluation_strategy": "epoch",
        "eval_every_epochs": args.eval_every_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "scheduler_patience": args.scheduler_patience,
        "scheduler_factor": args.scheduler_factor,
        "precision": args.precision,
        "monitor": "mcc" if args.family == "nt" else "accuracy",
        "train_examples": train_size,
        "validation_examples": valid_size,
        "test_examples": len(data.test_sequences),
        "data": data_stats,
        "checkpoint": checkpoint_info,
        "paper_protocol": PAPER_PROTOCOL,
        "implementation": dict(IMPLEMENTATION,
            fold_id_zero_based=args.fold_id, fold_id_one_based=args.fold_id + 1,
            folds_constructed=args.num_folds,
            requested_learning_rate=args.learning_rate,
            requested_batch_size_per_single_gpu_task=args.batch_size,
            precision=("FP32 parameters, computation and optimizer states; TF32 disabled"
                       if args.precision == "fp32" else IMPLEMENTATION["precision"])),
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": package_version("scikit-learn"),
            "transformers": package_version("transformers"),
        },
    }


def train(args: argparse.Namespace, data: TaskData, data_stats: dict[str, Any],
          split_indices: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；每个 worker 必须绑定一张 GPU")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"worker 必须只看到一张 GPU，当前 torch.cuda.device_count()={torch.cuda.device_count()}"
        )
    if args.precision == "bf16" and (
        not hasattr(torch.cuda, "is_bf16_supported") or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("指定了 BF16，但当前 GPU 不支持；不会静默回退精度")
    if args.precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    output_action = prepare_output_dir(args.output_dir, args.overwrite)
    if output_action == "skip":
        print(f"已完成且 best_valid.ckpt 存在，跳过：{args.output_dir}", flush=True)
        return

    checkpoint_info = validate_checkpoint_layout(args)
    # The separated downstream launcher prepares folds before adding synthetic
    # training rows. Do not repartition that augmented pool into validation.
    train_indices, valid_indices = split_indices if split_indices is not None else split_fold(
        len(data.train_sequences), args.num_folds, args.fold_id, args.seed
    )
    if np.intersect1d(train_indices, valid_indices).size:
        raise ValueError("训练和验证索引不能重叠")
    train_dataset = DNASequenceDataset(data.train_sequences, data.train_labels, train_indices)
    valid_dataset = DNASequenceDataset(data.train_sequences, data.train_labels, valid_indices)
    test_dataset = DNASequenceDataset(data.test_sequences, data.test_labels)
    train_loader, train_sampler = build_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        seed=args.seed,
        bucket_size_multiplier=args.bucket_size_multiplier,
    )
    valid_loader, _ = build_loader(
        valid_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        seed=args.seed,
        bucket_size_multiplier=args.bucket_size_multiplier,
    )
    test_loader, _ = build_loader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        seed=args.seed,
        bucket_size_multiplier=args.bucket_size_multiplier,
    )

    config = run_config(
        args,
        data,
        data_stats,
        checkpoint_info,
        len(train_dataset),
        len(valid_dataset),
    )
    atomic_write_json(args.output_dir / "run_config.json", config)

    set_seed(args.seed)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    modeling_module = ensure_enformer_modules(args.model_repo)
    backbone = modeling_module.from_pretrained(
        str(args.checkpoint),
        use_tf_gamma=False,
        local_files_only=True,
    )
    model = EnformerClassifier(backbone, data.num_classes).float().to(device)
    atomic_write_json(args.output_dir / "precision_audit.json", {
        "precision": args.precision,
        "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "bf16_autocast": args.precision == "bf16", "fp16": False,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    })
    model.train()
    total_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    trainable_parameters = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    if trainable_parameters != total_parameters:
        raise RuntimeError(
            f"不是全参数微调：trainable={trainable_parameters}, total={total_parameters}"
        )
    trainable_tensors = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_groups, group_counts = parameter_groups(model, PAPER_PROTOCOL["weight_decay"])
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=args.learning_rate,
        betas=tuple(PAPER_PROTOCOL["optimizer_betas"]),
        eps=1e-8,
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
    )

    updates_per_epoch = len(train_loader)
    max_updates = updates_per_epoch * args.max_epochs
    eval_every_updates = updates_per_epoch * args.eval_every_epochs
    monitor = "mcc" if args.family == "nt" else "accuracy"
    best_path = args.output_dir / "best_valid.ckpt"
    history: list[dict[str, Any]] = []
    best_metric = -math.inf
    best_validation: dict[str, Any] | None = None
    best_step = -1
    best_epoch = -1
    evaluations_without_improvement = 0
    global_step = 0
    stopped_early = False
    started_at = time.time()

    print(
        json.dumps(
            {
                "event": "train_start",
                "time_utc": utc_now(),
                "family": args.family,
                "task": args.task,
                "fold_zero_based": args.fold_id,
                "gpu": torch.cuda.get_device_name(device),
                "train_examples": len(train_dataset),
                "validation_examples": len(valid_dataset),
                "test_examples": len(test_dataset),
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "monitor": monitor,
                "total_parameters": total_parameters,
                "trainable_parameters": trainable_parameters,
                "evaluation_strategy": "epoch",
                "eval_every_epochs": args.eval_every_epochs,
                "updates_per_epoch": updates_per_epoch,
                "eval_every_updates": eval_every_updates,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    for epoch in range(args.max_epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        for batch_number, (one_hot, labels, lengths, _) in enumerate(train_loader, start=1):
            one_hot = one_hot.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args.precision):
                logits = model(one_hot, lengths)
            loss = F.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"训练 loss 非有限值：step={global_step + 1}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_tensors,
                PAPER_PROTOCOL["gradient_clip_norm"],
                error_if_nonfinite=True,
            )
            optimizer.step()
            global_step += 1

            should_evaluate = (
                global_step % eval_every_updates == 0 or global_step == max_updates
            )
            if not should_evaluate:
                continue

            validation = evaluate(model, valid_loader, device, args.precision)
            metric_value = float(validation[monitor])
            scheduler.step(metric_value)
            improved = metric_value > best_metric
            event = {
                "step": global_step,
                "epoch_zero_based": epoch,
                "epoch_fraction": epoch + batch_number / updates_per_epoch,
                "train_loss": float(loss.detach().item()),
                "preclip_gradient_norm": float(grad_norm.detach().item()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "monitor": monitor,
                "monitor_value": metric_value,
                "improved": improved,
                "validation": validation,
                "elapsed_seconds": time.time() - started_at,
            }
            history.append(event)
            atomic_write_json(args.output_dir / "history.json", history)
            print(json.dumps({"event": "validation", **event}, ensure_ascii=False), flush=True)

            if improved:
                best_metric = metric_value
                best_validation = dict(validation)
                best_step = global_step
                best_epoch = epoch
                evaluations_without_improvement = 0
                checkpoint_payload = {
                    "format": "enformer_full_finetune_best_valid_v2_epoch_validation",
                    "saved_at_utc": utc_now(),
                    "model_state_dict": model.state_dict(),
                    "family": args.family,
                    "task": args.task,
                    "num_classes": data.num_classes,
                    "label_mapping": data.label_mapping,
                    "fold_id_zero_based": args.fold_id,
                    "fold_id_one_based": args.fold_id + 1,
                    "seed": args.seed,
                    "learning_rate": args.learning_rate,
                    "batch_size": args.batch_size,
                    "monitor": monitor,
                    "best_monitor_value": best_metric,
                    "best_validation": best_validation,
                    "best_step": best_step,
                    "best_epoch_zero_based": best_epoch,
                    "paper_protocol": PAPER_PROTOCOL,
                    "implementation": config["implementation"],
                }
                atomic_torch_save(best_path, checkpoint_payload)
                atomic_write_json(
                    args.output_dir / "best_valid_metrics.json",
                    {
                        "monitor": monitor,
                        "value": best_metric,
                        "step": best_step,
                        "epoch_zero_based": best_epoch,
                        "validation": best_validation,
                        "checkpoint": str(best_path),
                    },
                )
            else:
                evaluations_without_improvement += 1

            if evaluations_without_improvement >= args.early_stopping_patience:
                stopped_early = True
                break
            model.train()
        if stopped_early:
            break

    if not best_path.is_file() or best_validation is None:
        raise RuntimeError("训练结束但没有生成 best-valid checkpoint")
    checkpoint_payload = torch_load_checkpoint(best_path)
    model.load_state_dict(checkpoint_payload["model_state_dict"], strict=True)
    del checkpoint_payload
    test_metrics = evaluate(model, test_loader, device, args.precision)

    result = {
        "status": "completed",
        "completed_at_utc": utc_now(),
        "family": args.family,
        "task": args.task,
        "fold_id_zero_based": args.fold_id,
        "fold_id_one_based": args.fold_id + 1,
        "num_folds_constructed": args.num_folds,
        "monitor": monitor,
        "best_step": best_step,
        "best_epoch_zero_based": best_epoch,
        "best_validation": best_validation,
        "test": test_metrics,
        "optimizer_updates": global_step,
        "stopped_early": stopped_early,
        "evaluations_without_improvement": evaluations_without_improvement,
        "elapsed_seconds": time.time() - started_at,
        "best_checkpoint": str(best_path.resolve()),
        "best_checkpoint_bytes": best_path.stat().st_size,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "adamw_parameter_counts": group_counts,
        "run_config": config,
    }
    atomic_write_json(args.output_dir / "result.json", result)
    atomic_write_text(
        args.output_dir / "_SUCCESS",
        json.dumps(
            {
                "completed_at_utc": result["completed_at_utc"],
                "best_checkpoint": "best_valid.ckpt",
                "monitor": monitor,
                "best_validation_value": best_metric,
            },
            ensure_ascii=False,
        )
        + "\n",
    )
    print(json.dumps({"event": "completed", **result}, ensure_ascii=False), flush=True)


def main() -> None:
    args = parse_args()
    validate_args(args)
    checkpoint_info = validate_checkpoint_layout(args)
    data = load_task_data(args)
    data_stats = task_summary(data)
    if args.check_only:
        print(
            json.dumps(
                {
                    "status": "check_only_passed",
                    "family": args.family,
                    "task": args.task,
                    "fold_id_zero_based": args.fold_id,
                    "fold_id_one_based": args.fold_id + 1,
                    "checkpoint": checkpoint_info,
                    "data": data_stats,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    train(args, data, data_stats)


if __name__ == "__main__":
    main()
