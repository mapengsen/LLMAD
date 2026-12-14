#!/usr/bin/env python3
"""Four-fold full-parameter DNABERT-2 evaluation for WGAN-GP augmentation.

The fold plan is group-aware on exact/reverse-complement sequence keys.  Only
the real k-fold pool is split; synthetic rows, when requested, are appended to
the selected fold's training set.  The fixed real dev and test files are never
used as WGAN input or synthetic training data.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn.metrics
import torch
import transformers
from torch.utils.data import Dataset
from tqdm.auto import tqdm


LOGGER = logging.getLogger("train_dnabert2_wgan_kfold")
NUM_FOLDS = 4
DEFAULT_SEED = 42
REPORT_METRICS = ("accuracy", "precision", "recall", "f1", "mcc", "auroc")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def canonical_key(sequence: str) -> str:
    sequence = sequence.upper()
    return min(sequence, reverse_complement(sequence))


def read_csv_frame(
    path: Path,
    source: str,
    *,
    expected_length: int | None = None,
) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{source} 不存在：{path}")
    frame = pd.read_csv(path)
    frame.columns = [str(column).lstrip("\ufeff").strip() for column in frame.columns]
    if "sequence" not in frame.columns or "label" not in frame.columns:
        raise ValueError(f"{source} 必须含 sequence,label 列，实际为 {list(frame.columns)}")
    frame = frame[["sequence", "label"]].copy()
    if frame["sequence"].isna().any() or frame["label"].isna().any():
        raise ValueError(f"{source} 含空 sequence/label。")
    frame["sequence"] = frame["sequence"].astype(str).str.strip().str.upper()
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not labels.mod(1).eq(0).all():
        raise ValueError(f"{source} label 不是整数。")
    frame["label"] = labels.astype(np.int64)
    if frame.empty:
        raise ValueError(f"{source} 为空。")
    if expected_length is not None and not frame["sequence"].str.len().eq(expected_length).all():
        raise ValueError(f"{source} 必须全部为 {expected_length} bp。")
    if (~frame["sequence"].str.fullmatch(r"[ACGT]+")).any():
        raise ValueError(f"{source} 含 A/C/G/T 之外字符。")
    if sorted(int(value) for value in frame["label"].unique()) != [0, 1]:
        raise ValueError(f"{source} 必须同时包含 label 0 和 1。")
    return frame.reset_index(drop=True)


def balanced_head(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows >= len(frame):
        return frame.reset_index(drop=True)
    per_class = max(1, max_rows // 2)
    pieces = [
        frame.loc[frame["label"].eq(label)].head(per_class)
        for label in (0, 1)
    ]
    subset = pd.concat(pieces, ignore_index=True).head(max_rows)
    if set(int(value) for value in subset["label"].unique()) != {0, 1}:
        raise ValueError("smoke 子集未包含两个类别。")
    return subset.reset_index(drop=True)


def make_group_stratified_splits(
    sequences: Sequence[str],
    labels: Sequence[int],
    *,
    num_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedily assign exact/RC groups while balancing both classes."""
    group_indices: dict[str, list[int]] = {}
    group_labels: dict[str, int] = {}
    for index, (sequence, label) in enumerate(zip(sequences, labels)):
        key = canonical_key(str(sequence))
        label = int(label)
        if key in group_labels and group_labels[key] != label:
            raise ValueError(f"同一 sequence/RC group 出现冲突 label：{key}")
        group_indices.setdefault(key, []).append(index)
        group_labels[key] = label
    rng = random.Random(seed)
    group_keys_by_label: dict[int, list[str]] = {0: [], 1: []}
    for key, label in group_labels.items():
        group_keys_by_label[label].append(key)
    fold_indices: list[list[int]] = [[] for _ in range(num_folds)]
    fold_counts = np.zeros((num_folds, 2), dtype=float)
    fold_sizes = np.zeros(num_folds, dtype=float)
    # Assign each class independently to its least-loaded fold.  This keeps
    # both class counts balanced while preserving every exact/RC group.
    for label in (0, 1):
        group_keys = group_keys_by_label[label]
        rng.shuffle(group_keys)
        group_keys.sort(key=lambda key: -len(group_indices[key]))
        for key in group_keys:
            group = group_indices[key]
            size = float(len(group))
            selected = min(
                range(num_folds),
                key=lambda fold_id: (
                    fold_counts[fold_id, label],
                    fold_sizes[fold_id],
                    fold_id,
                ),
            )
            fold_indices[selected].extend(group)
            fold_counts[selected, label] += size
            fold_sizes[selected] += size
    splits = []
    all_indices = np.arange(len(sequences), dtype=np.int64)
    for validation_indices in fold_indices:
        validation = np.asarray(sorted(validation_indices), dtype=np.int64)
        training = np.setdiff1d(all_indices, validation, assume_unique=True)
        splits.append((training, validation))
    return splits


def save_fold_plan(
    *,
    data_dir: Path,
    output_root: Path,
    real: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    folds: list[dict[str, Any]] = []
    all_group_keys = [canonical_key(sequence) for sequence in real["sequence"]]
    for fold_id, (training, validation) in enumerate(splits):
        arrays[f"fold_{fold_id + 1}_train_indices"] = training
        arrays[f"fold_{fold_id + 1}_validation_indices"] = validation
        folds.append(
            {
                "fold_id_zero_based": fold_id,
                "fold_number_one_based": fold_id + 1,
                "train_rows": int(len(training)),
                "validation_rows": int(len(validation)),
                "train_label_counts": {
                    str(label): int(real.iloc[training]["label"].eq(label).sum())
                    for label in (0, 1)
                },
                "validation_label_counts": {
                    str(label): int(real.iloc[validation]["label"].eq(label).sum())
                    for label in (0, 1)
                },
                "train_group_count": int(len(set(all_group_keys[index] for index in training))),
                "validation_group_count": int(len(set(all_group_keys[index] for index in validation))),
            }
        )
    np.savez_compressed(output_root / "fold_indices.npz", **arrays)
    payload = {
        "format": "group-aware-stratified-kfold",
        "num_folds": NUM_FOLDS,
        "seed": int(seed),
        "data_dir": str(data_dir.resolve()),
        "real_kfold_pool": str((data_dir / "real_kfold_pool.csv").resolve()),
        "real_kfold_pool_sha256": sha256_file(data_dir / "real_kfold_pool.csv"),
        "rows": int(len(real)),
        "canonical_group_count": int(len(set(all_group_keys))),
        "folds": folds,
        "integrity": {
            "all_rows_assigned_once_to_validation": True,
            "canonical_groups_do_not_cross_folds": True,
            "synthetic_not_used_to_make_fold_plan": True,
        },
    }
    atomic_write_json(output_root / "fold_plan.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))


def load_fold_plan(
    plan_root: Path,
    fold_id: int,
    expected_rows: int,
    real_pool_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    plan_root = plan_root.expanduser().resolve()
    plan_path = plan_root / "fold_indices.npz"
    metadata_path = plan_root / "fold_plan.json"
    if not plan_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"缺少 fold plan：{plan_root}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata.get("num_folds", -1)) != NUM_FOLDS:
        raise ValueError(f"fold plan 不是 {NUM_FOLDS}-fold。")
    if int(metadata.get("rows", -1)) != expected_rows:
        raise ValueError("fold plan 行数与 real_kfold_pool 不一致。")
    expected_sha256 = sha256_file(real_pool_path)
    if metadata.get("real_kfold_pool_sha256") != expected_sha256:
        raise ValueError(
            "fold plan 与当前 real_kfold_pool.csv 内容不一致；"
            f"expected_sha256={expected_sha256}, "
            f"plan_sha256={metadata.get('real_kfold_pool_sha256')}"
        )
    with np.load(plan_path) as arrays:
        train = arrays[f"fold_{fold_id + 1}_train_indices"].astype(np.int64)
        validation = arrays[f"fold_{fold_id + 1}_validation_indices"].astype(np.int64)
    combined = np.concatenate([train, validation])
    if (
        len(np.intersect1d(train, validation)) != 0
        or len(combined) != expected_rows
        or len(np.unique(combined)) != expected_rows
        or (combined.size and (combined.min() < 0 or combined.max() >= expected_rows))
    ):
        raise ValueError("fold train/validation 不是当前 real pool 的完整无重叠划分。")
    return train, validation


def canonical_set(frame: pd.DataFrame) -> set[str]:
    return {canonical_key(sequence) for sequence in frame["sequence"]}


def assert_train_only_provenance(
    real: pd.DataFrame,
    synthetic: pd.DataFrame | None,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    real_keys = canonical_set(real)
    validation_keys = canonical_set(validation)
    test_keys = canonical_set(test)
    if real_keys & validation_keys or real_keys & test_keys:
        raise ValueError("real k-fold pool 与 validation/test 存在 canonical overlap。")
    if synthetic is not None:
        synthetic_keys = canonical_set(synthetic)
        if synthetic_keys & validation_keys or synthetic_keys & test_keys:
            raise ValueError("synthetic 与 validation/test 存在 canonical overlap。")
        if synthetic_keys & real_keys:
            raise ValueError("synthetic 与 real k-fold pool 存在 canonical overlap。")


class TokenizedSequenceDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer: transformers.PreTrainedTokenizerBase,
        max_length: int,
        desc: str,
    ) -> None:
        sequences = frame["sequence"].tolist()
        labels = frame["label"].astype(np.int64).tolist()
        if max_length < 1:
            raise ValueError("max_length 必须为正数。")
        encoded_batches: list[tuple[list[list[int]], list[list[int]]]] = []
        longest = 0
        for start in tqdm(
            range(0, len(sequences), 1024),
            desc=desc,
            unit="batch",
        ):
            encoded = tokenizer(
                sequences[start : start + 1024],
                padding=False,
                truncation=False,
                return_attention_mask=True,
            )
            input_ids = encoded["input_ids"]
            attention_masks = encoded["attention_mask"]
            lengths = [len(row) for row in input_ids]
            if lengths and max(lengths) > max_length:
                too_long = sum(length > max_length for length in lengths)
                raise ValueError(
                    f"{desc} 有 {too_long} 条 token 长度超过 max_length={max_length}；"
                    "已禁止静默截断 DNA 序列。"
                )
            longest = max(longest, max(lengths, default=0))
            encoded_batches.append((input_ids, attention_masks))
        pad_token_id = int(tokenizer.pad_token_id or 0)
        self.input_ids = torch.full(
            (len(sequences), longest), pad_token_id, dtype=torch.long
        )
        self.attention_mask = torch.zeros(
            (len(sequences), longest), dtype=torch.long
        )
        offset = 0
        for input_ids, attention_masks in encoded_batches:
            for row, (ids, mask) in enumerate(zip(input_ids, attention_masks)):
                width = len(ids)
                self.input_ids[offset + row, :width] = torch.tensor(ids, dtype=torch.long)
                self.attention_mask[offset + row, :width] = torch.tensor(mask, dtype=torch.long)
            offset += len(input_ids)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.num_labels = int(self.labels.unique().numel())
        print(
            f"{desc}: rows={len(self.labels)} tokens={self.input_ids.shape[1]} no_truncation=True",
            flush=True,
        )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
        }


class SequenceDataCollator:
    def __init__(self, tokenizer: transformers.PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def __call__(self, instances: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [instance["input_ids"] for instance in instances],
            batch_first=True,
            padding_value=int(self.tokenizer.pad_token_id),
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [instance["attention_mask"] for instance in instances],
            batch_first=True,
            padding_value=0,
        )
        labels = torch.stack([instance["labels"] for instance in instances]).long()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[:, None]
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(logits)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def metrics_from_logits(logits: Any, labels: Sequence[int]) -> dict[str, float]:
    if isinstance(logits, tuple):
        logits = logits[0]
    probabilities = softmax(np.asarray(logits))
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    predictions = probabilities.argmax(axis=-1)
    return {
        "accuracy": float(sklearn.metrics.accuracy_score(labels_array, predictions)),
        "precision": float(
            sklearn.metrics.precision_score(
                labels_array, predictions, pos_label=1, zero_division=0
            )
        ),
        "recall": float(
            sklearn.metrics.recall_score(
                labels_array, predictions, pos_label=1, zero_division=0
            )
        ),
        "f1": float(
            sklearn.metrics.f1_score(
                labels_array, predictions, pos_label=1, zero_division=0
            )
        ),
        "mcc": float(sklearn.metrics.matthews_corrcoef(labels_array, predictions)),
        "auroc": float(
            sklearn.metrics.roc_auc_score(labels_array, probabilities[:, 1])
        ),
    }


def compute_metrics(eval_prediction: Any) -> dict[str, float]:
    return metrics_from_logits(eval_prediction.predictions, eval_prediction.label_ids)


def unwrap_logits(logits: Any) -> np.ndarray:
    if isinstance(logits, tuple):
        logits = logits[0]
    return np.asarray(logits)


def build_training_arguments(
    *,
    output_dir: Path,
    run_name: str,
    args: argparse.Namespace,
    smoke: bool,
) -> transformers.TrainingArguments:
    signature = inspect.signature(transformers.TrainingArguments.__init__)
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": run_name,
        "learning_rate": float(args.learning_rate),
        "per_device_train_batch_size": int(args.micro_batch_size),
        "per_device_eval_batch_size": int(args.eval_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "num_train_epochs": 1.0 if smoke else float(args.epochs),
        "max_steps": 2 if smoke else -1,
        "logging_steps": 1 if smoke else 25,
        "logging_strategy": "steps",
        "save_strategy": "no" if smoke else "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": False if smoke else True,
        "metric_for_best_model": "mcc",
        "greater_is_better": True,
        "report_to": [],
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "optim": "adamw_torch",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "weight_decay": 0.01,
        "seed": int(args.seed + args.fold_id),
        "data_seed": int(args.seed + args.fold_id),
        "bf16": bool(not args.fp32),
        "fp16": False,
        "tf32": False,
        "gradient_checkpointing": False,
        "save_safetensors": False,
    }
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "steps" if smoke else "epoch"
    else:
        kwargs["evaluation_strategy"] = "steps" if smoke else "epoch"
    if smoke:
        kwargs["eval_steps"] = 2
    if "save_only_model" in signature.parameters:
        kwargs["save_only_model"] = True
    if "include_inputs_for_metrics" in signature.parameters:
        kwargs["include_inputs_for_metrics"] = False
    return transformers.TrainingArguments(**kwargs)


def load_model_and_tokenizer(
    model_path: Path,
    max_length: int,
) -> tuple[transformers.PreTrainedTokenizerBase, torch.nn.Module]:
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        model_max_length=max_length,
        padding_side="right",
        use_fast=True,
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        num_labels=2,
    )
    trainable = 0
    total = 0
    for parameter in model.parameters():
        parameter.requires_grad_(True)
        total += parameter.numel()
        trainable += parameter.numel()
    if trainable != total:
        raise RuntimeError(f"full fine-tuning invariant failed: {trainable} != {total}")
    finetune_dir = model_path.parents[1] / "finetune"
    if finetune_dir.is_dir() and str(finetune_dir) not in sys.path:
        sys.path.insert(0, str(finetune_dir))
    try:
        from train import disable_legacy_triton_flash_attention

        disable_legacy_triton_flash_attention(model)
    except ImportError as error:
        LOGGER.warning("未找到 DNABERT-2 FlashAttention 兼容辅助函数：%s", error)
    print(
        f"DNABERT-2 loaded: total/trainable={total:,}/{trainable:,}; "
        f"tokenizer={type(tokenizer).__name__}",
        flush=True,
    )
    return tokenizer, model


def build_trainer(
    *,
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizerBase,
    training_args: transformers.TrainingArguments,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    collator: SequenceDataCollator,
) -> transformers.Trainer:
    kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
    }
    trainer_signature = inspect.signature(transformers.Trainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        kwargs["processing_class"] = tokenizer
    else:
        kwargs["tokenizer"] = tokenizer
    if not training_args.load_best_model_at_end:
        return transformers.Trainer(**kwargs)
    callback = transformers.EarlyStoppingCallback(
        early_stopping_patience=5,
        early_stopping_threshold=0.0,
    )
    kwargs["callbacks"] = [callback]
    return transformers.Trainer(**kwargs)


def run_fold(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = args.data_dir.expanduser().resolve()
    real = read_csv_frame(data_dir / "real_kfold_pool.csv", "real_kfold_pool.csv")
    test = read_csv_frame(data_dir / "test.csv", "test.csv")
    dev = read_csv_frame(data_dir / "dev.csv", "dev.csv")
    synthetic = None
    if args.mode == "augmented":
        synthetic = read_csv_frame(data_dir / "synthetic_train.csv", "synthetic_train.csv")
    sequence_lengths = {
        int(real["sequence"].str.len().iloc[0]),
        int(dev["sequence"].str.len().iloc[0]),
        int(test["sequence"].str.len().iloc[0]),
    }
    if synthetic is not None:
        sequence_lengths.add(int(synthetic["sequence"].str.len().iloc[0]))
    if len(sequence_lengths) != 1:
        raise ValueError(f"real/dev/test/synthetic 序列长度不一致：{sorted(sequence_lengths)}")
    sequence_length = sequence_lengths.pop()
    train_indices, validation_indices = load_fold_plan(
        args.plan_root,
        args.fold_id,
        len(real),
        data_dir / "real_kfold_pool.csv",
    )
    real_train = real.iloc[train_indices].reset_index(drop=True)
    validation = real.iloc[validation_indices].reset_index(drop=True)
    assert_train_only_provenance(real, synthetic, dev, test)
    if args.smoke_test:
        real_train = balanced_head(real_train, args.smoke_train_rows)
        validation = balanced_head(validation, args.smoke_eval_rows)
        test = balanced_head(test, args.smoke_eval_rows)
    synthetic_rows = 0
    if synthetic is not None:
        if args.smoke_test:
            synthetic = balanced_head(synthetic, args.smoke_synthetic_rows)
        synthetic_rows = len(synthetic)
        training = pd.concat([real_train, synthetic], ignore_index=True)
    else:
        training = real_train
    if sorted(int(value) for value in training["label"].unique()) != [0, 1]:
        raise ValueError("fold training data 未包含两个类别。")
    set_seed(args.seed + args.fold_id)
    if not torch.cuda.is_available():
        raise RuntimeError("DNABERT-2 full fine-tuning 需要可见 CUDA/PPU。")
    device_index = torch.cuda.current_device()
    print(
        f"fold={args.fold_id + 1}/{NUM_FOLDS} mode={args.mode} "
        f"device={device_index}:{torch.cuda.get_device_name(device_index)} "
        f"real_train={len(real_train)} synthetic={synthetic_rows} "
        f"validation={len(validation)} test={len(test)} dev_reserved={len(dev)}",
        flush=True,
    )
    model_path = args.model_path.expanduser().resolve()
    tokenizer, model = load_model_and_tokenizer(model_path, args.max_length)
    train_dataset = TokenizedSequenceDataset(
        training, tokenizer, args.max_length, "tokenize train"
    )
    validation_dataset = TokenizedSequenceDataset(
        validation, tokenizer, args.max_length, "tokenize validation"
    )
    test_dataset = TokenizedSequenceDataset(test, tokenizer, args.max_length, "tokenize test")
    output_dir = args.output_root.expanduser().resolve() / args.mode / f"fold_{args.fold_id + 1}"
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = build_training_arguments(
        output_dir=output_dir / "checkpoints",
        run_name=f"dnabert2_nt_enhancers_wgan_{args.mode}_fold{args.fold_id + 1}",
        args=args,
        smoke=args.smoke_test,
    )
    collator = SequenceDataCollator(tokenizer)
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        collator=collator,
    )
    start_time = time.time()
    train_output = trainer.train()
    raw_validation_metrics = trainer.evaluate(
        eval_dataset=validation_dataset, metric_key_prefix="eval"
    )
    validation_metrics = {
        metric: float(raw_validation_metrics[f"eval_{metric}"])
        for metric in REPORT_METRICS
        if f"eval_{metric}" in raw_validation_metrics
    }
    prediction_output = trainer.predict(test_dataset, metric_key_prefix="test")
    test_logits = unwrap_logits(prediction_output.predictions)
    test_metrics = metrics_from_logits(test_logits, test["label"].to_numpy())
    probabilities = softmax(test_logits)
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        labels=test["label"].to_numpy(dtype=np.int64),
        probabilities=probabilities.astype(np.float32),
        predictions=probabilities.argmax(axis=1).astype(np.int64),
    )
    result = {
        "format": "DNABERT-2 WGAN-GP 4-fold result",
        "mode": args.mode,
        "fold_id_zero_based": int(args.fold_id),
        "fold_number_one_based": int(args.fold_id + 1),
        "device": str(torch.cuda.get_device_name(device_index)),
        "data_dir": str(data_dir),
        "model_path": str(model_path),
        "real_train_rows": int(len(real_train)),
        "synthetic_train_rows": int(synthetic_rows),
        "effective_train_rows": int(len(training)),
        "validation_rows": int(len(validation)),
        "reserved_dev_rows": int(len(dev)),
        "test_rows": int(len(test)),
        "training_config": {
            "full_parameter_finetuning": True,
            "learning_rate": float(args.learning_rate),
            "effective_batch_size": int(args.batch_size),
            "per_device_train_batch_size": int(args.micro_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "max_epochs": 1 if args.smoke_test else int(args.epochs),
            "early_stopping_patience": 5,
            "max_length_tokens": int(args.max_length),
            "sequence_length_bp": int(sequence_length),
            "bf16": bool(not args.fp32),
            "seed": int(args.seed + args.fold_id),
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "best_model_checkpoint": (
            str(trainer.state.best_model_checkpoint)
            if trainer.state.best_model_checkpoint
            else None
        ),
        "train_runtime_seconds": float(time.time() - start_time),
        "train_loss": (
            float(train_output.training_loss)
            if getattr(train_output, "training_loss", None) is not None
            else None
        ),
        "test_predictions": str(output_dir / "test_predictions.npz"),
    }
    atomic_write_json(output_dir / "fold_result.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    del trainer, model, tokenizer, train_dataset, validation_dataset, test_dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def aggregate_metric_records(records: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not records:
        raise ValueError("没有 fold 结果可聚合。")
    metrics = [metric for metric in REPORT_METRICS if all(metric in record for record in records)]
    output: dict[str, dict[str, float]] = {}
    for metric in metrics:
        values = np.asarray(
            [float(record[metric]) for record in records if metric in record],
            dtype=np.float64,
        )
        standard_deviation = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        output[metric] = {
            "mean": float(values.mean()),
            "std": standard_deviation,
            "sem": float(standard_deviation / math.sqrt(len(values))),
            "n_folds": int(len(values)),
        }
    return output


def aggregate_mode(output_root: Path, mode: str) -> dict[str, Any]:
    fold_results = []
    probability_arrays = []
    labels_reference = None
    for fold_id in tqdm(range(NUM_FOLDS), desc=f"聚合 {mode}", unit="fold"):
        fold_dir = output_root / mode / f"fold_{fold_id + 1}"
        result_path = fold_dir / "fold_result.json"
        prediction_path = fold_dir / "test_predictions.npz"
        if not result_path.is_file() or not prediction_path.is_file():
            raise FileNotFoundError(f"{mode} fold {fold_id + 1} 结果不完整：{fold_dir}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if int(result["fold_id_zero_based"]) != fold_id:
            raise ValueError(f"{result_path} fold id 不一致。")
        fold_results.append(result)
        with np.load(prediction_path) as prediction:
            labels = prediction["labels"].astype(np.int64)
            probabilities = prediction["probabilities"].astype(np.float64)
        if labels_reference is None:
            labels_reference = labels
        elif not np.array_equal(labels_reference, labels):
            raise ValueError("各 fold test labels 不一致。")
        probability_arrays.append(probabilities)
    ensemble_probabilities = np.mean(np.stack(probability_arrays, axis=0), axis=0)
    ensemble_metrics = metrics_from_logits(
        np.log(np.clip(ensemble_probabilities, 1e-12, 1.0)),
        labels_reference,
    )
    test_records = [result["test_metrics"] for result in fold_results]
    validation_records = [result["validation_metrics"] for result in fold_results]
    summary = {
        "format": "DNABERT-2 WGAN-GP 4-fold aggregate",
        "mode": mode,
        "fold_count": NUM_FOLDS,
        "folds": fold_results,
        "validation_metrics": aggregate_metric_records(validation_records),
        "test_metrics": aggregate_metric_records(test_records),
        "test_ensemble_metrics": ensemble_metrics,
        "test_ensemble_note": "四个 fold 的 soft probability 平均后在固定真实 test 上计算。",
    }
    atomic_write_json(output_root / f"{mode}_cross_validation_summary.json", summary)
    np.savez_compressed(
        output_root / f"{mode}_ensemble_test_predictions.npz",
        labels=labels_reference,
        probabilities=ensemble_probabilities.astype(np.float32),
        predictions=ensemble_probabilities.argmax(axis=1).astype(np.int64),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return summary


def aggregate_all(output_root: Path) -> dict[str, Any]:
    baseline = aggregate_mode(output_root, "baseline")
    augmented = aggregate_mode(output_root, "augmented")
    comparison = {
        "format": "DNABERT-2 baseline versus WGAN-GP augmentation",
        "baseline": {
            "test_metrics": baseline["test_metrics"],
            "test_ensemble_metrics": baseline["test_ensemble_metrics"],
        },
        "augmentation": {
            "test_metrics": augmented["test_metrics"],
            "test_ensemble_metrics": augmented["test_ensemble_metrics"],
        },
        "delta_augmentation_minus_baseline": {
            metric: {
                "mean_delta": float(
                    augmented["test_metrics"][metric]["mean"]
                    - baseline["test_metrics"][metric]["mean"]
                ),
                "ensemble_delta": float(
                    augmented["test_ensemble_metrics"][metric]
                    - baseline["test_ensemble_metrics"][metric]
                ),
            }
            for metric in ("accuracy", "precision", "recall", "f1", "mcc", "auroc")
        },
    }
    atomic_write_json(output_root / "final_comparison.json", comparison)
    print(json.dumps(comparison, indent=2, ensure_ascii=False, sort_keys=True))
    return comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="生成 group-aware 4-fold 计划。")
    plan_parser.add_argument("--data-dir", type=Path, required=True)
    plan_parser.add_argument("--output-root", type=Path, required=True)
    plan_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    run_parser = subparsers.add_parser("run", help="运行一个 baseline/augmented fold。")
    run_parser.add_argument("--mode", choices=("baseline", "augmented"), required=True)
    run_parser.add_argument("--data-dir", type=Path, required=True)
    run_parser.add_argument("--model-path", type=Path, required=True)
    run_parser.add_argument("--plan-root", type=Path, required=True)
    run_parser.add_argument("--output-root", type=Path, required=True)
    run_parser.add_argument("--fold-id", type=int, required=True)
    run_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run_parser.add_argument("--learning-rate", type=float, default=2e-5)
    run_parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="每个 fold 的 effective train batch size。",
    )
    run_parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=8,
        help="单卡每次 forward 的 train micro-batch，用梯度累积达到 batch-size。",
    )
    run_parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=8,
        help="梯度累积步数；必须满足 micro-batch * steps = batch-size。",
    )
    run_parser.add_argument("--eval-batch-size", type=int, default=32)
    run_parser.add_argument("--epochs", type=int, default=1000)
    run_parser.add_argument("--max-length", type=int, default=512)
    run_parser.add_argument("--fp32", action="store_true")
    run_parser.add_argument("--smoke-test", action="store_true")
    run_parser.add_argument("--smoke-train-rows", type=int, default=64)
    run_parser.add_argument("--smoke-synthetic-rows", type=int, default=64)
    run_parser.add_argument("--smoke-eval-rows", type=int, default=32)

    aggregate_parser = subparsers.add_parser("aggregate", help="聚合四 fold 的 baseline 或 augmentation 结果。")
    aggregate_parser.add_argument("--output-root", type=Path, required=True)
    aggregate_parser.add_argument(
        "--mode",
        choices=("augmented", "baseline", "all"),
        default="augmented",
        help="默认只聚合 augmented；all 才会要求 baseline 结果也存在。",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    if args.command == "plan":
        data_dir = args.data_dir.expanduser().resolve()
        real = read_csv_frame(data_dir / "real_kfold_pool.csv", "real_kfold_pool.csv")
        splits = make_group_stratified_splits(
            real["sequence"].tolist(),
            real["label"].tolist(),
            num_folds=NUM_FOLDS,
            seed=args.seed,
        )
        save_fold_plan(
            data_dir=data_dir,
            output_root=args.output_root.expanduser().resolve(),
            real=real,
            splits=splits,
            seed=args.seed,
        )
        return
    if args.command == "run":
        if args.fold_id < 0 or args.fold_id >= NUM_FOLDS:
            raise ValueError(f"fold-id 必须在 [0,{NUM_FOLDS - 1}]。")
        if args.batch_size < 1 or args.micro_batch_size < 1 or args.gradient_accumulation_steps < 1:
            raise ValueError("batch-size/micro-batch-size/gradient-accumulation-steps 必须为正数。")
        if args.micro_batch_size * args.gradient_accumulation_steps != args.batch_size:
            raise ValueError(
                "必须满足 micro-batch-size * gradient-accumulation-steps = batch-size，"
                f"当前为 {args.micro_batch_size} * {args.gradient_accumulation_steps} != {args.batch_size}。"
            )
        run_fold(args)
        return
    if args.command == "aggregate":
        output_root = args.output_root.expanduser().resolve()
        if args.mode == "all":
            aggregate_all(output_root)
        else:
            aggregate_mode(output_root, args.mode)
        return
    raise AssertionError(f"未知命令：{args.command}")


if __name__ == "__main__":
    main()
