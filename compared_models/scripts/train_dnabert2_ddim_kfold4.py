#!/usr/bin/env python3
"""Four-fold DNABERT-2 fine-tuning for DDIM train-only augmentation.

Each fold is split only over ``real_kfold_pool.csv``.  All rows from
``synthetic_train.csv`` are appended to that fold's training set, while the
validation partition and the fixed official test set remain real-only.  The
entry point deliberately does not alter the repository's existing 10-fold
DNABERT-2 engines.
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
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import sklearn.metrics
import torch
import transformers
from sklearn.model_selection import KFold
from torch.utils.data import Dataset
from tqdm.auto import tqdm


LOGGER = logging.getLogger("dnabert2_ddim_kfold4")
TASK_NAME = "H3K4me1"
SEQUENCE_LENGTH = 1000
NUM_FOLDS = 4
SEED = 42

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
FINETUNE_DIR = REPO_ROOT / "compared_models" / "models" / "DNABERT_2" / "finetune"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))
from train import disable_legacy_triton_flash_attention  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one fold or aggregate four folds of DNABERT-2 DDIM augmentation."
    )
    parser.add_argument("--mode", choices=("train", "aggregate"), default="train")
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=False)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-train-epochs", type=float, default=100.0)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    rank = int(os.environ.get("RANK", "0"))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s | rank={rank} | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_key(sequence: str) -> str:
    sequence = sequence.upper()
    reverse_complement = sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    return min(sequence, reverse_complement)


def normalize_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    columns = [str(column).lstrip("\ufeff").strip() for column in frame.columns]
    frame = frame.copy()
    frame.columns = columns
    missing = sorted({"sequence", "label"} - set(frame.columns))
    if missing:
        raise ValueError(f"{source} 缺少列: {missing}")
    frame = frame.loc[:, ["sequence", "label"]].copy()
    frame["sequence"] = frame["sequence"].astype(str).str.strip().str.upper()
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not labels.mod(1).eq(0).all():
        raise ValueError(f"{source} label 不是整数。")
    frame["label"] = labels.astype(np.int64)
    if set(frame["label"].unique().tolist()) != {0, 1}:
        raise ValueError(f"{source} label 必须恰好为 0/1。")
    if not frame["sequence"].str.len().eq(SEQUENCE_LENGTH).all():
        raise ValueError(f"{source} 序列长度必须为 {SEQUENCE_LENGTH}。")
    if (~frame["sequence"].str.fullmatch(r"[ACGT]+")).any():
        raise ValueError(f"{source} 含 A/C/G/T 之外的字符。")
    return frame.reset_index(drop=True)


def load_artifacts(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    data_path = data_path.expanduser().resolve()
    required_files = ("real_kfold_pool.csv", "synthetic_train.csv", "test.csv", "conversion_summary.json")
    for name in required_files:
        if not (data_path / name).is_file():
            raise FileNotFoundError(f"缺少增强数据 artifact: {data_path / name}")
    summary = json.loads((data_path / "conversion_summary.json").read_text(encoding="utf-8"))
    integrity = summary.get("integrity", {})
    expected_flags = {
        "kfold_pool_only_real_nt": True,
        "synthetic_only_in_fold_train": True,
        "validation_and_test_only_real_nt": True,
        "synthetic_balanced_binary_labels": True,
    }
    mismatches = {name: integrity.get(name) for name, value in expected_flags.items() if integrity.get(name) is not value}
    if mismatches:
        raise ValueError(f"增强数据 provenance 标志不符合要求: {mismatches}")
    pool = normalize_frame(pd.read_csv(data_path / "real_kfold_pool.csv"), "real_kfold_pool.csv")
    synthetic = normalize_frame(pd.read_csv(data_path / "synthetic_train.csv"), "synthetic_train.csv")
    test = normalize_frame(pd.read_csv(data_path / "test.csv"), "test.csv")
    if len(synthetic) == 0 or len(synthetic) % 2:
        raise ValueError("synthetic_train.csv 必须为正偶数行。")
    counts = synthetic["label"].value_counts().sort_index().to_dict()
    if counts != {0: len(synthetic) // 2, 1: len(synthetic) // 2}:
        raise ValueError(f"synthetic_train.csv 必须两类等量，实际为 {counts}。")
    pool_keys = {canonical_key(sequence) for sequence in tqdm(pool["sequence"], desc="校验真实池", unit="seq", leave=False)}
    synthetic_keys = {canonical_key(sequence) for sequence in tqdm(synthetic["sequence"], desc="校验 synthetic", unit="seq", leave=False)}
    test_keys = {canonical_key(sequence) for sequence in tqdm(test["sequence"], desc="校验真实 test", unit="seq", leave=False)}
    if len(synthetic_keys) != len(synthetic):
        raise ValueError("synthetic_train.csv 中存在重复或反向互补重复序列。")
    if pool_keys & synthetic_keys or test_keys & synthetic_keys:
        raise ValueError("synthetic 与真实 train/test 存在序列或反向互补重叠。")
    declared_folds = summary.get("training_profile", {}).get("total_folds")
    if declared_folds not in (None, NUM_FOLDS):
        raise ValueError(f"数据元数据声明的折数为 {declared_folds}，不是 4。")
    return pool, synthetic, test, summary


def smoke_subset(frame: pd.DataFrame, rows: int, source: str) -> pd.DataFrame:
    per_class = max(1, rows // 2)
    pieces = [frame.loc[frame["label"].eq(label)].head(per_class) for label in (0, 1)]
    subset = pd.concat(pieces, ignore_index=True).head(rows)
    if set(subset["label"].unique().tolist()) != {0, 1}:
        raise ValueError(f"smoke {source} 未保留两个类别。")
    return subset.reset_index(drop=True)


class RawSequenceDataset(Dataset):
    def __init__(self, sequences: Sequence[str], labels: Sequence[int]):
        if len(sequences) != len(labels):
            raise ValueError("sequence/label 数量不一致。")
        self.sequences = list(sequences)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"sequence": self.sequences[index], "labels": int(self.labels[index])}


class TokenizeCollator:
    def __init__(self, tokenizer: transformers.PreTrainedTokenizerBase, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, instances: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        sequences = [str(instance["sequence"]) for instance in instances]
        tokenized = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": torch.tensor([int(instance["labels"]) for instance in instances], dtype=torch.long),
        }


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[:, None]
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(logits)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def unwrap_logits(predictions: Any) -> np.ndarray:
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    return np.asarray(predictions)


def metrics_from_probabilities(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    predicted = np.argmax(probabilities, axis=-1).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    return {
        "mcc": float(sklearn.metrics.matthews_corrcoef(labels, predicted)),
        "accuracy": float(sklearn.metrics.accuracy_score(labels, predicted)),
        "f1": float(sklearn.metrics.f1_score(labels, predicted, average="macro", zero_division=0)),
        "auroc": float(sklearn.metrics.roc_auc_score(labels, probabilities[:, 1])),
    }


def compute_metrics(eval_prediction: Any) -> dict[str, float]:
    return metrics_from_probabilities(softmax(unwrap_logits(eval_prediction.predictions)), eval_prediction.label_ids)


def preprocess_logits_for_metrics(logits: Any, _: torch.Tensor) -> torch.Tensor:
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits


class PlateauTrainer(transformers.Trainer):
    """Step ReduceLROnPlateau on validation MCC while retaining HF Trainer."""

    def _evaluate(self, trial: Any, ignore_keys_for_eval: Any, skip_scheduler: bool = False) -> dict[str, float]:
        metrics = super()._evaluate(trial, ignore_keys_for_eval, skip_scheduler=True)
        if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) and not skip_scheduler:
            metric_name = "eval_mcc"
            if metric_name not in metrics:
                raise KeyError(f"validation metrics 缺少 {metric_name}: {sorted(metrics)}")
            self.lr_scheduler.step(metrics[metric_name])
        return metrics


def load_tokenizer(model_path: Path, max_length: int) -> transformers.PreTrainedTokenizerBase:
    return transformers.AutoTokenizer.from_pretrained(
        str(model_path),
        model_max_length=max_length,
        padding_side="right",
        use_fast=True,
        trust_remote_code=True,
        local_files_only=True,
    )


def load_model(model_path: Path) -> torch.nn.Module:
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        num_labels=2,
        trust_remote_code=True,
        local_files_only=True,
    )
    disable_legacy_triton_flash_attention(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model


def make_training_args(args: argparse.Namespace, fold_dir: Path) -> transformers.TrainingArguments:
    smoke = bool(args.smoke_test)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    data_parallel_devices = (
        torch.cuda.device_count() if world_size == 1 and torch.cuda.is_available() else 1
    )
    parallel_factor = world_size * data_parallel_devices
    if (
        args.train_batch_size % parallel_factor
        or args.eval_batch_size % parallel_factor
    ):
        raise ValueError(
            "全局 train/eval batch size 必须能被当前并行设备数整除。"
        )
    fields = transformers.TrainingArguments.__dataclass_fields__
    kwargs: dict[str, Any] = {
        "output_dir": str(fold_dir),
        "run_name": f"dnabert2_ddim_h3k4me1_fold_{args.fold_id + 1}",
        "overwrite_output_dir": args.overwrite,
        "do_train": True,
        "do_eval": True,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.train_batch_size // parallel_factor,
        "per_device_eval_batch_size": args.eval_batch_size // parallel_factor,
        "gradient_accumulation_steps": 1,
        "optim": "adamw_torch",
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "lr_scheduler_type": "reduce_lr_on_plateau",
        "lr_scheduler_kwargs": {"patience": 1, "factor": 0.5, "mode": "max"},
        "warmup_steps": 0,
        "warmup_ratio": 0.0,
        "num_train_epochs": 1.0 if smoke else args.num_train_epochs,
        "max_steps": 2 if smoke else -1,
        "eval_strategy": "epoch",
        "save_strategy": "no" if smoke else "epoch",
        "logging_strategy": "steps",
        "logging_steps": 1 if smoke else 10,
        "load_best_model_at_end": not smoke,
        "metric_for_best_model": "mcc",
        "greater_is_better": True,
        "save_total_limit": 1,
        "seed": args.seed + args.fold_id,
        "data_seed": args.seed,
        "bf16": True,
        "fp16": False,
        "tf32": False,
        "gradient_checkpointing": False,
        "dataloader_num_workers": args.num_workers,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "report_to": [],
        "disable_tqdm": False,
        "save_safetensors": False,
        "local_rank": local_rank,
    }
    if world_size > 1:
        kwargs["ddp_backend"] = "nccl"
        kwargs["ddp_find_unused_parameters"] = False
    if "eval_strategy" not in fields:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "lr_scheduler_kwargs" not in fields:
        kwargs.pop("lr_scheduler_kwargs", None)
    if "save_safetensors" not in fields:
        kwargs.pop("save_safetensors", None)
    if "save_only_model" in fields:
        kwargs["save_only_model"] = True
    return transformers.TrainingArguments(**kwargs)


def build_trainer(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizerBase,
    training_args: transformers.TrainingArguments,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    collator: TokenizeCollator,
    patience: int,
) -> transformers.Trainer:
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
        "preprocess_logits_for_metrics": preprocess_logits_for_metrics,
    }
    signature = inspect.signature(transformers.Trainer.__init__)
    if "processing_class" in signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if training_args.load_best_model_at_end:
        trainer_kwargs["callbacks"] = [transformers.EarlyStoppingCallback(early_stopping_patience=patience)]
    return PlateauTrainer(**trainer_kwargs)


def move_to_process_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("DNABERT-2 formal run requires the remote PPU/CUDA environment.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= local_rank < torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} 超出可见设备数 {torch.cuda.device_count()}。"
        )
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def train_one_fold(args: argparse.Namespace) -> None:
    if not 0 <= args.fold_id < NUM_FOLDS:
        raise ValueError("fold-id 必须位于 0..3。")
    if args.model_path is None:
        raise ValueError("train 模式必须提供 --model-path。")
    device = move_to_process_gpu()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    data_parallel_devices = torch.cuda.device_count() if world_size == 1 else 1
    parallel_factor = world_size * data_parallel_devices
    data_path = args.data_path.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    fold_dir = output_root / f"fold_{args.fold_id + 1}"
    success_path = fold_dir / "SUCCESS"
    if success_path.exists() and not args.overwrite:
        LOGGER.info("fold %d 已存在 SUCCESS，跳过。", args.fold_id + 1)
        return
    fold_dir.mkdir(parents=True, exist_ok=True)
    pool, synthetic, test, source_summary = load_artifacts(data_path)
    if args.smoke_test:
        pool = smoke_subset(pool, min(len(pool), 256), "real_kfold_pool")
        synthetic = smoke_subset(synthetic, min(len(synthetic), 64), "synthetic_train")
        test = smoke_subset(test, min(len(test), 128), "test")

    splitter = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=args.seed)
    splits = list(splitter.split(np.arange(len(pool))))
    train_indices, validation_indices = splits[args.fold_id]
    real_train = pool.iloc[train_indices]
    validation = pool.iloc[validation_indices]
    train = pd.concat([real_train, synthetic], ignore_index=True)

    synthetic_keys = {canonical_key(sequence) for sequence in synthetic["sequence"]}
    if synthetic_keys & {canonical_key(sequence) for sequence in validation["sequence"]}:
        raise RuntimeError("synthetic 泄漏到 validation。")
    if synthetic_keys & {canonical_key(sequence) for sequence in test["sequence"]}:
        raise RuntimeError("synthetic 泄漏到 test。")
    if rank == 0:
        LOGGER.info(
            "fold=%d train_real=%d train_synthetic=%d validation_real=%d "
            "test_real=%d device=%s world_size=%d data_parallel_devices=%d "
            "global_train_batch=%d "
            "per_device_train_batch=%d",
            args.fold_id + 1,
            len(real_train),
            len(synthetic),
            len(validation),
            len(test),
            device,
            world_size,
            data_parallel_devices,
            args.train_batch_size,
            args.train_batch_size // parallel_factor,
        )

    set_seed(args.seed + args.fold_id)
    model_path = args.model_path.expanduser().resolve()
    tokenizer = load_tokenizer(model_path, args.max_length)
    model = load_model(model_path).to(device)
    collator = TokenizeCollator(tokenizer, args.max_length)
    train_dataset = RawSequenceDataset(train["sequence"].tolist(), train["label"].tolist())
    validation_dataset = RawSequenceDataset(validation["sequence"].tolist(), validation["label"].tolist())
    test_dataset = RawSequenceDataset(test["sequence"].tolist(), test["label"].tolist())
    training_args = make_training_args(args, fold_dir)
    trainer = build_trainer(
        model,
        tokenizer,
        training_args,
        train_dataset,
        validation_dataset,
        collator,
        args.early_stopping_patience,
    )
    train_result = trainer.train()
    validation_metrics = trainer.evaluate(eval_dataset=validation_dataset, metric_key_prefix="validation")
    prediction = trainer.predict(test_dataset, metric_key_prefix="test")
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        probabilities = softmax(unwrap_logits(prediction.predictions))
        test_metrics = metrics_from_probabilities(probabilities, prediction.label_ids)
        np.savez_compressed(
            fold_dir / "test_predictions.npz",
            labels=np.asarray(prediction.label_ids, dtype=np.int64),
            probabilities=probabilities.astype(np.float32),
        )
        result = {
            "fold_id_zero_based": int(args.fold_id),
            "fold_number_one_based": int(args.fold_id + 1),
            "test_mcc": float(test_metrics["mcc"]),
            "validation_mcc_at_end": float(
                validation_metrics.get("validation_mcc", float("nan"))
            ),
            "train_real_rows": int(len(real_train)),
            "train_synthetic_rows": int(len(synthetic)),
            "validation_real_rows": int(len(validation)),
            "test_real_rows": int(len(test)),
            "learning_rate": float(args.learning_rate),
            "train_batch_size": int(args.train_batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "batch_size_scope": "global",
            "per_device_train_batch_size": int(
                args.train_batch_size // parallel_factor
            ),
            "per_device_eval_batch_size": int(
                args.eval_batch_size // parallel_factor
            ),
            "world_size": int(world_size),
            "data_parallel_devices": int(data_parallel_devices),
            "num_folds": NUM_FOLDS,
            "seed": int(args.seed),
            "smoke_test": bool(args.smoke_test),
            "train_runtime_seconds": float(
                getattr(train_result, "metrics", {}).get("train_runtime", float("nan"))
            ),
            "data_conversion_summary_sha256": sha256_file(
                data_path / "conversion_summary.json"
            ),
            "data_integrity": source_summary.get("integrity", {}),
        }
        (fold_dir / "fold_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        success_path.write_text("completed\n", encoding="utf-8")
        LOGGER.info("fold=%d test_mcc=%.6f", args.fold_id + 1, test_metrics["mcc"])
    trainer.accelerator.wait_for_everyone()


def aggregate(args: argparse.Namespace) -> None:
    output_root = args.output_root.expanduser().resolve()
    values: list[float] = []
    for fold_id in range(NUM_FOLDS):
        result_path = output_root / f"fold_{fold_id + 1}" / "fold_result.json"
        success_path = output_root / f"fold_{fold_id + 1}" / "SUCCESS"
        if not success_path.is_file() or not result_path.is_file():
            raise FileNotFoundError(f"fold {fold_id + 1} 尚未完成。")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        values.append(float(result["test_mcc"]))
    values_array = np.asarray(values, dtype=np.float64)
    sample_std = float(np.std(values_array, ddof=1))
    summary = {
        "test_mcc": float(np.mean(values_array)),
        "test_mcc_se": float(sample_std / math.sqrt(NUM_FOLDS)),
        "fold_test_mcc": values,
        "num_folds": NUM_FOLDS,
        "metric": "Matthews correlation coefficient",
        "se_definition": "sample standard deviation / sqrt(4)",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "cross_validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"test_mcc": summary["test_mcc"], "test_mcc_se": summary["test_mcc_se"]}, ensure_ascii=False))


def main() -> None:
    args = parse_args()
    configure_logging()
    if args.mode == "aggregate":
        aggregate(args)
        return
    if args.train_batch_size <= 0 or args.eval_batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch size 必须为正，num-workers 不能为负。")
    train_one_fold(args)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGGER.exception("DNABERT-2 DDIM fold 运行失败。")
        raise
