#!/usr/bin/env python
"""Fine-tune DNABERT-2 with GENERator-aligned revised-NT cross-validation."""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
from string import Formatter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import sklearn.metrics
import torch
import torch.distributed as dist
import transformers
from packaging.version import Version
from sklearn.model_selection import KFold
from torch.utils.data import ConcatDataset, Dataset, Subset
from tqdm.auto import tqdm
from transformers.trainer_callback import ExportableState

try:
    from train import (
        BestOnlyCheckpointCallback,
        DataArguments,
        DataCollatorForSupervisedDataset,
        ModelArguments,
        SupervisedDataset,
        TrainingArguments as BaseTrainingArguments,
        disable_legacy_triton_flash_attention,
        safe_save_model_for_hf_trainer,
    )
except ImportError:  # pragma: no cover - supports importing as a package
    from .train import (
        BestOnlyCheckpointCallback,
        DataArguments,
        DataCollatorForSupervisedDataset,
        ModelArguments,
        SupervisedDataset,
        TrainingArguments as BaseTrainingArguments,
        disable_legacy_triton_flash_attention,
        safe_save_model_for_hf_trainer,
    )


LOGGER = logging.getLogger(__name__)
MIN_TRANSFORMERS_VERSION = Version("4.49.0")
DNA_COMPLEMENT = str.maketrans(
    "ACGTRYSWKMBDHVN",
    "TGCAYRSWMKVHDBN",
)
AGGREGATED_METRIC_SUFFIXES = (
    "loss",
    "accuracy",
    "f1",
    "mcc",
    "precision",
    "recall",
)
SUPPORTED_LEARNING_RATES = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3)
SUPPORTED_TRAIN_BATCH_SIZES = (64, 128, 256, 512)
DNABERT2_REMOTE_CODE_FILES = (
    "configuration_bert.py",
    "bert_layers.py",
    "bert_padding.py",
    "flash_attn_triton.py",
)
EXPERIMENT_ENTRY_PROVENANCE: Optional[Dict[str, str]] = None


@dataclass
class GeneratorProtocolTrainingArguments(BaseTrainingArguments):
    """Training defaults from GENERator's paper and downstream configuration."""

    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.95)
    weight_decay: float = field(default=0.1)
    learning_rate: float = field(default=1e-4)
    per_device_train_batch_size: int = field(default=64)
    per_device_eval_batch_size: int = field(default=64)
    gradient_accumulation_steps: int = field(default=1)
    lr_scheduler_type: str = field(default="reduce_lr_on_plateau")
    lr_scheduler_kwargs: Union[dict[str, Any], str, None] = field(
        default_factory=lambda: {
            "patience": 1,
            "factor": 0.5,
            "mode": "max",
        }
    )
    warmup_steps: int = field(default=0)
    warmup_ratio: float = field(default=0.0)
    num_train_epochs: float = field(default=1000.0)
    max_grad_norm: float = field(default=1.0)
    gradient_checkpointing: bool = field(default=False)
    eval_strategy: str = field(default="epoch")
    save_strategy: str = field(default="epoch")
    logging_strategy: str = field(default="steps")
    logging_steps: float = field(default=10)
    load_best_model_at_end: bool = field(default=True)
    metric_for_best_model: str = field(default="mcc")
    greater_is_better: bool = field(default=True)
    save_total_limit: int = field(default=1)
    data_seed: Optional[int] = field(default=42)
    report_to: Union[None, str, List[str]] = field(default="none")
    dataloader_num_workers: int = field(default=4)
    dataloader_pin_memory: bool = field(default=True)
    early_stopping_patience: int = field(
        default=5,
        metadata={"help": "Number of validation calls without MCC improvement."},
    )
    embedding_noise_std: float = field(
        default=0.0,
        metadata={
            "help": (
                "Standard deviation of zero-mean Gaussian noise added to encoder "
                "input embeddings during training only. Noise is freshly sampled "
                "for every training forward pass; 0 disables it."
            )
        },
    )


@dataclass
class CrossValidationArguments:
    """Configuration for the paper's 10-fold split and train-only augmentation."""

    total_folds: int = field(
        default=10,
        metadata={"help": "Number of folds used to construct the full split."},
    )
    selected_fold_count: int = field(
        default=10,
        metadata={
            "help": (
                "Number of folds trained. Keep 10 for exact paper alignment; a smaller "
                "value is a compute-reduced sampled-fold experiment."
            )
        },
    )
    fold_seed: int = field(
        default=42,
        metadata={"help": "Seed for KFold shuffling and fold sampling."},
    )
    selected_fold_ids: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional comma-separated zero-based fold IDs. If omitted, folds are "
                "sampled reproducibly from all folds."
            )
        },
    )
    merge_train_and_dev: bool = field(
        default=True,
        metadata={
            "help": (
                "For real-only data, merge train.csv and dev.csv before KFold. An "
                "augmented manifest instead supplies real_kfold_pool.csv in source order."
            )
        },
    )
    real_kfold_pool_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional verified real-only KFold pool in original source order. "
                "Relative paths are resolved under data_path. This is mutually "
                "exclusive with synthetic_train_file and does not add any rows."
            )
        },
    )
    synthetic_train_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional two-column synthetic CSV. Relative paths are resolved under "
                "data_path and its rows are appended only to every fold's training subset."
            )
        },
    )
    fold_model_name_or_path_template: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional per-fold initialization template for two-stage training. "
                "It must contain {fold_id} (zero-based) or {fold_number} (one-based). "
                "Only model weights are loaded; optimizer and scheduler state start fresh."
            )
        },
    )
    reinitialize_classifier_head: bool = field(
        default=False,
        metadata={
            "help": (
                "After loading each fold-specific model, reinitialize only its linear "
                "sequence-classification head for a fresh fine-tuning task. Encoder "
                "weights remain loaded from the fold model."
            )
        },
    )
    dry_run: bool = field(
        default=False,
        metadata={"help": "Prepare and save the fold plan without loading a model."},
    )
    resume_kfold: bool = field(
        default=False,
        metadata={
            "help": (
                "Reuse completed fold artifacts and resume an interrupted fold from "
                "its newest Trainer checkpoint."
            )
        },
    )
    strict_resume_compatibility: bool = field(
        default=False,
        metadata={
            "help": (
                "When resuming, require an exact manifest match for data digests, "
                "fold indices, model weights, seeds, and training hyperparameters."
            )
        },
    )
    max_fold_restarts: int = field(
        default=2,
        metadata={
            "help": (
                "Maximum number of deterministic fresh-model restarts when a fold "
                "collapses. The initial attempt is not counted as a restart."
            )
        },
    )
    fold_attempt_seed_start: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Optional model-training seed for the first fold attempt. This lets "
                "collapse retries continue from a later seed without changing the "
                "fixed KFold/data seed. Subsequent attempts increment it by one."
            )
        },
    )
    early_stop_hard_collapsed_attempt: bool = field(
        default=False,
        metadata={
            "help": (
                "Stop an attempt at its first evaluation with non-positive MCC and "
                "single-class predictions, then continue to the next configured seed."
            )
        },
    )
    collapse_mcc_threshold: float = field(
        default=0.0,
        metadata={
            "help": (
                "A fold whose best validation MCC is at or below this value is "
                "considered collapsed and restarted."
            )
        },
    )
    collapse_min_class_fraction: float = field(
        default=0.0,
        metadata={
            "help": (
                "A fold whose least-predicted validation class has a fraction below "
                "this value is considered near-collapsed and restarted."
            )
        },
    )


@dataclass
class LoadedDatasets:
    """Tokenized real splits plus optional train-only synthetic augmentation."""

    fold_pool: Dataset
    test: Optional[SupervisedDataset]
    synthetic_train: Optional[SupervisedDataset]
    pool_labels: List[int]
    pool_group_keys: List[str]
    pool_part_sizes: Dict[str, int]
    synthetic_labels: List[int]
    synthetic_group_keys: List[str]
    summary: Dict[str, Any]


def _unwrap_predictions(predictions: Any) -> np.ndarray:
    """Return the primary prediction array from Trainer output."""
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    return np.asarray(predictions)


def _label_ids_from_predictions(predictions: Any) -> np.ndarray:
    """Convert logits or already-preprocessed predictions to class IDs."""
    predictions_array = _unwrap_predictions(predictions)
    if predictions_array.ndim > 1:
        predictions_array = np.argmax(predictions_array, axis=-1)
    return predictions_array.reshape(-1)


def calculate_classification_metrics(
    predictions: Any,
    labels: np.ndarray,
) -> Dict[str, float]:
    """Calculate classification metrics with MCC as the main metric."""
    predicted_labels = _label_ids_from_predictions(predictions)
    labels = np.asarray(labels).reshape(-1)
    valid_mask = labels != -100
    valid_predictions = predicted_labels[valid_mask]
    valid_labels = labels[valid_mask]
    label_values = np.unique(valid_labels)
    prediction_fractions = [
        float(np.mean(valid_predictions == label)) for label in label_values
    ]
    return {
        "accuracy": float(
            sklearn.metrics.accuracy_score(valid_labels, valid_predictions)
        ),
        "f1": float(
            sklearn.metrics.f1_score(
                valid_labels,
                valid_predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "mcc": float(
            sklearn.metrics.matthews_corrcoef(valid_labels, valid_predictions)
        ),
        "precision": float(
            sklearn.metrics.precision_score(
                valid_labels,
                valid_predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall": float(
            sklearn.metrics.recall_score(
                valid_labels,
                valid_predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "predicted_class_count": int(len(np.unique(valid_predictions))),
        "prediction_min_class_fraction": min(prediction_fractions),
    }


def compute_metrics(eval_prediction: Any) -> Dict[str, float]:
    """Hugging Face Trainer metric callback."""
    predictions, labels = eval_prediction
    return calculate_classification_metrics(predictions, labels)


def preprocess_logits_for_metrics(
    logits: Union[torch.Tensor, Tuple[torch.Tensor, Any]],
    _: torch.Tensor,
) -> torch.Tensor:
    """Keep only class IDs during validation to reduce host-memory transfers."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.argmax(logits, dim=-1)


def _enum_value(value: Any) -> str:
    """Normalize Enum-like TrainingArguments values for validation."""
    return str(getattr(value, "value", value))


def validate_runtime_version() -> None:
    """Require the Transformers scheduler interface used by this script."""
    installed_version = Version(transformers.__version__)
    if installed_version < MIN_TRANSFORMERS_VERSION:
        raise RuntimeError(
            "train_nt_kfold.py requires transformers>="
            f"{MIN_TRANSFORMERS_VERSION}; found {installed_version}. "
            "Use the project's visualdna environment (currently 4.56.2)."
        )


def validate_protocol_arguments(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: GeneratorProtocolTrainingArguments,
    cv_args: CrossValidationArguments,
) -> None:
    """Reject settings outside the invariant protocol and declared sweep ranges."""
    if not data_args.data_path:
        raise ValueError("--data_path is required.")
    if model_args.use_lora:
        raise ValueError("This protocol requires full fine-tuning; --use_lora must be False.")
    if data_args.kmer != -1:
        raise ValueError("DNABERT-2 must use its native tokenizer; --kmer must be -1.")
    if cv_args.total_folds != 10:
        raise ValueError("The GENERator paper protocol requires --total_folds 10.")
    if not 1 <= cv_args.selected_fold_count <= cv_args.total_folds:
        raise ValueError("selected_fold_count must be between 1 and total_folds.")
    if cv_args.fold_seed < 0:
        raise ValueError("fold_seed must be non-negative.")
    if cv_args.fold_model_name_or_path_template:
        try:
            template_fields = {
                field_name
                for _, field_name, _, _ in Formatter().parse(
                    cv_args.fold_model_name_or_path_template
                )
                if field_name is not None
            }
        except ValueError as exc:
            raise ValueError(
                "fold_model_name_or_path_template contains invalid format syntax."
            ) from exc
        allowed_template_fields = {"fold_id", "fold_number"}
        unknown_template_fields = template_fields - allowed_template_fields
        if unknown_template_fields:
            raise ValueError(
                "fold_model_name_or_path_template contains unsupported fields: "
                f"{sorted(unknown_template_fields)}."
            )
        if not template_fields:
            raise ValueError(
                "fold_model_name_or_path_template must contain {fold_id} or "
                "{fold_number} so each fine-tuning fold inherits its matching model."
            )
    if not cv_args.merge_train_and_dev:
        raise ValueError(
            "merge_train_and_dev must be True to restore the complete official train pool."
        )
    if cv_args.real_kfold_pool_file and cv_args.synthetic_train_file:
        raise ValueError(
            "real_kfold_pool_file and synthetic_train_file are mutually exclusive."
        )
    if _enum_value(training_args.optim) != "adamw_torch":
        raise ValueError("The optimizer must be adamw_torch.")
    if not any(
        math.isclose(training_args.learning_rate, value, rel_tol=0.0, abs_tol=1e-12)
        for value in SUPPORTED_LEARNING_RATES
    ):
        raise ValueError(
            "learning_rate must be one of "
            f"{SUPPORTED_LEARNING_RATES}; got {training_args.learning_rate}."
        )
    if training_args.per_device_train_batch_size not in SUPPORTED_TRAIN_BATCH_SIZES:
        raise ValueError(
            "per_device_train_batch_size must be one of "
            f"{SUPPORTED_TRAIN_BATCH_SIZES}; got "
            f"{training_args.per_device_train_batch_size}."
        )
    if training_args.per_device_eval_batch_size != 64:
        raise ValueError("The requested per-device evaluation batch size is 64.")
    if training_args.model_max_length != 512:
        raise ValueError("model_max_length must be 512 for this experiment.")
    if training_args.fp16:
        raise ValueError(
            "This experiment supports BF16 or FP32, but not FP16; "
            "set --fp16 False."
        )
    if training_args.tf32 is True:
        raise ValueError(
            "TF32 is disabled for reproducible BF16/FP32 experiments; "
            "set --tf32 False."
        )
    if not training_args.bf16 and training_args.tf32 is not False:
        raise ValueError(
            "Strict FP32 requires an explicit --tf32 False in addition to "
            "--bf16 False and --fp16 False."
        )
    if training_args.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer.")
    effective_train_batch_size = (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
    )
    if effective_train_batch_size not in SUPPORTED_TRAIN_BATCH_SIZES:
        raise ValueError(
            "per-process effective train batch size must be one of "
            f"{SUPPORTED_TRAIN_BATCH_SIZES}; got "
            f"{training_args.per_device_train_batch_size} * "
            f"{training_args.gradient_accumulation_steps} = "
            f"{effective_train_batch_size}."
        )
    if training_args.gradient_checkpointing:
        raise ValueError(
            "The local DNABERT-2 implementation does not support gradient checkpointing."
        )
    if training_args.num_train_epochs != 1000:
        raise ValueError("num_train_epochs must be 1000 as the early-stopping upper bound.")
    if training_args.max_steps != -1:
        raise ValueError("max_steps must remain -1 so the epoch upper bound is respected.")
    if training_args.warmup_steps != 0 or not math.isclose(
        training_args.warmup_ratio,
        0.0,
    ):
        raise ValueError("warmup_steps and warmup_ratio must remain 0.")
    if not math.isclose(training_args.adam_beta1, 0.9):
        raise ValueError("AdamW beta1 must be 0.9.")
    if not math.isclose(training_args.adam_beta2, 0.95):
        raise ValueError("AdamW beta2 must be 0.95 according to the paper.")
    if not math.isclose(training_args.weight_decay, 0.1):
        raise ValueError("AdamW weight decay must be 0.1.")
    if not math.isclose(training_args.max_grad_norm, 1.0):
        raise ValueError("max_grad_norm must be 1.0.")
    if _enum_value(training_args.lr_scheduler_type) != "reduce_lr_on_plateau":
        raise ValueError("lr_scheduler_type must be reduce_lr_on_plateau.")
    expected_scheduler_kwargs = {"patience": 1, "factor": 0.5, "mode": "max"}
    if training_args.lr_scheduler_kwargs != expected_scheduler_kwargs:
        raise ValueError(
            "lr_scheduler_kwargs must be "
            f"{expected_scheduler_kwargs}, got {training_args.lr_scheduler_kwargs}."
        )
    if training_args.metric_for_best_model not in {"mcc", "eval_mcc"}:
        raise ValueError("metric_for_best_model must monitor MCC.")
    if not training_args.greater_is_better:
        raise ValueError("MCC requires greater_is_better=True.")
    if training_args.early_stopping_patience != 5:
        raise ValueError("early_stopping_patience must be 5.")
    if (
        not math.isfinite(training_args.embedding_noise_std)
        or training_args.embedding_noise_std < 0.0
    ):
        raise ValueError("embedding_noise_std must be a finite non-negative value.")
    if training_args.data_seed is None:
        raise ValueError("data_seed must be explicitly set.")
    if not (
        training_args.seed == training_args.data_seed == cv_args.fold_seed
    ):
        raise ValueError(
            "seed, data_seed, and fold_seed must match so each repeated experiment "
            "uses one reproducible random seed."
        )
    if _enum_value(training_args.eval_strategy) != "epoch":
        raise ValueError("eval_strategy must be epoch so patience is measured in epochs.")
    if _enum_value(training_args.save_strategy) != "epoch":
        raise ValueError("save_strategy must be epoch.")
    if not training_args.load_best_model_at_end:
        raise ValueError("load_best_model_at_end must be True.")
    if not training_args.eval_and_save_results:
        raise ValueError("The fixed chromosome-held-out test set must be evaluated.")
    if cv_args.max_fold_restarts < 0:
        raise ValueError("max_fold_restarts must be non-negative.")
    if (
        cv_args.fold_attempt_seed_start is not None
        and cv_args.fold_attempt_seed_start < 0
    ):
        raise ValueError("fold_attempt_seed_start must be non-negative when provided.")
    if not -1.0 <= cv_args.collapse_mcc_threshold < 1.0:
        raise ValueError("collapse_mcc_threshold must be in [-1, 1).")
    if not 0.0 <= cv_args.collapse_min_class_fraction < 1.0:
        raise ValueError("collapse_min_class_fraction must be in [0, 1).")
    if (
        cv_args.reinitialize_classifier_head
        and cv_args.fold_model_name_or_path_template is None
    ):
        raise ValueError(
            "reinitialize_classifier_head=True requires "
            "fold_model_name_or_path_template so an encoder-pretrained fold model "
            "is loaded before the classifier head is reset."
        )


def is_synthetic_only_pretraining(summary: Dict[str, Any]) -> bool:
    """Return whether all KFold examples are synthetic and no fixed test is used."""
    integrity = summary.get("integrity", {})
    return all(
        integrity.get(flag) is True
        for flag in (
            "kfold_pool_only_synthetic",
            "validation_only_synthetic",
            "all_synthetic_rows_in_kfold_pool",
            "no_fixed_test",
        )
    )


def _sha256_file(path: Path) -> str:
    """Calculate a file digest without loading the whole file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def noise_implementation_manifest() -> Dict[str, str]:
    """Fingerprint the hook implementation currently injected into this engine."""
    source_file = inspect.getsourcefile(TrainingOnlyGaussianEmbeddingNoise)
    if source_file is None:
        raise RuntimeError("Unable to resolve Gaussian noise hook source file.")
    source_path = Path(source_file).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Gaussian noise hook source file does not exist: {source_path}"
        )
    return {
        "module": TrainingOnlyGaussianEmbeddingNoise.__module__,
        "qualified_name": TrainingOnlyGaussianEmbeddingNoise.__qualname__,
        "source_file_name": source_path.name,
        "source_sha256": _sha256_file(source_path),
    }


def experiment_entry_manifest() -> Dict[str, str]:
    """Fingerprint the entry point that configured and invoked this engine."""
    if EXPERIMENT_ENTRY_PROVENANCE is not None:
        return dict(EXPERIMENT_ENTRY_PROVENANCE)
    source_path = Path(__file__).resolve()
    return {
        "module": __name__,
        "source_file_name": source_path.name,
        "source_sha256": _sha256_file(source_path),
    }


def resolve_synthetic_train_path(
    data_path: Path,
    cv_args: CrossValidationArguments,
) -> Optional[Path]:
    """Resolve an optional synthetic CSV relative to the task data directory."""
    if cv_args.synthetic_train_file is None:
        return None
    synthetic_path = Path(cv_args.synthetic_train_file).expanduser()
    if not synthetic_path.is_absolute():
        synthetic_path = data_path / synthetic_path
    return synthetic_path.resolve()


def resolve_real_kfold_pool_path(
    data_path: Path,
    cv_args: CrossValidationArguments,
) -> Optional[Path]:
    """Resolve an optional verified real-only KFold pool under the data directory."""
    if cv_args.real_kfold_pool_file is None:
        return None
    real_pool_path = Path(cv_args.real_kfold_pool_file).expanduser()
    if not real_pool_path.is_absolute():
        real_pool_path = data_path / real_pool_path
    return real_pool_path.resolve()


def validate_dataset_artifacts(
    data_path: Path,
    synthetic_path: Optional[Path],
    real_pool_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Require verified CSVs and certify the declared fold/test provenance."""
    summary_path = data_path / "conversion_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            "conversion_summary.json is required to verify revised-NT artifacts: "
            f"{summary_path}"
        )
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    integrity = summary.get("integrity", {})
    required_names: List[str]
    if synthetic_path is not None and real_pool_path is not None:
        raise ValueError(
            "A real-only KFold pool cannot be combined with synthetic augmentation."
        )
    if real_pool_path is not None:
        required_flags = {
            "kfold_pool_only_real_nt": True,
            "validation_and_test_only_real_nt": True,
        }
        mismatched_flags = {
            name: integrity.get(name)
            for name, expected in required_flags.items()
            if integrity.get(name) is not expected
        }
        if mismatched_flags:
            raise ValueError(
                "Real-only KFold metadata does not certify protected validation/test "
                f"provenance: {mismatched_flags}"
            )
        try:
            real_pool_name = str(real_pool_path.relative_to(data_path))
        except ValueError as exc:
            raise ValueError(
                "--real_kfold_pool_file must be located inside --data_path so its "
                "digest and provenance can be verified."
            ) from exc
        declared_name = (
            summary.get("splits", {})
            .get("real_kfold_pool", {})
            .get("file")
        )
        if declared_name != real_pool_name:
            raise ValueError(
                "Real-only KFold CSV does not match conversion_summary.json: "
                f"{real_pool_name!r} != {declared_name!r}."
            )
        required_names = [real_pool_name, "test.csv"]
    elif synthetic_path is None:
        if is_synthetic_only_pretraining(summary):
            pool_name = (
                summary.get("splits", {})
                .get("synthetic_kfold_pool", {})
                .get("file")
            )
            if not isinstance(pool_name, str) or not pool_name:
                raise ValueError(
                    "Synthetic-only metadata is missing "
                    "splits.synthetic_kfold_pool.file."
                )
            required_names = [pool_name]
        elif integrity.get("only_real_nt") is True:
            required_names = ["train.csv", "dev.csv", "test.csv"]
        else:
            raise ValueError(
                "Without --synthetic_train_file, metadata must certify either "
                "integrity.only_real_nt=true or the complete synthetic-only "
                "pretraining protocol."
            )
    else:
        required_names = ["train.csv", "dev.csv", "test.csv"]
        required_flags = {
            "kfold_pool_only_real_nt": True,
            "synthetic_only_in_fold_train": True,
            "validation_and_test_only_real_nt": True,
        }
        mismatched_flags = {
            name: integrity.get(name)
            for name, expected in required_flags.items()
            if integrity.get(name) is not expected
        }
        if mismatched_flags:
            raise ValueError(
                "Synthetic augmentation metadata does not certify train-only usage: "
                f"{mismatched_flags}"
            )
        try:
            synthetic_name = str(synthetic_path.relative_to(data_path))
        except ValueError as exc:
            raise ValueError(
                "--synthetic_train_file must be located inside --data_path so its digest "
                "and provenance can be verified."
            ) from exc
        declared_name = (
            summary.get("splits", {})
            .get("synthetic_train", {})
            .get("file")
        )
        if declared_name != synthetic_name:
            raise ValueError(
                "Synthetic CSV does not match conversion_summary.json: "
                f"{synthetic_name!r} != {declared_name!r}."
            )
        real_pool_name = (
            summary.get("splits", {})
            .get("real_kfold_pool", {})
            .get("file")
        )
        if not isinstance(real_pool_name, str) or not real_pool_name:
            raise ValueError(
                "Synthetic augmentation metadata is missing splits.real_kfold_pool.file."
            )
        required_names.extend(
            [real_pool_name, synthetic_name, "combined_train.csv"]
        )

    expected_digests = summary.get("sha256")
    if not isinstance(expected_digests, dict):
        raise ValueError("conversion_summary.json is missing CSV SHA256 digests.")
    for file_name in required_names:
        csv_path = data_path / file_name
        expected_digest = expected_digests.get(file_name)
        if not csv_path.is_file() or not expected_digest:
            raise ValueError(f"Missing verified dataset artifact: {csv_path}")
        actual_digest = _sha256_file(csv_path)
        if actual_digest != expected_digest:
            raise ValueError(
                f"SHA256 mismatch for {csv_path}: {actual_digest} != {expected_digest}."
            )
    return summary


def _canonical_sequence_key(sequence: str) -> str:
    """Map a sequence and its reverse complement to the same group key."""
    normalized = sequence.strip().upper()
    reverse_complement = normalized.translate(DNA_COMPLEMENT)[::-1]
    return min(normalized, reverse_complement)


def _read_canonical_sequence_keys(csv_path: Path) -> List[str]:
    """Read canonical sequence keys in SupervisedDataset row order."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "sequence" not in reader.fieldnames:
            raise ValueError(f"Missing sequence column in {csv_path}.")
        return [_canonical_sequence_key(row["sequence"]) for row in reader]


def select_fold_ids(cv_args: CrossValidationArguments) -> List[int]:
    """Select fold IDs deterministically, or validate explicit IDs."""
    if cv_args.selected_fold_ids:
        try:
            selected = [
                int(value.strip())
                for value in cv_args.selected_fold_ids.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            raise ValueError("selected_fold_ids must contain comma-separated integers.") from exc
        if len(selected) != cv_args.selected_fold_count:
            raise ValueError(
                "selected_fold_ids count must equal selected_fold_count "
                f"({cv_args.selected_fold_count})."
            )
        if len(set(selected)) != len(selected):
            raise ValueError("selected_fold_ids must not contain duplicates.")
        if any(fold_id < 0 or fold_id >= cv_args.total_folds for fold_id in selected):
            raise ValueError(
                f"selected_fold_ids must be in [0, {cv_args.total_folds - 1}]."
            )
        return sorted(selected)

    if cv_args.selected_fold_count == cv_args.total_folds:
        return list(range(cv_args.total_folds))

    random_state = np.random.RandomState(cv_args.fold_seed)
    selected = random_state.choice(
        cv_args.total_folds,
        size=cv_args.selected_fold_count,
        replace=False,
    )
    return sorted(int(fold_id) for fold_id in selected)


def protocol_description(cv_args: CrossValidationArguments) -> str:
    """Describe whether the full paper protocol or sampled folds are used."""
    if cv_args.selected_fold_count == cv_args.total_folds:
        return f"full {cv_args.total_folds}-fold KFold"
    return (
        f"{cv_args.selected_fold_count} reproducibly sampled folds from a "
        f"{cv_args.total_folds}-fold KFold"
    )


def protocol_comparability_note(cv_args: CrossValidationArguments) -> str:
    """Explain comparability with the paper's reported 10-fold aggregate."""
    if cv_args.selected_fold_count == cv_args.total_folds:
        return (
            "All 10 folds are trained, matching the paper's cross-validation count; "
            "synthetic rows are an explicit train-only augmentation."
        )
    return (
        "Sampled folds reduce compute and are not directly equivalent to the paper's "
        "mean and standard error over all 10 folds."
    )


def _dataset_labels(dataset: SupervisedDataset) -> List[int]:
    """Return integer labels from the local DNABERT-2 dataset."""
    return [int(label) for label in dataset.labels]


def load_datasets(
    data_args: DataArguments,
    tokenizer: transformers.PreTrainedTokenizer,
    cv_args: CrossValidationArguments,
) -> LoadedDatasets:
    """Load a real-only fold pool, fixed real test, and train-only synthetic rows."""
    data_path = Path(data_args.data_path).expanduser().resolve()
    synthetic_path = resolve_synthetic_train_path(data_path, cv_args)
    real_pool_path = resolve_real_kfold_pool_path(data_path, cv_args)
    summary = validate_dataset_artifacts(data_path, synthetic_path, real_pool_path)
    synthetic_only_pretraining = is_synthetic_only_pretraining(summary)

    train_path = data_path / "train.csv"
    dev_path = data_path / "dev.csv"
    test_path = data_path / "test.csv"

    pool_parts: List[SupervisedDataset] = []
    pool_part_sizes: Dict[str, int] = {}
    pool_group_keys: List[str] = []
    if synthetic_only_pretraining:
        pool_name = summary["splits"]["synthetic_kfold_pool"]["file"]
        pool_path = data_path / pool_name
        pool_dataset = SupervisedDataset(
            tokenizer=tokenizer,
            data_path=str(pool_path),
            kmer=data_args.kmer,
        )
        pool_parts.append(pool_dataset)
        pool_part_sizes[pool_name] = len(pool_dataset)
        pool_group_keys.extend(_read_canonical_sequence_keys(pool_path))
    elif synthetic_path is not None or real_pool_path is not None:
        real_pool_name = summary["splits"]["real_kfold_pool"]["file"]
        verified_real_pool_path = data_path / real_pool_name
        real_pool_dataset = SupervisedDataset(
            tokenizer=tokenizer,
            data_path=str(verified_real_pool_path),
            kmer=data_args.kmer,
        )
        pool_parts.append(real_pool_dataset)
        pool_part_sizes[real_pool_name] = len(real_pool_dataset)
        pool_group_keys.extend(_read_canonical_sequence_keys(verified_real_pool_path))
    else:
        for required_path in (train_path, dev_path, test_path):
            if not required_path.is_file():
                raise FileNotFoundError(
                    f"Required dataset file not found: {required_path}"
                )
        train_dataset = SupervisedDataset(
            tokenizer=tokenizer,
            data_path=str(train_path),
            kmer=data_args.kmer,
        )
        pool_parts.append(train_dataset)
        pool_part_sizes["train.csv"] = len(train_dataset)
        pool_group_keys.extend(_read_canonical_sequence_keys(train_path))

        if cv_args.merge_train_and_dev:
            if not dev_path.is_file():
                raise FileNotFoundError(
                    "dev.csv is required because train.csv + dev.csv restores the "
                    f"complete official train pool: {dev_path}"
                )
            dev_dataset = SupervisedDataset(
                tokenizer=tokenizer,
                data_path=str(dev_path),
                kmer=data_args.kmer,
            )
            pool_parts.append(dev_dataset)
            pool_part_sizes["dev.csv"] = len(dev_dataset)
            pool_group_keys.extend(_read_canonical_sequence_keys(dev_path))

    if len(pool_parts) == 1:
        fold_pool: Dataset = pool_parts[0]
    else:
        fold_pool = ConcatDataset(pool_parts)

    pool_labels = [
        label
        for dataset_part in pool_parts
        for label in _dataset_labels(dataset_part)
    ]
    unique_labels = sorted(set(pool_labels))
    expected_labels = list(range(len(unique_labels)))
    if unique_labels != expected_labels:
        raise ValueError(
            f"Labels must be contiguous and zero-based; got {unique_labels}."
        )

    test_dataset: Optional[SupervisedDataset] = None
    if not synthetic_only_pretraining:
        if not test_path.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {test_path}")
        test_dataset = SupervisedDataset(
            tokenizer=tokenizer,
            data_path=str(test_path),
            kmer=data_args.kmer,
        )
        test_labels = _dataset_labels(test_dataset)
        unknown_test_labels = sorted(set(test_labels) - set(unique_labels))
        if unknown_test_labels:
            raise ValueError(f"Test set contains unseen labels: {unknown_test_labels}.")

    if len(pool_group_keys) != len(pool_labels):
        raise RuntimeError("Sequence-group keys and labels have inconsistent lengths.")

    synthetic_dataset: Optional[SupervisedDataset] = None
    synthetic_labels: List[int] = []
    synthetic_group_keys: List[str] = []
    if synthetic_path is not None:
        synthetic_dataset = SupervisedDataset(
            tokenizer=tokenizer,
            data_path=str(synthetic_path),
            kmer=data_args.kmer,
        )
        synthetic_labels = _dataset_labels(synthetic_dataset)
        if sorted(set(synthetic_labels)) != unique_labels:
            raise ValueError(
                "Synthetic labels must cover the same contiguous classes as the real "
                f"fold pool: {sorted(set(synthetic_labels))} != {unique_labels}."
            )
        synthetic_group_keys = _read_canonical_sequence_keys(synthetic_path)
        test_group_keys = set(_read_canonical_sequence_keys(test_path))
        real_group_keys = set(pool_group_keys) | test_group_keys
        overlap = real_group_keys & set(synthetic_group_keys)
        if overlap:
            raise ValueError(
                "Synthetic data overlaps real train/dev/test by sequence or reverse "
                f"complement: {len(overlap)} canonical groups."
            )
        if len(synthetic_group_keys) != len(set(synthetic_group_keys)):
            raise ValueError(
                "Synthetic data contains duplicate or reverse-complement duplicate rows."
            )

    return LoadedDatasets(
        fold_pool=fold_pool,
        test=test_dataset,
        synthetic_train=synthetic_dataset,
        pool_labels=pool_labels,
        pool_group_keys=pool_group_keys,
        pool_part_sizes=pool_part_sizes,
        synthetic_labels=synthetic_labels,
        synthetic_group_keys=synthetic_group_keys,
        summary=summary,
    )


def resolve_fold_model_name_or_path(
    model_args: ModelArguments,
    cv_args: CrossValidationArguments,
    fold_id: int,
) -> str:
    """Resolve a fold-specific initialization path without loading training state."""
    template = cv_args.fold_model_name_or_path_template
    if template is None:
        return str(model_args.model_name_or_path)
    return template.format(fold_id=fold_id, fold_number=fold_id + 1)


def validate_fold_initial_models(
    model_args: ModelArguments,
    cv_args: CrossValidationArguments,
    selected_fold_ids: Sequence[int],
) -> None:
    """Fail early when a declared local per-fold model is incomplete."""
    if cv_args.fold_model_name_or_path_template is None:
        return
    for fold_id in selected_fold_ids:
        resolved = resolve_fold_model_name_or_path(model_args, cv_args, fold_id)
        model_path = Path(resolved).expanduser()
        if not model_path.is_absolute():
            continue
        required_config = model_path / "config.json"
        weight_candidates = (
            model_path / "model.safetensors",
            model_path / "pytorch_model.bin",
        )
        required_code = [model_path / "bert_layers.py", model_path / "bert_padding.py"]
        if (
            not required_config.is_file()
            or not any(candidate.is_file() for candidate in weight_candidates)
            or not all(candidate.is_file() for candidate in required_code)
        ):
            raise FileNotFoundError(
                "Fold-specific initialization model is incomplete for fold "
                f"{fold_id + 1}: {model_path}. Expected config.json, model weights, "
                "bert_layers.py, and bert_padding.py."
            )


def build_model(
    model_name_or_path: str,
    model_args: ModelArguments,
    training_args: GeneratorProtocolTrainingArguments,
    num_labels: int,
    padding_token_id: Optional[int],
) -> torch.nn.Module:
    """Load model weights for one fold while creating fresh training state."""
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        cache_dir=training_args.cache_dir,
        num_labels=num_labels,
        trust_remote_code=True,
    )
    disable_legacy_triton_flash_attention(model)

    if model_args.use_lora:  # Guarded by validate_protocol_arguments; kept for clarity.
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "LoRA was requested, but peft is not installed. Install peft or "
                "run full-parameter fine-tuning with --use_lora False."
            ) from exc
        lora_config = LoraConfig(
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            target_modules=model_args.lora_target_modules.split(","),
            lora_dropout=model_args.lora_dropout,
            bias="none",
            task_type="SEQ_CLS",
            inference_mode=False,
        )
        model = get_peft_model(model, lora_config)

    install_training_only_embedding_noise(
        model,
        standard_deviation=training_args.embedding_noise_std,
        padding_token_id=padding_token_id,
    )

    return model


class TrainingOnlyGaussianEmbeddingNoise:
    """Add fresh Gaussian noise only while the embedding module is training."""

    def __init__(
        self,
        standard_deviation: float,
        padding_token_id: Optional[int] = None,
    ) -> None:
        self.standard_deviation = float(standard_deviation)
        self.padding_token_id = padding_token_id

    def __call__(
        self,
        module: torch.nn.Module,
        module_inputs: Tuple[Any, ...],
        embedding_output: torch.Tensor,
    ) -> torch.Tensor:
        if not module.training or self.standard_deviation == 0.0:
            return embedding_output
        if not torch.is_floating_point(embedding_output):
            raise TypeError("DNABERT-2 embedding output must be floating point.")

        noise = torch.randn_like(embedding_output).mul_(self.standard_deviation)
        input_ids = module_inputs[0] if module_inputs else None
        padding_token_id = self.padding_token_id
        if padding_token_id is None:
            word_embeddings = getattr(module, "word_embeddings", None)
            padding_token_id = getattr(word_embeddings, "padding_idx", None)
        if isinstance(input_ids, torch.Tensor) and padding_token_id is not None:
            non_padding_mask = input_ids.ne(padding_token_id).unsqueeze(-1)
            noise.masked_fill_(~non_padding_mask, 0.0)
        return embedding_output + noise


def install_training_only_embedding_noise(
    model: torch.nn.Module,
    standard_deviation: float,
    padding_token_id: Optional[int] = None,
) -> None:
    """Attach Gaussian noise after DNABERT-2's embedding normalization/dropout."""
    if standard_deviation == 0.0:
        return

    bert_module = getattr(model, "bert", None)
    embedding_module = getattr(bert_module, "embeddings", None)
    if not isinstance(embedding_module, torch.nn.Module):
        raise TypeError(
            "embedding_noise_std requires DNABERT-2 model.bert.embeddings; "
            f"got {type(embedding_module).__name__}."
        )

    noise_hook = TrainingOnlyGaussianEmbeddingNoise(
        standard_deviation,
        padding_token_id=padding_token_id,
    )
    hook_handle = embedding_module.register_forward_hook(noise_hook)
    # Keep explicit references for the lifetime of the model and for inspection.
    model._training_embedding_noise_hook = noise_hook
    model._training_embedding_noise_hook_handle = hook_handle
    LOGGER.info(
        "Enabled training-only Gaussian embedding noise: mean=0, std=%g, "
        "resampling=every training forward, padding_token_id=%s.",
        standard_deviation,
        padding_token_id,
    )


def reinitialize_sequence_classification_head(
    model: torch.nn.Module,
    num_labels: int,
    seed: int,
) -> Dict[str, Any]:
    """Reset only DNABERT-2's linear classifier with deterministic BERT init."""
    classifier = getattr(model, "classifier", None)
    if not isinstance(classifier, torch.nn.Linear):
        raise TypeError(
            "reinitialize_classifier_head requires model.classifier to be nn.Linear; "
            f"got {type(classifier).__name__}."
        )
    hidden_size = int(getattr(model.config, "hidden_size", -1))
    if classifier.in_features != hidden_size:
        raise ValueError(
            "Classifier input size does not match config.hidden_size: "
            f"{classifier.in_features} != {hidden_size}."
        )
    if classifier.out_features != num_labels:
        raise ValueError(
            "Classifier output size does not match dataset labels: "
            f"{classifier.out_features} != {num_labels}."
        )
    if classifier.bias is None:
        raise ValueError("DNABERT-2 classifier must include a bias parameter.")
    initializer_range = float(getattr(model.config, "initializer_range", 0.0))
    if not math.isfinite(initializer_range) or initializer_range <= 0.0:
        raise ValueError(
            "config.initializer_range must be a positive finite number, got "
            f"{initializer_range}."
        )

    generator = torch.Generator(device=classifier.weight.device)
    generator.manual_seed(seed)
    with torch.no_grad():
        classifier.weight.normal_(
            mean=0.0,
            std=initializer_range,
            generator=generator,
        )
        classifier.bias.zero_()

    weight_bytes = (
        classifier.weight.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .numpy()
        .tobytes()
    )
    metadata = {
        "enabled": True,
        "policy_effective": True,
        "applied": True,
        "applied_this_process": True,
        "reason": "fresh_attempt",
        "module": "classifier",
        "parameters": ["classifier.weight", "classifier.bias"],
        "initializer": (
            "weight=normal(mean=0,std=config.initializer_range); bias=0"
        ),
        "initializer_range": initializer_range,
        "seed": seed,
        "weight_sha256": hashlib.sha256(weight_bytes).hexdigest(),
    }
    LOGGER.info(
        "Reinitialized classifier head only with seed=%d, std=%g, sha256=%s.",
        seed,
        initializer_range,
        metadata["weight_sha256"],
    )
    return metadata


def save_model_with_remote_code(
    trainer: transformers.Trainer,
    output_dir: str,
    model_code_source: str,
) -> None:
    """Save weights plus DNABERT-2 local modules needed for later from_pretrained."""
    safe_save_model_for_hf_trainer(trainer, output_dir)
    source_dir = Path(model_code_source).expanduser()
    if not source_dir.is_dir():
        LOGGER.warning(
            "Model code source is not a local directory; relying on Hugging Face's "
            "saved remote-code artifacts: %s",
            model_code_source,
        )
        return
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    for file_name in DNABERT2_REMOTE_CODE_FILES:
        source_path = source_dir / file_name
        if source_path.is_file():
            shutil.copy2(source_path, destination_dir / file_name)
    missing_required = [
        file_name
        for file_name in ("bert_layers.py", "bert_padding.py")
        if not (destination_dir / file_name).is_file()
    ]
    if missing_required:
        raise FileNotFoundError(
            "Saved DNABERT-2 model is missing required local code files: "
            f"{missing_required}; source={source_dir}."
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute stable softmax probabilities for fold ensembling."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(shifted_logits)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def _json_safe(value: Any) -> Any:
    """Convert NumPy and Enum-like values to JSON-compatible objects."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "value"):
        return _json_safe(value.value)
    return value


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write an indented, UTF-8 JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def model_artifact_manifest(model_name_or_path: str) -> Dict[str, Any]:
    """Describe local model artifacts that determine fold initialization."""
    model_path = Path(model_name_or_path).expanduser()
    manifest: Dict[str, Any] = {"model_name_or_path": model_name_or_path}
    if not model_path.is_dir():
        manifest["artifact_type"] = "non_local_identifier"
        return manifest

    manifest["artifact_type"] = "local_directory"
    manifest["resolved_path"] = str(model_path.resolve())
    artifact_names = ["config.json", *DNABERT2_REMOTE_CODE_FILES]
    artifact_names.extend(
        name
        for name in ("model.safetensors", "pytorch_model.bin")
        if (model_path / name).is_file()
    )
    manifest["sha256"] = {
        name: _sha256_file(model_path / name)
        for name in artifact_names
        if (model_path / name).is_file()
    }
    return manifest


def build_resume_manifest(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: GeneratorProtocolTrainingArguments,
    cv_args: CrossValidationArguments,
    loaded: LoadedDatasets,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    selected_fold_ids: Sequence[int],
    padding_token_id: Optional[int],
) -> Dict[str, Any]:
    """Build a stable compatibility manifest for safe interrupted-run reuse."""
    model_manifest_cache: Dict[str, Dict[str, Any]] = {}
    fold_initialization: Dict[str, Any] = {}
    fold_indices: Dict[str, Any] = {}
    for fold_id in selected_fold_ids:
        initial_model = resolve_fold_model_name_or_path(model_args, cv_args, fold_id)
        if initial_model not in model_manifest_cache:
            model_manifest_cache[initial_model] = model_artifact_manifest(initial_model)
        fold_initialization[str(fold_id)] = model_manifest_cache[initial_model]
        train_indices, validation_indices = splits[fold_id]
        fold_indices[str(fold_id)] = {
            "train_sha256": hashlib.sha256(
                np.asarray(train_indices, dtype=np.int64).tobytes()
            ).hexdigest(),
            "validation_sha256": hashlib.sha256(
                np.asarray(validation_indices, dtype=np.int64).tobytes()
            ).hexdigest(),
        }

    compatibility_payload: Dict[str, Any] = {
        "schema_version": 2,
        "training_script_sha256": _sha256_file(Path(__file__).resolve()),
        "experiment_entry": experiment_entry_manifest(),
        "data_path": str(Path(data_args.data_path).expanduser().resolve()),
        "dataset_sha256": loaded.summary.get("sha256"),
        "dataset_source_sha256": loaded.summary.get("source_sha256"),
        "dataset_integrity": loaded.summary.get("integrity"),
        "fold_indices": fold_indices,
        "fold_initialization": fold_initialization,
        "model_initialization_protocol": {
            "reinitialize_classifier_head": cv_args.reinitialize_classifier_head,
            "module": "classifier" if cv_args.reinitialize_classifier_head else None,
            "parameters": (
                ["classifier.weight", "classifier.bias"]
                if cv_args.reinitialize_classifier_head
                else []
            ),
            "initializer": (
                "weight=normal(mean=0,std=config.initializer_range); bias=0"
                if cv_args.reinitialize_classifier_head
                else None
            ),
            "seed_source": (
                "attempt_seed" if cv_args.reinitialize_classifier_head else None
            ),
            "fresh_attempt_only": cv_args.reinitialize_classifier_head,
        },
        "training_protocol": {
            "learning_rate": training_args.learning_rate,
            "per_device_train_batch_size": training_args.per_device_train_batch_size,
            "per_device_eval_batch_size": training_args.per_device_eval_batch_size,
            "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
            "num_train_epochs": training_args.num_train_epochs,
            "optim": _enum_value(training_args.optim),
            "adam_beta1": training_args.adam_beta1,
            "adam_beta2": training_args.adam_beta2,
            "weight_decay": training_args.weight_decay,
            "lr_scheduler_type": _enum_value(training_args.lr_scheduler_type),
            "lr_scheduler_kwargs": training_args.lr_scheduler_kwargs,
            "warmup_steps": training_args.warmup_steps,
            "warmup_ratio": training_args.warmup_ratio,
            "max_grad_norm": training_args.max_grad_norm,
            "early_stopping_patience": training_args.early_stopping_patience,
            "model_max_length": training_args.model_max_length,
            "bf16": training_args.bf16,
            "fp16": training_args.fp16,
            "tf32": training_args.tf32,
            "seed": training_args.seed,
            "data_seed": training_args.data_seed,
            "embedding_gaussian_noise": {
                "enabled": training_args.embedding_noise_std > 0.0,
                "mean": 0.0,
                "standard_deviation": training_args.embedding_noise_std,
                "injection_point": (
                    "encoder_input_after_embedding_layer_norm_and_dropout"
                ),
                "training_only": True,
                "resampling": "every_training_forward_pass",
                "padding_tokens_excluded": True,
                "padding_token_id": padding_token_id,
                "implementation": noise_implementation_manifest(),
            },
        },
        "cross_validation_protocol": {
            "total_folds": cv_args.total_folds,
            "selected_fold_ids": list(selected_fold_ids),
            "fold_seed": cv_args.fold_seed,
            "merge_train_and_dev": cv_args.merge_train_and_dev,
            "real_kfold_pool_file": cv_args.real_kfold_pool_file,
            "synthetic_train_file": cv_args.synthetic_train_file,
            "max_fold_restarts": cv_args.max_fold_restarts,
            "fold_attempt_seed_start": cv_args.fold_attempt_seed_start,
            "early_stop_hard_collapsed_attempt": (
                cv_args.early_stop_hard_collapsed_attempt
            ),
            "collapse_mcc_threshold": cv_args.collapse_mcc_threshold,
            "collapse_min_class_fraction": cv_args.collapse_min_class_fraction,
        },
    }
    encoded = json.dumps(
        _json_safe(compatibility_payload),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    compatibility_payload["compatibility_sha256"] = hashlib.sha256(encoded).hexdigest()
    return compatibility_payload


def validate_and_write_resume_manifest(
    output_root: Path,
    manifest: Dict[str, Any],
    cv_args: CrossValidationArguments,
) -> None:
    """Reject incompatible resume artifacts before any protocol files are overwritten."""
    manifest_path = output_root / "run_compatibility_manifest.json"
    if cv_args.resume_kfold and cv_args.strict_resume_compatibility:
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as handle:
                previous_manifest = json.load(handle)
            if previous_manifest.get("compatibility_sha256") != manifest.get(
                "compatibility_sha256"
            ):
                raise ValueError(
                    "Refusing incompatible --resume_kfold: current data, folds, model "
                    "weights, seeds, or hyperparameters differ from the saved manifest."
                )
        else:
            existing_training_artifacts = any(output_root.glob("fold_*/fold_result.json"))
            existing_training_artifacts = existing_training_artifacts or any(
                output_root.glob("fold_*/checkpoint-*")
            )
            if existing_training_artifacts:
                raise ValueError(
                    "Refusing strict resume because training artifacts exist without "
                    "run_compatibility_manifest.json."
                )
    write_json(manifest_path, manifest)


def aggregate_metrics(records: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Aggregate fold metrics with sample standard deviation and standard error."""
    if not records:
        return {}
    metric_keys = sorted(set.intersection(*(set(record) for record in records)))
    aggregated: Dict[str, Any] = {}
    for metric_key in metric_keys:
        if not metric_key.endswith(AGGREGATED_METRIC_SUFFIXES):
            continue
        values = np.asarray([record[metric_key] for record in records], dtype=float)
        sample_std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        aggregated[metric_key] = {
            "values": values.tolist(),
            "mean": float(np.mean(values)),
            "sample_std": sample_std,
            "sem": sample_std / math.sqrt(len(values)),
            "num_folds": len(values),
        }
    return aggregated


def make_fold_training_args(
    training_args: GeneratorProtocolTrainingArguments,
    fold_id: int,
    attempt_index: int,
    attempt_seed: int,
) -> GeneratorProtocolTrainingArguments:
    """Create isolated output/logging directories for one fold attempt."""
    fold_args = copy.deepcopy(training_args)
    fold_root = os.path.join(training_args.output_dir, f"fold_{fold_id + 1}")
    if attempt_index == 0:
        fold_args.output_dir = fold_root
        attempt_suffix = ""
    else:
        fold_args.output_dir = os.path.join(
            fold_root,
            f"restart_{attempt_index}_seed_{attempt_seed}",
        )
        attempt_suffix = f"_restart_{attempt_index}_seed_{attempt_seed}"
    fold_args.logging_dir = os.path.join(fold_args.output_dir, "logs")
    fold_args.run_name = (
        f"{training_args.run_name}_fold_{fold_id + 1}{attempt_suffix}"
    )
    fold_args.seed = attempt_seed
    fold_args.data_seed = attempt_seed
    return fold_args


def fold_attempt_seed(
    base_seed: int,
    attempt_index: int,
    attempt_seed_start: Optional[int] = None,
) -> int:
    """Return a deterministic attempt seed while keeping the fold split seed fixed."""
    first_attempt_seed = base_seed if attempt_seed_start is None else attempt_seed_start
    return first_attempt_seed + attempt_index


class StopHardCollapsedAttemptCallback(
    transformers.TrainerCallback,
    ExportableState,
):
    """End only unmistakably collapsed attempts so the next seed can start sooner."""

    def __init__(self, num_labels: int, mcc_threshold: float) -> None:
        self.num_labels = num_labels
        self.mcc_threshold = mcc_threshold
        self.first_evaluation_checked = False
        self.triggered = False

    def on_evaluate(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> transformers.TrainerControl:
        del args, state, kwargs
        if self.first_evaluation_checked or not metrics:
            return control
        mcc = metrics.get("eval_mcc")
        predicted_class_count = metrics.get("eval_predicted_class_count")
        if mcc is None or predicted_class_count is None:
            return control
        # This fast-fail guard is intentionally limited to the first evaluation.
        # Later single-class fluctuations must be handled by the fixed plateau
        # scheduler and early-stopping patience so a healthy attempt is not cut off.
        self.first_evaluation_checked = True
        if (
            math.isfinite(float(mcc))
            and float(mcc) <= self.mcc_threshold
            and int(predicted_class_count) < self.num_labels
        ):
            self.triggered = True
            control.should_training_stop = True
            LOGGER.warning(
                "Stopping hard-collapsed attempt after evaluation: MCC=%.6f, "
                "predicted_class_count=%d/%d.",
                float(mcc),
                int(predicted_class_count),
                self.num_labels,
            )
        return control

    def state(self) -> Dict[str, Any]:
        """Persist the one-shot guard across Trainer checkpoint resumes."""
        return {
            "args": {
                "num_labels": self.num_labels,
                "mcc_threshold": self.mcc_threshold,
            },
            "attributes": {
                "first_evaluation_checked": self.first_evaluation_checked,
                "triggered": self.triggered,
            },
        }


def collapsed_fold_reasons(
    validation_metrics: Dict[str, Any],
    num_labels: int,
    mcc_threshold: float,
    min_class_fraction_threshold: float,
) -> List[str]:
    """Explain why a best-checkpoint validation result is unusably collapsed."""
    reasons: List[str] = []
    loss = float(validation_metrics.get("validation_loss", float("nan")))
    mcc = float(validation_metrics.get("validation_mcc", float("nan")))
    predicted_class_count = int(
        validation_metrics.get("validation_predicted_class_count", 0)
    )
    min_class_fraction = float(
        validation_metrics.get("validation_prediction_min_class_fraction", 0.0)
    )
    if not math.isfinite(loss):
        reasons.append(f"validation_loss is not finite ({loss!r})")
    if not math.isfinite(mcc):
        reasons.append(f"validation_mcc is not finite ({mcc!r})")
    elif mcc <= mcc_threshold:
        reasons.append(
            f"validation_mcc={mcc:.6f} <= threshold={mcc_threshold:.6f}"
        )
    if predicted_class_count < num_labels:
        reasons.append(
            "validation predictions cover only "
            f"{predicted_class_count}/{num_labels} classes"
        )
    if not math.isfinite(min_class_fraction):
        reasons.append(
            "validation_prediction_min_class_fraction is not finite "
            f"({min_class_fraction!r})"
        )
    elif min_class_fraction < min_class_fraction_threshold:
        reasons.append(
            "validation_prediction_min_class_fraction="
            f"{min_class_fraction:.6f} < threshold="
            f"{min_class_fraction_threshold:.6f}"
        )
    return reasons


def release_fold_memory() -> None:
    """Release host and CUDA caches between fresh-model fold attempts."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def find_latest_checkpoint(output_dir: Path) -> Optional[Path]:
    """Return the newest Hugging Face Trainer checkpoint in one fold directory."""
    checkpoints = []
    for candidate in output_dir.glob("checkpoint-*"):
        if not candidate.is_dir():
            continue
        try:
            step = int(candidate.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, candidate))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def load_completed_fold(
    output_root: Path,
    fold_id: int,
    expected_test_size: Optional[int],
    expected_num_labels: int,
    expected_compatibility_sha256: Optional[str] = None,
    expected_test_labels: Optional[np.ndarray] = None,
    expected_saved_model: bool = False,
) -> Optional[
    Tuple[Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]
]:
    """Load a previously accepted fold if all aggregation artifacts are valid."""
    fold_dir = output_root / f"fold_{fold_id + 1}"
    result_path = fold_dir / "fold_result.json"
    predictions_path = fold_dir / "test_predictions.npz"
    if not result_path.exists():
        return None
    if expected_test_size is not None and not predictions_path.exists():
        return None

    probabilities: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None
    try:
        with result_path.open("r", encoding="utf-8") as handle:
            fold_result = json.load(handle)
        if not isinstance(fold_result, dict):
            raise ValueError("fold_result.json must contain an object")
        if fold_result.get("fold_id_zero_based") != fold_id:
            raise ValueError("fold_result.json contains a different fold ID")
        if (
            expected_compatibility_sha256 is not None
            and fold_result.get("run_compatibility_sha256")
            != expected_compatibility_sha256
        ):
            raise ValueError("fold_result.json has an incompatible run fingerprint")
        if fold_result.get("validation_metrics") is None:
            raise ValueError("fold_result.json has no accepted validation metrics")
        validation_metrics = fold_result["validation_metrics"]
        if not isinstance(validation_metrics, dict):
            raise ValueError("validation_metrics must be an object")
        for metric_name in ("validation_loss", "validation_mcc"):
            metric_value = float(validation_metrics.get(metric_name, float("nan")))
            if not math.isfinite(metric_value):
                raise ValueError(f"{metric_name} is missing or non-finite")
        if expected_saved_model:
            required_model_files = [
                fold_dir / "config.json",
                fold_dir / "bert_layers.py",
                fold_dir / "bert_padding.py",
            ]
            has_model_weights = any(
                (fold_dir / file_name).is_file()
                for file_name in ("model.safetensors", "pytorch_model.bin")
            )
            if not all(path.is_file() for path in required_model_files):
                raise ValueError("canonical saved model is missing config or code files")
            if not has_model_weights:
                raise ValueError("canonical saved model is missing model weights")
        if expected_test_size is not None:
            if fold_result.get("test_metrics") is None:
                raise ValueError("fold_result.json has no accepted test metrics")
            test_metrics = fold_result["test_metrics"]
            if not isinstance(test_metrics, dict):
                raise ValueError("test_metrics must be an object")
            test_mcc = float(test_metrics.get("test_mcc", float("nan")))
            if not math.isfinite(test_mcc):
                raise ValueError("test_mcc is missing or non-finite")
            with np.load(predictions_path, allow_pickle=False) as predictions:
                probabilities = np.asarray(predictions["probabilities"])
                labels = np.asarray(predictions["labels"]).reshape(-1)
            if probabilities.ndim != 2 or probabilities.shape[1] != expected_num_labels:
                raise ValueError(
                    "test probabilities have unexpected shape "
                    f"{probabilities.shape}; expected [N, {expected_num_labels}]"
                )
            if len(labels) != expected_test_size or len(probabilities) != expected_test_size:
                raise ValueError(
                    "test artifact size mismatch: "
                    f"probabilities={len(probabilities)}, labels={len(labels)}, "
                    f"expected={expected_test_size}"
                )
            if not np.isfinite(probabilities).all():
                raise ValueError("test probabilities contain non-finite values")
            if expected_test_labels is not None and not np.array_equal(
                labels, expected_test_labels
            ):
                raise ValueError("test prediction labels do not match the current dataset")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.warning(
            "Ignoring incomplete fold %d resume artifacts: %s",
            fold_id + 1,
            exc,
        )
        return None

    LOGGER.info("Reusing completed fold %d from %s.", fold_id + 1, fold_dir)
    return fold_result, probabilities, labels


def save_split_plan(
    output_dir: Path,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    selected_fold_ids: Sequence[int],
    cv_args: CrossValidationArguments,
    pool_part_sizes: Dict[str, int],
    pool_labels: Sequence[int],
    pool_group_keys: Sequence[str],
    synthetic_labels: Sequence[int],
    pool_provenance: str,
) -> None:
    """Persist fold indices, provenance, and train-only augmentation counts."""
    arrays: Dict[str, np.ndarray] = {
        "selected_fold_ids_zero_based": np.asarray(selected_fold_ids, dtype=np.int64),
    }
    fold_metadata = []
    labels_array = np.asarray(pool_labels, dtype=np.int64)
    synthetic_labels_array = np.asarray(synthetic_labels, dtype=np.int64)
    group_keys_array = np.asarray(pool_group_keys, dtype=object)
    folds_with_group_overlap = 0
    for fold_id in selected_fold_ids:
        train_indices, validation_indices = splits[fold_id]
        train_group_keys = set(group_keys_array[train_indices].tolist())
        validation_group_keys = set(group_keys_array[validation_indices].tolist())
        overlapping_group_keys = train_group_keys & validation_group_keys
        train_overlap_samples = sum(
            group_key in overlapping_group_keys
            for group_key in group_keys_array[train_indices]
        )
        validation_overlap_samples = sum(
            group_key in overlapping_group_keys
            for group_key in group_keys_array[validation_indices]
        )
        if overlapping_group_keys:
            folds_with_group_overlap += 1
        arrays[f"fold_{fold_id + 1}_train_indices"] = train_indices.astype(np.int64)
        arrays[f"fold_{fold_id + 1}_validation_indices"] = validation_indices.astype(
            np.int64
        )
        fold_metadata.append(
            {
                "fold_id_zero_based": fold_id,
                "fold_number_one_based": fold_id + 1,
                "fold_pool_provenance": pool_provenance,
                "fold_pool_train_size": len(train_indices),
                "real_train_size": (
                    len(train_indices) if pool_provenance == "real_nt" else 0
                ),
                "synthetic_pool_train_size": (
                    len(train_indices) if pool_provenance == "synthetic" else 0
                ),
                "synthetic_train_size": len(synthetic_labels_array),
                "train_size": len(train_indices) + len(synthetic_labels_array),
                "validation_size": len(validation_indices),
                "train_label_counts": {
                    str(label): int(np.sum(labels_array[train_indices] == label))
                    + int(np.sum(synthetic_labels_array == label))
                    for label in np.unique(labels_array)
                },
                "synthetic_train_label_counts": {
                    str(label): int(np.sum(synthetic_labels_array == label))
                    for label in np.unique(labels_array)
                },
                "validation_label_counts": {
                    str(label): int(np.sum(labels_array[validation_indices] == label))
                    for label in np.unique(labels_array)
                },
                "paper_kfold_group_overlap": {
                    "canonical_sequence_groups": len(overlapping_group_keys),
                    "train_samples": train_overlap_samples,
                    "validation_samples": validation_overlap_samples,
                },
            }
        )

    if folds_with_group_overlap:
        LOGGER.warning(
            "The paper-compatible row-level KFold places duplicate/reverse-complement "
            "groups in both train and validation for %d selected folds. Exact counts are "
            "recorded in fold_plan.json. Group-safe splitting would change the protocol.",
            folds_with_group_overlap,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "selected_fold_indices.npz", **arrays)
    write_json(
        output_dir / "fold_plan.json",
        {
            "protocol": protocol_description(cv_args),
            "kfold": {
                "n_splits": cv_args.total_folds,
                "shuffle": True,
                "random_state": cv_args.fold_seed,
            },
            "fold_sampling": {
                "random_state": cv_args.fold_seed,
                "selected_fold_ids_zero_based": list(selected_fold_ids),
                "selected_fold_numbers_one_based": [
                    fold_id + 1 for fold_id in selected_fold_ids
                ],
            },
            "pool_part_sizes": pool_part_sizes,
            "pool_size": len(pool_labels),
            "pool_provenance": pool_provenance,
            "augmentation": {
                "synthetic_train_size": len(synthetic_labels_array),
                "synthetic_appended_to_every_fold_train": len(synthetic_labels) > 0,
                "synthetic_never_in_fold_validation": pool_provenance != "synthetic",
            },
            "protocol_limitation": (
                "The paper uses ordinary row-level KFold. Duplicate or reverse-complement "
                "sequence groups can therefore cross train/validation boundaries; counts "
                "are reported per fold below."
            ),
            "folds": fold_metadata,
        },
    )


def is_main_process(training_args: GeneratorProtocolTrainingArguments) -> bool:
    """Return whether artifacts and outer progress should be emitted."""
    return bool(training_args.should_save)


def train() -> None:
    """Run the selected revised-NT cross-validation folds."""
    parser = transformers.HfArgumentParser(
        (
            ModelArguments,
            DataArguments,
            GeneratorProtocolTrainingArguments,
            CrossValidationArguments,
        )
    )
    model_args, data_args, training_args, cv_args = parser.parse_args_into_dataclasses()
    validate_runtime_version()
    validate_protocol_arguments(model_args, data_args, training_args, cv_args)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    transformers.set_seed(training_args.seed)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
        trust_remote_code=True,
    )
    loaded = load_datasets(
        data_args,
        tokenizer,
        cv_args,
    )
    num_labels = len(set(loaded.pool_labels))

    kfold = KFold(
        n_splits=cv_args.total_folds,
        shuffle=True,
        random_state=cv_args.fold_seed,
    )
    splits = list(kfold.split(np.arange(len(loaded.fold_pool))))
    selected_fold_ids = select_fold_ids(cv_args)
    output_root = Path(training_args.output_dir).expanduser().resolve()
    pool_is_synthetic = is_synthetic_only_pretraining(loaded.summary)
    pool_provenance = "synthetic" if pool_is_synthetic else "real_nt"
    fixed_test_size = len(loaded.test) if loaded.test is not None else None
    if not cv_args.dry_run:
        validate_fold_initial_models(model_args, cv_args, selected_fold_ids)
    resume_manifest = build_resume_manifest(
        model_args,
        data_args,
        training_args,
        cv_args,
        loaded,
        splits,
        selected_fold_ids,
        tokenizer.pad_token_id,
    )

    if is_main_process(training_args):
        validate_and_write_resume_manifest(output_root, resume_manifest, cv_args)
        save_split_plan(
            output_root,
            splits,
            selected_fold_ids,
            cv_args,
            loaded.pool_part_sizes,
            loaded.pool_labels,
            loaded.pool_group_keys,
            loaded.synthetic_labels,
            pool_provenance,
        )
        write_json(
            output_root / "resolved_protocol.json",
            {
                "model_arguments": vars(model_args),
                "data_arguments": vars(data_args),
                "training_arguments": training_args.to_dict(),
                "derived_training_arguments": {
                    "effective_train_batch_size_per_process": (
                        training_args.per_device_train_batch_size
                        * training_args.gradient_accumulation_steps
                    ),
                    "precision": "bf16" if training_args.bf16 else "fp32",
                    "embedding_gaussian_noise": {
                        "enabled": training_args.embedding_noise_std > 0.0,
                        "mean": 0.0,
                        "standard_deviation": training_args.embedding_noise_std,
                        "injection_point": (
                            "encoder_input_after_embedding_layer_norm_and_dropout"
                        ),
                        "training_only": True,
                        "resampling": "every_training_forward_pass",
                        "padding_tokens_excluded": True,
                        "padding_token_id": tokenizer.pad_token_id,
                        "implementation": resume_manifest["training_protocol"][
                            "embedding_gaussian_noise"
                        ]["implementation"],
                    },
                    "fold_initial_model_paths": {
                        str(fold_id): resolve_fold_model_name_or_path(
                            model_args, cv_args, fold_id
                        )
                        for fold_id in selected_fold_ids
                    },
                },
                "cross_validation_arguments": vars(cv_args),
                "model_initialization_protocol": resume_manifest[
                    "model_initialization_protocol"
                ],
                "dataset_task_name": loaded.summary.get("task_name"),
                "dataset_integrity": loaded.summary.get("integrity"),
                "fold_pool_provenance": pool_provenance,
                "fixed_test_size": fixed_test_size,
                "note": protocol_comparability_note(cv_args),
            },
        )

    selected_display = [fold_id + 1 for fold_id in selected_fold_ids]
    LOGGER.info(
        "Selected fold numbers (one-based): %s; fold pool provenance: %s; "
        "train-only synthetic augmentation size: %d; fixed test size: %s",
        selected_display,
        pool_provenance,
        len(loaded.synthetic_labels),
        fixed_test_size if fixed_test_size is not None else "none",
    )
    if cv_args.dry_run:
        LOGGER.info("Dry run complete; no model was loaded or trained.")
        return

    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    fold_results: List[Dict[str, Any]] = []
    test_probabilities: List[np.ndarray] = []
    test_labels_reference: Optional[np.ndarray] = None
    expected_test_labels = (
        np.asarray(_dataset_labels(loaded.test), dtype=np.int64)
        if loaded.test is not None
        else None
    )

    folds_to_train = list(selected_fold_ids)
    if cv_args.resume_kfold:
        folds_to_train = []
        for fold_id in selected_fold_ids:
            resumed_fold = load_completed_fold(
                output_root,
                fold_id,
                expected_test_size=fixed_test_size,
                expected_num_labels=num_labels,
                expected_compatibility_sha256=(
                    resume_manifest["compatibility_sha256"]
                    if cv_args.strict_resume_compatibility
                    else None
                ),
                expected_test_labels=expected_test_labels,
                expected_saved_model=training_args.save_model,
            )
            if resumed_fold is None:
                folds_to_train.append(fold_id)
                continue
            fold_result, fold_probabilities, fold_test_labels = resumed_fold
            if loaded.test is not None:
                if fold_probabilities is None or fold_test_labels is None:
                    raise RuntimeError("Resumed fold is missing required test artifacts.")
                if test_labels_reference is None:
                    test_labels_reference = fold_test_labels
                elif not np.array_equal(test_labels_reference, fold_test_labels):
                    raise RuntimeError(
                        "Resumed fold test labels do not match the first resumed fold."
                    )
                test_probabilities.append(fold_probabilities)
            fold_results.append(fold_result)

        if is_main_process(training_args) and fold_results:
            write_json(output_root / "partial_fold_results.json", {"folds": fold_results})

    fold_iterator = tqdm(
        folds_to_train,
        desc="Selected CV folds",
        unit="fold",
        disable=not is_main_process(training_args),
    )
    for fold_id in fold_iterator:
        fold_iterator.set_postfix_str(f"fold {fold_id + 1}/{cv_args.total_folds}")
        train_indices, validation_indices = splits[fold_id]
        fold_pool_train = Subset(loaded.fold_pool, train_indices.tolist())
        if loaded.synthetic_train is None:
            fold_train: Dataset = fold_pool_train
        else:
            fold_train = ConcatDataset([fold_pool_train, loaded.synthetic_train])
        fold_validation = Subset(loaded.fold_pool, validation_indices.tolist())
        fold_model_name_or_path = resolve_fold_model_name_or_path(
            model_args,
            cv_args,
            fold_id,
        )

        LOGGER.info(
            "Starting fold %d/%d: pool_train=%d (%s), synthetic_augmentation=%d, "
            "total_train=%d, validation=%d, initial_model=%s",
            fold_id + 1,
            cv_args.total_folds,
            len(fold_pool_train),
            pool_provenance,
            len(loaded.synthetic_labels),
            len(fold_train),
            len(fold_validation),
            fold_model_name_or_path,
        )
        attempt_records: List[Dict[str, Any]] = []
        accepted_fold_result: Optional[Dict[str, Any]] = None
        accepted_probabilities: Optional[np.ndarray] = None
        accepted_test_labels: Optional[np.ndarray] = None
        maximum_attempts = cv_args.max_fold_restarts + 1
        attempt_iterator = tqdm(
            range(maximum_attempts),
            desc=f"Fold {fold_id + 1} attempts",
            unit="attempt",
            leave=False,
            disable=not is_main_process(training_args),
        )
        for attempt_index in attempt_iterator:
            attempt_seed = fold_attempt_seed(
                training_args.seed,
                attempt_index,
                cv_args.fold_attempt_seed_start,
            )
            attempt_iterator.set_postfix_str(f"seed {attempt_seed}")
            fold_args = make_fold_training_args(
                training_args,
                fold_id,
                attempt_index,
                attempt_seed,
            )
            resume_checkpoint = (
                find_latest_checkpoint(Path(fold_args.output_dir))
                if cv_args.resume_kfold and not fold_args.save_only_model
                else None
            )
            LOGGER.info(
                "Fold %d attempt %d/%d uses model seed=%d%s.",
                fold_id + 1,
                attempt_index + 1,
                maximum_attempts,
                attempt_seed,
                " and resumes a checkpoint" if resume_checkpoint is not None else "",
            )
            transformers.set_seed(attempt_seed)
            model = build_model(
                fold_model_name_or_path,
                model_args,
                fold_args,
                num_labels,
                tokenizer.pad_token_id,
            )
            head_initialization: Dict[str, Any] = {
                "enabled": cv_args.reinitialize_classifier_head,
                "policy_effective": cv_args.reinitialize_classifier_head,
                "applied": False,
                "applied_this_process": False,
                "reason": (
                    "checkpoint_resume"
                    if cv_args.reinitialize_classifier_head
                    and resume_checkpoint is not None
                    else "disabled"
                ),
                "seed": (
                    attempt_seed if cv_args.reinitialize_classifier_head else None
                ),
            }
            if (
                cv_args.reinitialize_classifier_head
                and resume_checkpoint is None
            ):
                head_initialization = reinitialize_sequence_classification_head(
                    model,
                    num_labels,
                    attempt_seed,
                )
            callbacks: List[transformers.TrainerCallback] = [
                transformers.EarlyStoppingCallback(
                    early_stopping_patience=fold_args.early_stopping_patience
                )
            ]
            if cv_args.early_stop_hard_collapsed_attempt:
                callbacks.append(
                    StopHardCollapsedAttemptCallback(
                        num_labels=num_labels,
                        mcc_threshold=cv_args.collapse_mcc_threshold,
                    )
                )
            trainer = transformers.Trainer(
                model=model,
                processing_class=tokenizer,
                args=fold_args,
                preprocess_logits_for_metrics=preprocess_logits_for_metrics,
                compute_metrics=compute_metrics,
                train_dataset=fold_train,
                eval_dataset=fold_validation,
                data_collator=data_collator,
                callbacks=[*callbacks, BestOnlyCheckpointCallback()],
            )
            if resume_checkpoint is None:
                train_result = trainer.train()
            else:
                LOGGER.info(
                    "Resuming fold %d attempt %d from %s.",
                    fold_id + 1,
                    attempt_index + 1,
                    resume_checkpoint,
                )
                train_result = trainer.train(
                    resume_from_checkpoint=str(resume_checkpoint)
                )
            validation_metrics = trainer.evaluate(
                eval_dataset=fold_validation,
                metric_key_prefix="validation",
            )
            collapse_reasons = collapsed_fold_reasons(
                validation_metrics,
                num_labels,
                cv_args.collapse_mcc_threshold,
                cv_args.collapse_min_class_fraction,
            )
            attempt_record = {
                "attempt_number_one_based": attempt_index + 1,
                "training_seed": attempt_seed,
                "embedding_noise_std": fold_args.embedding_noise_std,
                "classifier_head_initialization": head_initialization,
                "initial_model_name_or_path": fold_model_name_or_path,
                "run_compatibility_sha256": resume_manifest[
                    "compatibility_sha256"
                ],
                "status": "collapsed" if collapse_reasons else "accepted",
                "collapse_reasons": collapse_reasons,
                "best_checkpoint": trainer.state.best_model_checkpoint,
                "best_metric": trainer.state.best_metric,
                "train_metrics": train_result.metrics,
                "validation_metrics": validation_metrics,
            }
            attempt_records.append(attempt_record)

            if trainer.is_world_process_zero():
                trainer.save_metrics("train", train_result.metrics)
                trainer.save_metrics("validation", validation_metrics)
                write_json(
                    Path(fold_args.output_dir) / "attempt_result.json",
                    attempt_record,
                )

            if collapse_reasons:
                LOGGER.warning(
                    "Rejected collapsed fold %d attempt %d/%d (seed=%d): %s",
                    fold_id + 1,
                    attempt_index + 1,
                    maximum_attempts,
                    attempt_seed,
                    "; ".join(collapse_reasons),
                )
                del trainer, model, train_result, validation_metrics
                release_fold_memory()
                continue

            test_output: Optional[Any] = None
            test_logits: Optional[np.ndarray] = None
            fold_probabilities: Optional[np.ndarray] = None
            fold_test_labels: Optional[np.ndarray] = None
            test_metrics: Optional[Dict[str, Any]] = None
            if loaded.test is not None:
                original_preprocessor = trainer.preprocess_logits_for_metrics
                trainer.preprocess_logits_for_metrics = None
                test_output = trainer.predict(
                    loaded.test,
                    ignore_keys=["hidden_states"],
                    metric_key_prefix="test",
                )
                trainer.preprocess_logits_for_metrics = original_preprocessor
                test_logits = _unwrap_predictions(test_output.predictions)
                if test_logits.ndim != 2 or test_logits.shape[1] != num_labels:
                    raise ValueError(
                        "Expected test logits shaped [examples, labels], got "
                        f"{test_logits.shape}."
                    )
                fold_probabilities = _softmax(test_logits)
                fold_test_labels = np.asarray(test_output.label_ids).reshape(-1)
                test_metrics = test_output.metrics

            if trainer.is_world_process_zero():
                if test_metrics is not None:
                    trainer.save_metrics("test", test_metrics)
                    np.savez_compressed(
                        Path(fold_args.output_dir) / "test_predictions.npz",
                        logits=test_logits,
                        probabilities=fold_probabilities,
                        labels=fold_test_labels,
                    )
                if attempt_index > 0:
                    canonical_fold_dir = output_root / f"fold_{fold_id + 1}"
                    write_json(
                        canonical_fold_dir / "train_results.json",
                        train_result.metrics,
                    )
                    write_json(
                        canonical_fold_dir / "validation_results.json",
                        validation_metrics,
                    )
                    combined_metrics = {
                        **train_result.metrics,
                        **validation_metrics,
                    }
                    if test_metrics is not None:
                        write_json(
                            canonical_fold_dir / "test_results.json",
                            test_metrics,
                        )
                        combined_metrics.update(test_metrics)
                        np.savez_compressed(
                            canonical_fold_dir / "test_predictions.npz",
                            logits=test_logits,
                            probabilities=fold_probabilities,
                            labels=fold_test_labels,
                        )
                    write_json(
                        canonical_fold_dir / "all_results.json",
                        combined_metrics,
                    )
                if fold_args.save_model:
                    trainer.save_state()
                    save_model_with_remote_code(
                        trainer,
                        fold_args.output_dir,
                        fold_model_name_or_path,
                    )
                    if attempt_index > 0:
                        trainer.state.save_to_json(
                            str(canonical_fold_dir / "trainer_state.json")
                        )
                        save_model_with_remote_code(
                            trainer,
                            str(canonical_fold_dir),
                            fold_model_name_or_path,
                        )

            accepted_probabilities = fold_probabilities
            accepted_test_labels = fold_test_labels
            accepted_fold_result = {
                "fold_id_zero_based": fold_id,
                "fold_number_one_based": fold_id + 1,
                "fold_pool_provenance": pool_provenance,
                "fold_pool_train_size": len(fold_pool_train),
                "real_train_size": (
                    len(fold_pool_train) if pool_provenance == "real_nt" else 0
                ),
                "synthetic_pool_train_size": (
                    len(fold_pool_train) if pool_provenance == "synthetic" else 0
                ),
                "synthetic_train_size": len(loaded.synthetic_labels),
                "train_size": len(fold_train),
                "validation_size": len(fold_validation),
                "selected_attempt_number_one_based": attempt_index + 1,
                "training_seed": attempt_seed,
                "embedding_noise_std": fold_args.embedding_noise_std,
                "classifier_head_initialization": head_initialization,
                "initial_model_name_or_path": fold_model_name_or_path,
                "run_compatibility_sha256": resume_manifest[
                    "compatibility_sha256"
                ],
                "best_checkpoint": trainer.state.best_model_checkpoint,
                "best_metric": trainer.state.best_metric,
                "train_metrics": train_result.metrics,
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
                "attempts": attempt_records,
            }
            if trainer.is_world_process_zero():
                write_json(
                    output_root / f"fold_{fold_id + 1}" / "fold_result.json",
                    accepted_fold_result,
                )

            del test_logits, test_output, trainer, model, train_result
            del validation_metrics, test_metrics
            release_fold_memory()
            break

        missing_test_artifacts = loaded.test is not None and (
            accepted_probabilities is None or accepted_test_labels is None
        )
        if accepted_fold_result is None or missing_test_artifacts:
            attempted_seeds = [record["training_seed"] for record in attempt_records]
            raise RuntimeError(
                f"Fold {fold_id + 1} collapsed for all seeds {attempted_seeds}; "
                "no collapsed result was accepted. Increase --max_fold_restarts or "
                "inspect the saved attempt_result.json files."
            )

        if loaded.test is not None:
            if accepted_probabilities is None or accepted_test_labels is None:
                raise RuntimeError("Accepted fold is missing required test artifacts.")
            if test_labels_reference is None:
                test_labels_reference = accepted_test_labels
            elif not np.array_equal(test_labels_reference, accepted_test_labels):
                raise RuntimeError("Test label order changed between folds.")
            test_probabilities.append(accepted_probabilities)
        fold_results.append(accepted_fold_result)
        if is_main_process(training_args):
            write_json(output_root / "partial_fold_results.json", {"folds": fold_results})

        del fold_pool_train, fold_train, fold_validation
        release_fold_memory()

    validation_aggregate = aggregate_metrics(
        [result["validation_metrics"] for result in fold_results]
    )
    mean_test_probabilities: Optional[np.ndarray] = None
    ensemble_test_metrics: Optional[Dict[str, float]] = None
    test_aggregate: Dict[str, Any] = {}
    primary_test_mcc: Optional[Dict[str, Any]] = None
    if loaded.test is not None:
        if test_labels_reference is None or not test_probabilities:
            raise RuntimeError("No test predictions are available for aggregation.")
        mean_test_probabilities = np.mean(
            np.stack(test_probabilities, axis=0), axis=0
        )
        ensemble_test_metrics = calculate_classification_metrics(
            mean_test_probabilities,
            test_labels_reference,
        )
        test_aggregate = aggregate_metrics(
            [result["test_metrics"] for result in fold_results]
        )
        primary_test_mcc = test_aggregate.get("test_mcc")
        if primary_test_mcc is None:
            raise RuntimeError("The fold aggregate is missing the primary test MCC metric.")
    final_summary = {
        "protocol": protocol_description(cv_args),
        "selected_fold_ids_zero_based": selected_fold_ids,
        "selected_fold_numbers_one_based": selected_display,
        "fold_pool_provenance": pool_provenance,
        "fixed_test_present": loaded.test is not None,
        "synthetic_train_size_per_fold": len(loaded.synthetic_labels),
        "synthetic_never_in_validation_or_test": not pool_is_synthetic,
        "embedding_gaussian_noise": {
            "enabled": training_args.embedding_noise_std > 0.0,
            "mean": 0.0,
            "standard_deviation": training_args.embedding_noise_std,
            "training_only": True,
            "resampling": "every_training_forward_pass",
            "test_noise_disabled": True,
            "implementation": resume_manifest["training_protocol"][
                "embedding_gaussian_noise"
            ]["implementation"],
        },
        "folds": fold_results,
        "validation_aggregate": validation_aggregate,
        "test_aggregate": test_aggregate,
        "primary_test_mcc_across_folds": primary_test_mcc,
        "soft_voting_ensemble_test_metrics": ensemble_test_metrics,
        "comparability_note": protocol_comparability_note(cv_args),
    }
    if is_main_process(training_args):
        write_json(output_root / "cross_validation_results.json", final_summary)
        if mean_test_probabilities is not None and test_labels_reference is not None:
            np.savez_compressed(
                output_root / "ensemble_test_predictions.npz",
                probabilities=mean_test_probabilities,
                predictions=np.argmax(mean_test_probabilities, axis=-1),
                labels=test_labels_reference,
            )

    if primary_test_mcc is not None and ensemble_test_metrics is not None:
        LOGGER.info(
            "Completed folds %s; primary test MCC mean=%.6f, SE=%.6f; "
            "supplemental soft-voting ensemble MCC=%.6f",
            selected_display,
            primary_test_mcc["mean"],
            primary_test_mcc["sem"],
            ensemble_test_metrics["mcc"],
        )
    else:
        validation_mcc = validation_aggregate.get("validation_mcc")
        if validation_mcc is None:
            raise RuntimeError("The fold aggregate is missing validation MCC.")
        LOGGER.info(
            "Completed folds %s without a fixed test; validation MCC mean=%.6f, "
            "SE=%.6f.",
            selected_display,
            validation_mcc["mean"],
            validation_mcc["sem"],
        )


if __name__ == "__main__":
    train()
