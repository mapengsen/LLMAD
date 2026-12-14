#!/usr/bin/env python
"""Two-stage online EvoAug training for revised-NT DNABERT-2 data.

This is an experiment-specific entry point.  It deliberately does not modify or
import the protocol validation in ``train_nt_kfold.py`` because that baseline
engine is locked to a different 10-fold/MCC-selection protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import logging
import math
import os
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import sklearn.metrics
import torch
import transformers
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, Subset
from tqdm.auto import tqdm


LOGGER = logging.getLogger("dnabert2_evoaug")
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = Path(
    os.environ.get("DNABERT2_EVOAUG_REPO_ROOT", str(SCRIPT_PATH.parents[4]))
).resolve()
FINETUNE_DIR = REPO_ROOT / "compared_models/models/DNABERT_2/finetune"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))

from train import BestOnlyCheckpointCallback, disable_legacy_triton_flash_attention  # noqa: E402


DNA_ALPHABET = np.asarray(list("ACGT"))
EVOAUG_ORDER = ("deletion", "insertion", "translocation", "mutation")
REPORT_METRICS = ("mcc", "accuracy", "f1", "auroc")
REMOTE_CODE_FILES = (
    "configuration_bert.py",
    "bert_layers.py",
    "bert_padding.py",
    "flash_attn_triton.py",
)
COMMON_EXPECTED_SHA256 = {
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/config.json": (
        "ba9bdafaff0cc3e30556927474d4a179519a9864012bed2628e9f1bc23c84bfd"
    ),
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/pytorch_model.bin": (
        "7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba"
    ),
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/tokenizer.json": (
        "5d178e8ce2ba55df97fff197f4b30f40133b95d7096be398c2df6b526c5d8cd3"
    ),
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/configuration_bert.py": (
        "95fc868641b87bbcd7a32d2cd7b9f4769c27592e129daf167d14b5b8c74ec4c5"
    ),
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/bert_layers.py": (
        "317ad7e9667980ac724c07f0174ba265c8446ca5230f6b473068ff1b911edcf9"
    ),
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/bert_padding.py": (
        "44d1c68afb1f585fdc66c150d4c60f1ed44a89c006abc57d50531d71940d7421"
    ),
    "compared_models/models/DNABERT_2/weights/DNABERT-2-117M/flash_attn_triton.py": (
        "568d1ac3beca0b5e1df528a1f136aa19b6489a616fcf3784f33336a50bb1de81"
    ),
}
TASK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "enhancers": {
        "learning_rate": 1e-4,
        "pool_rows": 30_000,
        "test_rows": 3_000,
        "sequence_length_bp": 400,
        "sha256": {
            "data/NT/enhancers/train.parquet": (
                "ee43317726a5f3340809ec09a90acea7737748c7fcbd50e8ccb8916835355577"
            ),
            "data/NT/enhancers/test.parquet": (
                "fa97226c8e06da73e4e865098ae704d7bb766c9a32442d239a715c01b9557fef"
            ),
            "data/processed_benchmark/NT_revised_only_dnabert2/enhancers/train.csv": (
                "89e2317d7929988eb19365ed3e9dac0872d849e1c4ddc7fc63c29efe5a62be24"
            ),
            "data/processed_benchmark/NT_revised_only_dnabert2/enhancers/dev.csv": (
                "96ee0224e4df59f957eba1ded25e9b631d331adb87b5b6dfbdb1b676c4d843c7"
            ),
            "data/processed_benchmark/NT_revised_only_dnabert2/enhancers/test.csv": (
                "308d779b04f98e3a840a2f3c00a00c3c4ee6bd0ec3b7f2a9dfacbddbdd6fdc2e"
            ),
        },
    },
    "promoter_all": {
        "learning_rate": 2e-5,
        "pool_rows": 30_000,
        "test_rows": 1_584,
        "sequence_length_bp": 300,
        "sha256": {
            "data/NT/promoter_all/train.parquet": (
                "9ff9dce44d53dc66eff810cdff2187f98e9b9c9c2e52a05fe17d4eb9240b8b14"
            ),
            "data/NT/promoter_all/test.parquet": (
                "f13c2264a759cb7c11010b5854fa818c114c7855f8e1e52dfb2988ef8428c8c1"
            ),
            "data/processed_benchmark/NT_revised_only_dnabert2/promoter_all/train.csv": (
                "3daef572f50d9894aa5836f29252bd55f07d197943ae8f8697a69aba4cc2a757"
            ),
            "data/processed_benchmark/NT_revised_only_dnabert2/promoter_all/dev.csv": (
                "a3573d9380b2be9378d246bae9836f2ecb1dfd2b5298266c25366b253021ec6c"
            ),
            "data/processed_benchmark/NT_revised_only_dnabert2/promoter_all/test.csv": (
                "c4f4e78e1f7bd0739ef2f23c72e8477791ce14e8bd23298c26ea2bed68fe253e"
            ),
        },
    },
}
# Backward-compatible enhancer input set for the existing enhancer launcher.
EXPECTED_SHA256 = {
    **COMMON_EXPECTED_SHA256,
    **TASK_CONFIGS["enhancers"]["sha256"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("prepare", "stage1", "select", "stage2", "aggregate"),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=(
            REPO_ROOT
            / "data/processed_benchmark/NT_revised_only_dnabert2/enhancers"
        ),
    )
    parser.add_argument(
        "--model-name-or-path",
        type=Path,
        default=(
            REPO_ROOT
            / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M"
        ),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fold-id", type=int)
    parser.add_argument("--max-augs-per-seq", type=int)
    parser.add_argument("--stage1-model", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    args.model_name_or_path = args.model_name_or_path.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.stage1_model is not None:
        args.stage1_model = args.stage1_model.expanduser().resolve()
    validate_cli(args)
    return args


def validate_cli(args: argparse.Namespace) -> None:
    expected_data_path = (
        REPO_ROOT / "data/processed_benchmark/NT_revised_only_dnabert2/enhancers"
    ).resolve()
    expected_model_path = (
        REPO_ROOT / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M"
    ).resolve()
    if args.data_path != expected_data_path:
        raise ValueError(f"This experiment fixes --data-path at {expected_data_path}")
    if args.model_name_or_path != expected_model_path:
        raise ValueError(
            f"This experiment fixes --model-name-or-path at {expected_model_path}"
        )
    if args.seed != 42:
        raise ValueError("This experiment fixes --seed at 42")
    if not math.isclose(args.learning_rate, 1e-4, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("This experiment requires --learning-rate 1e-4")
    if args.train_batch_size != 64 or args.eval_batch_size != 64:
        raise ValueError("This experiment requires train/eval batch size 64")
    if args.num_workers != 4:
        raise ValueError("This experiment fixes --num-workers at 4")
    if args.mode in {"stage1", "stage2"}:
        if args.fold_id not in range(4):
            raise ValueError("--fold-id must be one of 0,1,2,3")
    if args.mode == "stage1" and args.max_augs_per_seq not in {1, 2, 3}:
        raise ValueError("Stage 1 requires --max-augs-per-seq in {1,2,3}")
    if args.mode == "stage2" and args.stage1_model is not None:
        if not args.smoke_test:
            raise ValueError(
                "--stage1-model is reserved for smoke tests; full Stage 2 must "
                "use max_augs_selection.json produced from validation only"
            )
        if args.max_augs_per_seq not in {1, 2, 3}:
            raise ValueError(
                "Stage 2 with --stage1-model also requires its selected "
                "--max-augs-per-seq"
            )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_protected_inputs(show_progress: bool = True) -> Dict[str, str]:
    actual: Dict[str, str] = {}
    inputs: Iterable[Tuple[str, str]] = EXPECTED_SHA256.items()
    if show_progress:
        inputs = tqdm(inputs, desc="Verifying protected inputs", unit="file")
    for relative_path, expected in inputs:
        path = REPO_ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing protected input: {path}")
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(
                f"SHA-256 mismatch for {path}: expected {expected}, got {digest}"
            )
        actual[relative_path] = digest
    return actual


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def compatibility_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        json_safe(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_run_compatibility(args: argparse.Namespace) -> str:
    manifest_path = args.output_root / "run_manifest.json"
    manifest = read_json(manifest_path)
    expected_values = {
        "script_sha256": sha256_file(SCRIPT_PATH),
        "seed": args.seed,
        "model_name_or_path": str(args.model_name_or_path),
        "data_path": str(args.data_path),
        "output_root": str(args.output_root),
    }
    mismatches = {
        key: {"expected": expected, "actual": manifest.get(key)}
        for key, expected in expected_values.items()
        if manifest.get(key) != expected
    }
    training = manifest.get("training", {})
    for key, expected in (
        ("learning_rate", args.learning_rate),
        ("train_batch_size", args.train_batch_size),
        ("eval_batch_size", args.eval_batch_size),
    ):
        actual = training.get(key)
        if actual != expected:
            mismatches[f"training.{key}"] = {"expected": expected, "actual": actual}
    if mismatches:
        raise ValueError(
            "Prepared run manifest is incompatible with this worker: "
            f"{mismatches}"
        )
    fingerprint = manifest.get("run_compatibility_sha256")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError(f"Missing compatibility fingerprint in {manifest_path}")
    compatibility_payload = manifest.get("run_compatibility_payload")
    if not isinstance(compatibility_payload, dict):
        raise ValueError(f"Missing compatibility payload in {manifest_path}")
    recomputed_fingerprint = compatibility_sha256(compatibility_payload)
    if recomputed_fingerprint != fingerprint:
        raise ValueError(f"Compatibility fingerprint is corrupt in {manifest_path}")
    current_hashes = verify_protected_inputs(show_progress=False)
    if compatibility_payload.get("protected_input_sha256") != current_hashes:
        raise ValueError("Protected data/model inputs changed after prepare mode")
    return fingerprint


def read_sequence_csv(path: Path) -> Tuple[List[str], np.ndarray]:
    sequences: List[str] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or len(header) != 2:
            raise ValueError(f"Expected a two-column CSV with header: {path}")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Malformed row {row_number} in {path}")
            sequence = row[0].strip().upper()
            label = int(row[1])
            if not sequence or set(sequence) - set("ACGT"):
                raise ValueError(f"Non-ACGT sequence at row {row_number} in {path}")
            if label not in {0, 1}:
                raise ValueError(f"Non-binary label at row {row_number} in {path}")
            sequences.append(sequence)
            labels.append(label)
    return sequences, np.asarray(labels, dtype=np.int64)


def load_real_pool(data_path: Path) -> Tuple[List[str], np.ndarray]:
    train_sequences, train_labels = read_sequence_csv(data_path / "train.csv")
    dev_sequences, dev_labels = read_sequence_csv(data_path / "dev.csv")
    sequences = train_sequences + dev_sequences
    labels = np.concatenate([train_labels, dev_labels])
    if len(sequences) != 30_000:
        raise ValueError(f"Expected 30,000 real training-pool rows, got {len(sequences)}")
    return sequences, labels


def load_fixed_test(data_path: Path) -> Tuple[List[str], np.ndarray]:
    sequences, labels = read_sequence_csv(data_path / "test.csv")
    if len(sequences) != 3_000:
        raise ValueError(f"Expected 3,000 fixed test rows, got {len(sequences)}")
    return sequences, labels


def label_counts(labels: np.ndarray) -> Dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(unique, counts)}


def build_splits(pool_size: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    splitter = KFold(n_splits=4, shuffle=True, random_state=seed)
    return [
        (train_indices.astype(np.int64), validation_indices.astype(np.int64))
        for train_indices, validation_indices in splitter.split(np.arange(pool_size))
    ]


def save_fold_plan(
    output_root: Path,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    labels: np.ndarray,
    seed: int,
) -> None:
    arrays: Dict[str, np.ndarray] = {}
    fold_records: List[Dict[str, Any]] = []
    for fold_id, (train_indices, validation_indices) in enumerate(splits):
        arrays[f"fold_{fold_id + 1}_train_indices"] = train_indices
        arrays[f"fold_{fold_id + 1}_validation_indices"] = validation_indices
        fold_records.append(
            {
                "fold_id_zero_based": fold_id,
                "fold_number_one_based": fold_id + 1,
                "train_rows": len(train_indices),
                "validation_rows": len(validation_indices),
                "train_label_counts": label_counts(labels[train_indices]),
                "validation_label_counts": label_counts(labels[validation_indices]),
            }
        )
    np.savez_compressed(output_root / "fold_indices.npz", **arrays)
    write_json(
        output_root / "fold_plan.json",
        {
            "splitter": "sklearn.model_selection.KFold",
            "n_splits": 4,
            "shuffle": True,
            "random_state": seed,
            "pool_order": "processed train.csv followed by processed dev.csv",
            "test_in_splitter": False,
            "folds": fold_records,
        },
    )


def load_fold_indices(output_root: Path, fold_id: int) -> Tuple[np.ndarray, np.ndarray]:
    plan_path = output_root / "fold_indices.npz"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Run prepare mode first: {plan_path}")
    with np.load(plan_path) as plan:
        train_indices = plan[f"fold_{fold_id + 1}_train_indices"].astype(np.int64)
        validation_indices = plan[
            f"fold_{fold_id + 1}_validation_indices"
        ].astype(np.int64)
    return train_indices, validation_indices


def random_dna(length: int, rng: Any) -> str:
    if length <= 0:
        return ""
    return "".join(DNA_ALPHABET[rng.randint(0, 4, size=length)].tolist())


@dataclass
class EvoAugStringAdapter:
    """String-level adaptation of EvoAug applied before DNABERT-2 tokenization."""

    max_augs_per_seq: int
    deletion_min: int = 0
    deletion_max: int = 30
    translocation_min: int = 0
    translocation_max: int = 20
    insertion_min: int = 0
    insertion_max: int = 20
    mutation_fraction: float = 0.05
    hard_aug: bool = False

    def __post_init__(self) -> None:
        if self.max_augs_per_seq not in {1, 2, 3}:
            raise ValueError("max_augs_per_seq must be 1, 2, or 3")
        if self.hard_aug:
            raise ValueError("This experiment requires hard_aug=False")

    def _deletion(self, sequence: str, rng: Any) -> Tuple[str, Dict[str, int]]:
        length = len(sequence)
        if length < self.deletion_max:
            raise ValueError("Sequence is shorter than deletion_max")
        padding = random_dna(self.deletion_max, rng)
        delete_length = int(rng.randint(self.deletion_min, self.deletion_max + 1))
        delete_index = int(rng.randint(0, length - self.deletion_max + 1))
        left_padding = delete_length // 2
        right_padding = delete_length - left_padding
        augmented = (
            padding[:left_padding]
            + sequence[:delete_index]
            + sequence[delete_index + delete_length :]
            + (padding[self.deletion_max - right_padding :] if right_padding else "")
        )
        if len(augmented) != length:
            raise AssertionError("Deletion failed to preserve sequence length")
        return augmented, {"length": delete_length, "index": delete_index}

    def _translocation(self, sequence: str, rng: Any) -> Tuple[str, Dict[str, int]]:
        shift = int(
            rng.randint(self.translocation_min, self.translocation_max + 1)
        )
        if float(rng.rand()) < 0.5:
            shift = -shift
        if shift > 0:
            augmented = sequence[-shift:] + sequence[:-shift]
        elif shift < 0:
            left = -shift
            augmented = sequence[left:] + sequence[:left]
        else:
            augmented = sequence
        return augmented, {"shift": shift}

    def _insertion(self, sequence: str, rng: Any) -> Tuple[str, Dict[str, int]]:
        original_length = len(sequence)
        insertion_dna = random_dna(self.insertion_max, rng)
        insert_length = int(rng.randint(self.insertion_min, self.insertion_max + 1))
        insert_index = int(rng.randint(0, original_length))
        beginning_padding = (self.insertion_max - insert_length) // 2
        ending_padding = self.insertion_max - insert_length - beginning_padding
        augmented = (
            insertion_dna[:beginning_padding]
            + sequence[:insert_index]
            + insertion_dna[
                beginning_padding : beginning_padding + insert_length
            ]
            + sequence[insert_index:]
            + (
                insertion_dna[self.insertion_max - ending_padding :]
                if ending_padding
                else ""
            )
        )
        if len(augmented) != original_length + self.insertion_max:
            raise AssertionError("Insertion failed to reproduce EvoAug L+insert_max")
        return augmented, {"length": insert_length, "index": insert_index}

    def _mutation(self, sequence: str, rng: Any) -> Tuple[str, Dict[str, int]]:
        length = len(sequence)
        mutation_count = round(self.mutation_fraction / 0.75 * length)
        mutation_indices = np.argsort(rng.rand(length))[:mutation_count]
        mutation_bases = DNA_ALPHABET[
            rng.randint(0, 4, size=mutation_count)
        ].tolist()
        characters = list(sequence)
        actual_changes = 0
        for index, base in zip(mutation_indices.tolist(), mutation_bases):
            actual_changes += int(characters[index] != base)
            characters[index] = base
        return "".join(characters), {
            "draw_count": int(mutation_count),
            "actual_changes": int(actual_changes),
        }

    def apply(
        self,
        sequence: str,
        rng: Any = np.random,
        return_trace: bool = False,
    ) -> Any:
        number_of_augmentations = int(rng.randint(1, self.max_augs_per_seq + 1))
        selected_indices = sorted(
            int(index)
            for index in rng.choice(
                len(EVOAUG_ORDER),
                size=number_of_augmentations,
                replace=False,
            ).tolist()
        )
        augmented = sequence
        operations: List[Dict[str, Any]] = []
        insertion_selected = False
        for operation_index in selected_indices:
            operation = EVOAUG_ORDER[operation_index]
            if operation == "deletion":
                augmented, parameters = self._deletion(augmented, rng)
            elif operation == "translocation":
                augmented, parameters = self._translocation(augmented, rng)
            elif operation == "insertion":
                augmented, parameters = self._insertion(augmented, rng)
                insertion_selected = True
            elif operation == "mutation":
                augmented, parameters = self._mutation(augmented, rng)
            else:  # pragma: no cover - EVOAUG_ORDER is fixed above
                raise AssertionError(f"Unexpected operation: {operation}")
            operations.append({"name": operation, "parameters": parameters})

        # EvoAug's RobustModel pads Stage-1 training examples that did not draw
        # RandomInsertion so all augmented tensors have L + insert_max length.
        # Validation/test/Stage 2 do not pass through this adapter.
        applied_unselected_insertion_padding = False
        if not insertion_selected and self.insertion_max:
            augmented += random_dna(self.insertion_max, rng)
            applied_unselected_insertion_padding = True

        if return_trace:
            return augmented, {
                "selected_count": number_of_augmentations,
                "selected_operations": [record["name"] for record in operations],
                "operations": operations,
                "unselected_insertion_3prime_padding": (
                    applied_unselected_insertion_padding
                ),
                "input_length": len(sequence),
                "output_length": len(augmented),
            }
        return augmented


class RawSequenceDataset(Dataset):
    def __init__(
        self,
        sequences: Sequence[str],
        labels: np.ndarray,
        augmentation: Optional[EvoAugStringAdapter] = None,
    ):
        if len(sequences) != len(labels):
            raise ValueError("Sequence and label counts differ")
        self.sequences = list(sequences)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sequence = self.sequences[index]
        if self.augmentation is not None:
            # PyTorch/Trainer seeds Python, NumPy and Torch independently in
            # every DataLoader worker, so this is stochastic online while still
            # reproducible for a fixed seed and worker count.
            sequence = self.augmentation.apply(sequence)
        return {
            "sequence": sequence,
            "labels": int(self.labels[index]),
        }


@dataclass
class TokenizeCollator:
    tokenizer: transformers.PreTrainedTokenizerBase
    max_length: int = 512

    def __call__(self, instances: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
        sequences = [str(instance["sequence"]) for instance in instances]
        tokenized = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        batch = {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": torch.tensor(
                [int(instance["labels"]) for instance in instances],
                dtype=torch.long,
            ),
        }
        return batch


def set_global_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(logits)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def unwrap_logits(predictions: Any) -> np.ndarray:
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    return np.asarray(predictions)


def metrics_from_probabilities(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels).reshape(-1)
    predicted_labels = np.argmax(probabilities, axis=-1).reshape(-1)
    return {
        "accuracy": float(sklearn.metrics.accuracy_score(labels, predicted_labels)),
        "f1": float(
            sklearn.metrics.f1_score(
                labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "mcc": float(sklearn.metrics.matthews_corrcoef(labels, predicted_labels)),
        "precision": float(
            sklearn.metrics.precision_score(
                labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "recall": float(
            sklearn.metrics.recall_score(
                labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "auroc": float(sklearn.metrics.roc_auc_score(labels, probabilities[:, 1])),
    }


def compute_metrics(eval_prediction: Any) -> Dict[str, float]:
    logits = unwrap_logits(eval_prediction.predictions)
    probabilities = softmax(logits)
    return metrics_from_probabilities(probabilities, eval_prediction.label_ids)


def preprocess_logits_for_metrics(logits: Any, _: torch.Tensor) -> torch.Tensor:
    """Keep two-class logits while discarding DNABERT-2 hidden-state outputs."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits


class BaselineSchedulerTrainer(transformers.Trainer):
    """Keep the baseline MCC plateau scheduler separate from loss selection.

    Hugging Face normally drives ReduceLROnPlateau with
    ``metric_for_best_model``.  This experiment must retain the baseline's
    MCC/max scheduler while checkpointing and early stopping on validation
    loss, so the two signals are deliberately decoupled here.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.args.save_only_model = not (
            (self.args.fsdp or self.args.deepspeed) and self.args.load_best_model_at_end
        )
        self.args.save_total_limit = 1
        self.add_callback(BestOnlyCheckpointCallback())

    def _evaluate(
        self,
        trial: Any,
        ignore_keys_for_eval: Optional[List[str]],
        skip_scheduler: bool = False,
    ) -> Dict[str, float]:
        metrics = super()._evaluate(
            trial,
            ignore_keys_for_eval,
            skip_scheduler=True,
        )
        if (
            isinstance(
                self.lr_scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau,
            )
            and not skip_scheduler
        ):
            metric_name = "eval_mcc"
            if metric_name not in metrics:
                raise KeyError(
                    f"Baseline scheduler metric {metric_name!r} is absent; "
                    f"available metrics: {sorted(metrics)}"
                )
            self.lr_scheduler.step(metrics[metric_name])
        return metrics


def normalized_metrics(metrics: Mapping[str, Any], prefix: str) -> Dict[str, float]:
    normalized: Dict[str, float] = {}
    for metric in ("loss", "accuracy", "f1", "mcc", "precision", "recall", "auroc"):
        key = f"{prefix}_{metric}"
        if key in metrics:
            normalized[metric] = float(metrics[key])
    return normalized


def load_tokenizer(model_path: Path) -> transformers.PreTrainedTokenizerBase:
    return transformers.AutoTokenizer.from_pretrained(
        str(model_path),
        model_max_length=512,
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
    return model


def export_model(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizerBase,
    output_dir: Path,
    remote_code_source: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    for file_name in REMOTE_CODE_FILES:
        source = remote_code_source / file_name
        if not source.is_file():
            source = REPO_ROOT / (
                "compared_models/models/DNABERT_2/weights/DNABERT-2-117M"
            ) / file_name
        if not source.is_file():
            raise FileNotFoundError(f"Missing DNABERT-2 remote code: {file_name}")
        shutil.copy2(source, output_dir / file_name)


def training_arguments(
    output_dir: Path,
    run_name: str,
    seed: int,
    learning_rate: float,
    train_batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    stage: int,
    smoke_test: bool,
    device: str = "cuda",
    epochs: Optional[int] = None,
    precision: Optional[str] = None,
) -> transformers.TrainingArguments:
    if stage not in {1, 2}:
        raise ValueError("stage must be 1 or 2")
    fields = transformers.TrainingArguments.__dataclass_fields__
    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": run_name,
        "overwrite_output_dir": True,
        "do_train": True,
        "do_eval": True,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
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
        "num_train_epochs": 1.0 if smoke_test else (epochs if epochs is not None else (100.0 if stage == 1 else 5.0)),
        "max_steps": 2 if smoke_test and stage == 1 else (1 if smoke_test else -1),
        "eval_strategy": "epoch",
        "save_strategy": "epoch" if stage == 1 else "no",
        "logging_strategy": "steps",
        "logging_steps": 1 if smoke_test else 10,
        "load_best_model_at_end": stage == 1,
        "metric_for_best_model": "loss",
        "greater_is_better": False,
        "save_total_limit": 1,
        "seed": seed,
        "data_seed": seed,
        "bf16": device == "cuda" and precision != "fp32",
        "fp16": False,
        "tf32": False,
        "gradient_checkpointing": False,
        "dataloader_num_workers": num_workers,
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "report_to": [],
        "disable_tqdm": False,
    }
    if "eval_strategy" not in fields:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if device == "cpu":
        kwargs["use_cpu" if "use_cpu" in fields else "no_cuda"] = True
    if "save_only_model" in fields:
        kwargs["save_only_model"] = True
    return transformers.TrainingArguments(**kwargs)


def build_trainer(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizerBase,
    args: transformers.TrainingArguments,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    train_collator: TokenizeCollator,
) -> transformers.Trainer:
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": train_collator,
        "compute_metrics": compute_metrics,
        "preprocess_logits_for_metrics": preprocess_logits_for_metrics,
    }
    signature = inspect.signature(transformers.Trainer.__init__)
    if "processing_class" in signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if args.load_best_model_at_end:
        trainer_kwargs["callbacks"] = [
            transformers.EarlyStoppingCallback(early_stopping_patience=10)
        ]
    return BaselineSchedulerTrainer(**trainer_kwargs)


def runtime_manifest() -> Dict[str, Any]:
    device: Dict[str, Any] = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count_visible": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        device.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "device_total_memory_bytes": int(properties.total_memory),
            }
        )
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "device": device,
    }


def augmentation_audit(sequences: Sequence[str], seed: int) -> Dict[str, Any]:
    audit: Dict[str, Any] = {}
    for max_augs in tqdm((1, 2, 3), desc="Auditing EvoAug", unit="candidate"):
        adapter = EvoAugStringAdapter(max_augs_per_seq=max_augs)
        rng = np.random.RandomState(seed + max_augs)
        traces: List[Dict[str, Any]] = []
        selected_counts: List[int] = []
        for sequence in sequences[:128]:
            augmented, trace = adapter.apply(sequence, rng=rng, return_trace=True)
            if len(augmented) != len(sequence) + adapter.insertion_max:
                raise AssertionError("Stage-1 augmented length must be L+20")
            if set(augmented) - set("ACGT"):
                raise AssertionError("Augmentation generated a non-ACGT character")
            if not 1 <= trace["selected_count"] <= max_augs:
                raise AssertionError("hard_aug=False sampling is outside [1,max]")
            operation_positions = [
                EVOAUG_ORDER.index(name) for name in trace["selected_operations"]
            ]
            if operation_positions != sorted(operation_positions):
                raise AssertionError("Multiple augmentations were applied out of order")
            selected_counts.append(trace["selected_count"])
            if len(traces) < 5:
                traces.append(trace)
        audit[str(max_augs)] = {
            "examples_checked": min(128, len(sequences)),
            "selected_count_min": min(selected_counts),
            "selected_count_max": max(selected_counts),
            "trace_examples": traces,
        }
    operation_adapter = EvoAugStringAdapter(max_augs_per_seq=3)
    operation_rng = np.random.RandomState(seed + 1000)
    operation_checks: Dict[str, Any] = {}
    for operation_name in EVOAUG_ORDER:
        observed_parameters: List[Dict[str, int]] = []
        for _ in range(128):
            sequence = sequences[0]
            operation = getattr(operation_adapter, f"_{operation_name}")
            augmented, parameters = operation(sequence, operation_rng)
            expected_length = 420 if operation_name == "insertion" else 400
            if len(augmented) != expected_length or set(augmented) - set("ACGT"):
                raise AssertionError(f"Golden audit failed for {operation_name}")
            observed_parameters.append(parameters)
        operation_checks[operation_name] = {
            "examples_checked": len(observed_parameters),
            "parameter_examples": observed_parameters[:5],
        }
    audit["operation_golden_checks"] = operation_checks
    return audit


def run_prepare(args: argparse.Namespace) -> None:
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "run_manifest.json"
    if manifest_path.is_file():
        load_run_compatibility(args)
        required_prepared_files = (
            args.output_root / "PREPARED",
            args.output_root / "fold_indices.npz",
            args.output_root / "fold_plan.json",
            args.output_root / "augmentation_audit.json",
        )
        missing = [str(path) for path in required_prepared_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Existing compatible manifest has incomplete prepare outputs: {missing}"
            )
        LOGGER.info("Reusing compatible immutable prepare outputs under %s", args.output_root)
        return
    protected_hashes = verify_protected_inputs()
    sequences, labels = load_real_pool(args.data_path)
    test_sequences, test_labels = load_fixed_test(args.data_path)
    if set(sequences).intersection(test_sequences):
        raise ValueError("Real KFold pool overlaps the fixed independent test set")
    sequence_lengths = sorted(set(map(len, sequences)))
    test_sequence_lengths = sorted(set(map(len, test_sequences)))
    if sequence_lengths != [400] or test_sequence_lengths != [400]:
        raise ValueError(
            f"Unexpected enhancer lengths: train={sequence_lengths}, "
            f"test={test_sequence_lengths}"
        )
    splits = build_splits(len(sequences), args.seed)
    save_fold_plan(args.output_root, splits, labels, args.seed)
    audit = augmentation_audit(sequences, args.seed)
    write_json(args.output_root / "augmentation_audit.json", audit)
    conversion_summary = read_json(args.data_path / "conversion_summary.json")
    script_digest = sha256_file(SCRIPT_PATH)
    compatibility_payload = {
        "script_sha256": script_digest,
        "protected_input_sha256": protected_hashes,
        "seed": args.seed,
        "model_name_or_path": str(args.model_name_or_path),
        "data_path": str(args.data_path),
        "output_root": str(args.output_root),
        "folds": 4,
        "learning_rate": args.learning_rate,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "num_workers": args.num_workers,
        "max_augs_candidates": [1, 2, 3],
    }
    manifest = {
        "experiment": "DNABERT-2 + Real + online EvoAug on revised NT enhancers",
        "script": str(SCRIPT_PATH),
        "script_sha256": script_digest,
        "run_compatibility_sha256": compatibility_sha256(compatibility_payload),
        "run_compatibility_payload": compatibility_payload,
        "seed": args.seed,
        "model_name_or_path": str(args.model_name_or_path),
        "data_path": str(args.data_path),
        "output_root": str(args.output_root),
        "protected_input_sha256": protected_hashes,
        "conversion_summary": conversion_summary,
        "data": {
            "kfold_pool_rows": len(sequences),
            "kfold_pool_label_counts": label_counts(labels),
            "fixed_test_rows": len(test_sequences),
            "fixed_test_label_counts": label_counts(test_labels),
            "sequence_length_bp": 400,
            "kfold_pool_order": "train.csv followed by dev.csv",
            "test_used_for_hyperparameter_selection": False,
        },
        "cross_validation": {
            "folds": 4,
            "splitter": f"KFold(shuffle=True, random_state={args.seed})",
            "validation_only_selection": True,
            "max_augs_per_seq_candidates": [1, 2, 3],
            "selection_metric": "minimum validation loss",
        },
        "augmentation": {
            "online": True,
            "stage1_training_only": True,
            "before_tokenizer": True,
            "labels_unchanged": True,
            "hard_aug": False,
            "soft_sampling": (
                "Uniformly sample 1..max_augs_per_seq operations per sequence; "
                "choose the operation subset without replacement."
            ),
            "effective_order": list(EVOAUG_ORDER),
            "deletion_bp_inclusive": [0, 30],
            "deletion_semantics": (
                "Delete a contiguous segment; choose its start using delete_max "
                "as the boundary, then split random-DNA padding across both ends."
            ),
            "translocation_shift_bp_inclusive": [0, 20],
            "translocation_semantics": "Random-sign circular roll.",
            "insertion_bp_inclusive": [0, 20],
            "mutation_fraction": 0.05,
            "mutation_semantics": (
                "Draw round(0.05/0.75*L) unique positions and replace uniformly "
                "with A/C/G/T; silent replacements are allowed."
            ),
            "reverse_complement_probability": 0.0,
            "reverse_complement_in_candidate_list": False,
            "gaussian_noise_requested": {"mean": 0.0, "std": 0.3},
            "gaussian_noise_status": "skipped",
            "gaussian_noise_reason": (
                "Strict EvoAug noise is defined on one-hot channels. DNABERT-2 "
                "receives discrete strings/tokens, and noise on token IDs or "
                "embeddings is forbidden; no equivalent noise was applied."
            ),
            "insertion_padding": {
                "selected_insertion": (
                    "Output is always L+20: insert k random bp and distribute "
                    "the remaining 20-k random bp across 5-prime/3-prime ends."
                ),
                "unselected_insertion_stage1_train": (
                    "Append 20 random bp to the 3-prime end, matching EvoAug "
                    "RobustModel._pad_end."
                ),
                "validation_test_stage2": (
                    "No random padding or augmentation; original 400-bp Real "
                    "sequence is tokenized, as required by this experiment."
                ),
            },
        },
        "training": {
            "full_parameter_finetuning": True,
            "loss": "DNABERT-2 BertForSequenceClassification CrossEntropyLoss",
            "learning_rate": args.learning_rate,
            "train_batch_size": args.train_batch_size,
            "eval_batch_size": args.eval_batch_size,
            "dataloader_num_workers": args.num_workers,
            "gradient_accumulation_steps": 1,
            "optimizer": "adamw_torch",
            "adam_betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "scheduler": (
                "ReduceLROnPlateau(patience=1,factor=0.5,mode=max,metric=MCC); "
                "checkpoint/early stopping independently monitor validation loss"
            ),
            "precision": "BF16 (FP16=False, TF32=False)",
            "model_max_length": 512,
            "stage1": {
                "max_epochs": 100,
                "early_stopping_patience": 10,
                "best_checkpoint_metric": "validation loss",
            },
            "stage2": {
                "augmentation": False,
                "real_only": True,
                "epochs": 5,
                "learning_rate": args.learning_rate,
            },
        },
        "metrics": {
            "mcc": "Matthews correlation coefficient",
            "accuracy": "accuracy",
            "f1": "macro F1 (baseline-compatible)",
            "auroc": "binary AUROC from positive-class probability",
            "standard_deviation_ddof": 1,
            "final_test_ensemble": "mean probability soft voting over 4 folds",
        },
    }
    write_json(args.output_root / "run_manifest.json", manifest)
    (args.output_root / "PREPARED").touch()
    LOGGER.info("Prepared immutable 4-fold plan under %s", args.output_root)


def dataset_for_fold(
    args: argparse.Namespace,
    train_augmentation: Optional[EvoAugStringAdapter] = None,
) -> Tuple[RawSequenceDataset, Subset, Subset, np.ndarray, np.ndarray]:
    sequences, labels = load_real_pool(args.data_path)
    train_base = RawSequenceDataset(
        sequences,
        labels,
        augmentation=train_augmentation,
    )
    validation_base = RawSequenceDataset(sequences, labels, augmentation=None)
    train_indices, validation_indices = load_fold_indices(args.output_root, args.fold_id)
    if args.smoke_test:
        train_indices = train_indices[:128]
        validation_indices = validation_indices[:128]
    return (
        validation_base,
        Subset(train_base, train_indices.tolist()),
        Subset(validation_base, validation_indices.tolist()),
        train_indices,
        validation_indices,
    )


def stage1_directory(args: argparse.Namespace) -> Path:
    prefix = args.output_root / ("smoke" if args.smoke_test else "stage1")
    if args.smoke_test:
        prefix = prefix / "stage1"
    return prefix / f"fold_{args.fold_id + 1}" / f"max_augs_{args.max_augs_per_seq}"


def stage2_directory(args: argparse.Namespace) -> Path:
    prefix = args.output_root / ("smoke" if args.smoke_test else "stage2")
    if args.smoke_test:
        prefix = prefix / "stage2"
    return prefix / f"fold_{args.fold_id + 1}"


def assert_gpu_runtime() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Each fold worker must see exactly one CUDA-compatible PPU/GPU via "
            "CUDA_VISIBLE_DEVICES"
        )
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False


def run_stage1(args: argparse.Namespace) -> None:
    assert_gpu_runtime()
    set_global_seed(args.seed)
    run_fingerprint = load_run_compatibility(args)
    job_dir = stage1_directory(args)
    success_path = job_dir / "SUCCESS"
    if success_path.is_file():
        existing = read_json(job_dir / "stage1_result.json")
        if existing.get("run_compatibility_sha256") != run_fingerprint:
            raise ValueError(f"Incompatible completed Stage 1 job: {job_dir}")
        if existing.get("fold_id_zero_based") != args.fold_id:
            raise ValueError(f"Completed Stage 1 fold mismatch: {job_dir}")
        if existing.get("max_augs_per_seq") != args.max_augs_per_seq:
            raise ValueError(f"Completed Stage 1 augmentation mismatch: {job_dir}")
        if not (job_dir / "best_model/model.safetensors").is_file():
            raise FileNotFoundError(f"Completed Stage 1 model is missing: {job_dir}")
        LOGGER.info("Reusing completed Stage 1 job: %s", job_dir)
        return
    job_dir.mkdir(parents=True, exist_ok=True)
    augmentation = EvoAugStringAdapter(
        max_augs_per_seq=args.max_augs_per_seq,
        hard_aug=False,
    )
    _, train_dataset, validation_dataset, train_indices, validation_indices = (
        dataset_for_fold(args, train_augmentation=augmentation)
    )
    tokenizer = load_tokenizer(args.model_name_or_path)
    model = load_model(args.model_name_or_path)
    real_only_collator = TokenizeCollator(tokenizer=tokenizer)
    trainer_args = training_arguments(
        output_dir=job_dir / "trainer",
        run_name=(
            f"dnabert2_revised_nt_enhancers_evoaug_stage1_"
            f"fold{args.fold_id + 1}_max{args.max_augs_per_seq}"
        ),
        seed=args.seed,
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        stage=1,
        smoke_test=args.smoke_test,
    )
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        args=trainer_args,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        train_collator=real_only_collator,
    )
    train_output = trainer.train()
    validation_raw = trainer.evaluate(eval_dataset=validation_dataset)
    validation_metrics = normalized_metrics(validation_raw, "eval")
    best_loss = float(trainer.state.best_metric)
    if not math.isclose(
        best_loss,
        validation_metrics["loss"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    ):
        LOGGER.warning(
            "Re-evaluated loss %.8f differs from checkpoint loss %.8f",
            validation_metrics["loss"],
            best_loss,
        )
    best_model_dir = job_dir / "best_model"
    export_model(
        trainer.model,
        tokenizer,
        best_model_dir,
        remote_code_source=args.model_name_or_path,
    )
    trainer.save_state()
    result = {
        "stage": 1,
        "smoke_test": args.smoke_test,
        "fold_id_zero_based": args.fold_id,
        "fold_number_one_based": args.fold_id + 1,
        "max_augs_per_seq": args.max_augs_per_seq,
        "seed": args.seed,
        "dataloader_num_workers": args.num_workers,
        "run_compatibility_sha256": run_fingerprint,
        "hard_aug": False,
        "train_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "test_evaluated": False,
        "selection_metric": "validation_loss",
        "selection_value": best_loss,
        "validation_metrics": validation_metrics,
        "best_trainer_checkpoint": trainer.state.best_model_checkpoint,
        "best_model_export": str(best_model_dir),
        "epochs_completed": float(trainer.state.epoch or 0.0),
        "global_steps": int(trainer.state.global_step),
        "train_metrics": dict(train_output.metrics),
        "runtime": runtime_manifest(),
    }
    write_json(job_dir / "stage1_result.json", result)
    write_json(job_dir / "validation_metrics.json", validation_metrics)
    success_path.touch()
    LOGGER.info("Stage 1 complete: %s", job_dir)


def run_select(args: argparse.Namespace) -> None:
    run_fingerprint = load_run_compatibility(args)
    selections: Dict[str, Any] = {}
    for fold_id in range(4):
        candidates: List[Dict[str, Any]] = []
        for max_augs in (1, 2, 3):
            result_path = (
                args.output_root
                / "stage1"
                / f"fold_{fold_id + 1}"
                / f"max_augs_{max_augs}"
                / "stage1_result.json"
            )
            result = read_json(result_path)
            if not (result_path.parent / "SUCCESS").is_file():
                raise FileNotFoundError(f"Stage 1 SUCCESS marker missing: {result_path}")
            if result.get("run_compatibility_sha256") != run_fingerprint:
                raise ValueError(f"Incompatible Stage 1 candidate: {result_path}")
            if result.get("fold_id_zero_based") != fold_id:
                raise ValueError(f"Stage 1 candidate fold mismatch: {result_path}")
            if result.get("max_augs_per_seq") != max_augs:
                raise ValueError(f"Stage 1 candidate max_augs mismatch: {result_path}")
            if not Path(result["best_model_export"]).joinpath(
                "model.safetensors"
            ).is_file():
                raise FileNotFoundError(f"Stage 1 candidate model missing: {result_path}")
            if result.get("test_evaluated") is not False:
                raise ValueError(f"Stage 1 candidate accessed test: {result_path}")
            candidates.append(result)
        selected = min(
            candidates,
            key=lambda item: (float(item["selection_value"]), int(item["max_augs_per_seq"])),
        )
        selections[str(fold_id)] = {
            "fold_id_zero_based": fold_id,
            "fold_number_one_based": fold_id + 1,
            "selection_metric": "minimum validation loss",
            "selected_max_augs_per_seq": int(selected["max_augs_per_seq"]),
            "selected_validation_loss": float(selected["selection_value"]),
            "selected_stage1_model": selected["best_model_export"],
            "candidates": [
                {
                    "max_augs_per_seq": int(item["max_augs_per_seq"]),
                    "validation_loss": float(item["selection_value"]),
                    "validation_metrics": item["validation_metrics"],
                    "best_model_export": item["best_model_export"],
                }
                for item in candidates
            ],
        }
    write_json(
        args.output_root / "max_augs_selection.json",
        {
            "run_compatibility_sha256": run_fingerprint,
            "test_used": False,
            "selection_metric": "minimum validation loss",
            "folds": selections,
        },
    )
    LOGGER.info("Selected max_augs_per_seq for all folds using validation only")


def resolve_stage1_selection(
    args: argparse.Namespace,
    run_fingerprint: str,
) -> Tuple[int, Path]:
    if args.stage1_model is not None:
        selected_max_augs = int(args.max_augs_per_seq)
        selected_model = args.stage1_model
    else:
        selection = read_json(args.output_root / "max_augs_selection.json")
        if selection.get("run_compatibility_sha256") != run_fingerprint:
            raise ValueError("max_augs_selection.json has an incompatible fingerprint")
        if selection.get("test_used") is not False:
            raise ValueError("Stage 1 selection must be validation-only")
        fold_selection = selection["folds"][str(args.fold_id)]
        selected_max_augs = int(fold_selection["selected_max_augs_per_seq"])
        selected_model = Path(fold_selection["selected_stage1_model"]).resolve()

    result_path = selected_model.parent / "stage1_result.json"
    stage1_result = read_json(result_path)
    expected_values = {
        "stage": 1,
        "smoke_test": args.smoke_test,
        "fold_id_zero_based": args.fold_id,
        "max_augs_per_seq": selected_max_augs,
        "run_compatibility_sha256": run_fingerprint,
        "test_evaluated": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": stage1_result.get(key)}
        for key, expected in expected_values.items()
        if stage1_result.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Invalid selected Stage 1 result {result_path}: {mismatches}")
    exported_model = Path(stage1_result["best_model_export"]).resolve()
    if exported_model != selected_model:
        raise ValueError(
            f"Selected Stage 1 path mismatch: {selected_model} != {exported_model}"
        )
    if not (result_path.parent / "SUCCESS").is_file():
        raise FileNotFoundError(f"Stage 1 SUCCESS marker missing: {result_path.parent}")
    if not (selected_model / "model.safetensors").is_file():
        raise FileNotFoundError(f"Selected Stage 1 model missing: {selected_model}")
    return selected_max_augs, selected_model


def run_stage2(args: argparse.Namespace) -> None:
    assert_gpu_runtime()
    set_global_seed(args.seed)
    run_fingerprint = load_run_compatibility(args)
    selected_max_augs, stage1_model = resolve_stage1_selection(
        args,
        run_fingerprint,
    )
    job_dir = stage2_directory(args)
    success_path = job_dir / "SUCCESS"
    if success_path.is_file():
        existing = read_json(job_dir / "stage2_result.json")
        expected_values = {
            "stage": 2,
            "smoke_test": args.smoke_test,
            "fold_id_zero_based": args.fold_id,
            "selected_max_augs_per_seq": selected_max_augs,
            "run_compatibility_sha256": run_fingerprint,
            "selected_stage1_model": str(stage1_model),
            "test_evaluated": not args.smoke_test,
        }
        mismatches = {
            key: {"expected": expected, "actual": existing.get(key)}
            for key, expected in expected_values.items()
            if existing.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"Invalid completed Stage 2 job {job_dir}: {mismatches}")
        if not (job_dir / "final_model/model.safetensors").is_file():
            raise FileNotFoundError(f"Completed Stage 2 model is missing: {job_dir}")
        if not args.smoke_test and not (job_dir / "test_predictions.npz").is_file():
            raise FileNotFoundError(f"Completed Stage 2 predictions are missing: {job_dir}")
        LOGGER.info("Reusing completed Stage 2 job: %s", job_dir)
        return
    job_dir.mkdir(parents=True, exist_ok=True)
    _, train_dataset, validation_dataset, train_indices, validation_indices = (
        dataset_for_fold(args, train_augmentation=None)
    )
    tokenizer = load_tokenizer(args.model_name_or_path)
    model = load_model(stage1_model)
    real_only_collator = TokenizeCollator(tokenizer=tokenizer)
    trainer_args = training_arguments(
        output_dir=job_dir / "trainer",
        run_name=f"dnabert2_revised_nt_enhancers_evoaug_stage2_fold{args.fold_id + 1}",
        seed=args.seed,
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        stage=2,
        smoke_test=args.smoke_test,
    )
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        args=trainer_args,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        train_collator=real_only_collator,
    )
    train_output = trainer.train()
    validation_raw = trainer.evaluate(eval_dataset=validation_dataset)
    validation_metrics = normalized_metrics(validation_raw, "eval")
    if args.smoke_test:
        prediction_dataset = validation_dataset
        prediction_name = "smoke_validation_predictions.npz"
    else:
        test_sequences, test_labels = load_fixed_test(args.data_path)
        prediction_dataset = RawSequenceDataset(test_sequences, test_labels)
        prediction_name = "test_predictions.npz"
    prediction_output = trainer.predict(test_dataset=prediction_dataset)
    prediction_logits = unwrap_logits(prediction_output.predictions)
    prediction_probabilities = softmax(prediction_logits)
    prediction_metrics = metrics_from_probabilities(
        prediction_probabilities,
        prediction_output.label_ids,
    )
    if "test_loss" in prediction_output.metrics:
        prediction_metrics["loss"] = float(prediction_output.metrics["test_loss"])
    final_model_dir = job_dir / "final_model"
    export_model(
        trainer.model,
        tokenizer,
        final_model_dir,
        remote_code_source=stage1_model,
    )
    trainer.save_state()
    np.savez_compressed(
        job_dir / prediction_name,
        logits=np.asarray(prediction_logits, dtype=np.float32),
        probabilities=np.asarray(prediction_probabilities, dtype=np.float32),
        labels=np.asarray(prediction_output.label_ids, dtype=np.int64),
    )
    result = {
        "stage": 2,
        "smoke_test": args.smoke_test,
        "fold_id_zero_based": args.fold_id,
        "fold_number_one_based": args.fold_id + 1,
        "selected_max_augs_per_seq": selected_max_augs,
        "seed": args.seed,
        "dataloader_num_workers": args.num_workers,
        "run_compatibility_sha256": run_fingerprint,
        "selected_stage1_model": str(stage1_model),
        "augmentation_enabled": False,
        "real_only": True,
        "train_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "test_evaluated": not args.smoke_test,
        "test_rows": 0 if args.smoke_test else len(prediction_dataset),
        "epochs_requested": 1 if args.smoke_test else 5,
        "epochs_completed": float(trainer.state.epoch or 0.0),
        "global_steps": int(trainer.state.global_step),
        "learning_rate": args.learning_rate,
        "validation_metrics": validation_metrics,
        "test_metrics": None if args.smoke_test else prediction_metrics,
        "smoke_validation_prediction_metrics": (
            prediction_metrics if args.smoke_test else None
        ),
        "final_model": str(final_model_dir),
        "test_predictions": (
            None if args.smoke_test else str(job_dir / "test_predictions.npz")
        ),
        "smoke_validation_predictions": (
            str(job_dir / prediction_name) if args.smoke_test else None
        ),
        "train_metrics": dict(train_output.metrics),
        "runtime": runtime_manifest(),
    }
    write_json(job_dir / "stage2_result.json", result)
    write_json(job_dir / "validation_metrics.json", validation_metrics)
    if args.smoke_test:
        write_json(job_dir / "smoke_validation_metrics.json", prediction_metrics)
    else:
        write_json(job_dir / "test_metrics.json", prediction_metrics)
    success_path.touch()
    LOGGER.info("Stage 2 complete: %s", job_dir)


def aggregate_metric_records(
    records: Sequence[Mapping[str, Any]],
    metrics: Iterable[str],
) -> Dict[str, Any]:
    aggregate: Dict[str, Any] = {}
    for metric in metrics:
        values = np.asarray([float(record[metric]) for record in records], dtype=float)
        aggregate[metric] = {
            "values": values.tolist(),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
        }
    return aggregate


def run_aggregate(args: argparse.Namespace) -> None:
    run_fingerprint = load_run_compatibility(args)
    selection = read_json(args.output_root / "max_augs_selection.json")
    if selection.get("run_compatibility_sha256") != run_fingerprint:
        raise ValueError("Cannot aggregate an incompatible Stage 1 selection")
    _, fixed_test_labels = load_fixed_test(args.data_path)
    fold_results: List[Dict[str, Any]] = []
    probability_sets: List[np.ndarray] = []
    labels_reference: Optional[np.ndarray] = None
    for fold_id in tqdm(range(4), desc="Aggregating folds", unit="fold"):
        job_dir = args.output_root / "stage2" / f"fold_{fold_id + 1}"
        if not (job_dir / "SUCCESS").is_file():
            raise FileNotFoundError(f"Stage 2 SUCCESS marker missing: {job_dir}")
        result = read_json(job_dir / "stage2_result.json")
        fold_selection = selection["folds"][str(fold_id)]
        expected_values = {
            "stage": 2,
            "smoke_test": False,
            "fold_id_zero_based": fold_id,
            "selected_max_augs_per_seq": int(
                fold_selection["selected_max_augs_per_seq"]
            ),
            "selected_stage1_model": str(
                Path(fold_selection["selected_stage1_model"]).resolve()
            ),
            "run_compatibility_sha256": run_fingerprint,
            "test_evaluated": True,
            "test_rows": 3_000,
            "epochs_requested": 5,
        }
        mismatches = {
            key: {"expected": expected, "actual": result.get(key)}
            for key, expected in expected_values.items()
            if result.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"Invalid Stage 2 result {job_dir}: {mismatches}")
        if not Path(result["final_model"]).joinpath("model.safetensors").is_file():
            raise FileNotFoundError(f"Stage 2 final model missing: {job_dir}")
        with np.load(job_dir / "test_predictions.npz") as predictions:
            probabilities = predictions["probabilities"].astype(np.float64)
            labels = predictions["labels"].astype(np.int64)
        if probabilities.shape != (3_000, 2) or labels.shape != (3_000,):
            raise ValueError(
                f"Unexpected prediction shapes in {job_dir}: "
                f"probabilities={probabilities.shape}, labels={labels.shape}"
            )
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Non-finite test probability in {job_dir}")
        if (probabilities < 0.0).any() or (probabilities > 1.0).any():
            raise ValueError(f"Out-of-range test probability in {job_dir}")
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError(f"Test probabilities do not sum to one in {job_dir}")
        if not np.array_equal(labels, fixed_test_labels):
            raise ValueError(f"Predictions do not use the fixed test labels in {job_dir}")
        recomputed_metrics = metrics_from_probabilities(probabilities, labels)
        for metric in REPORT_METRICS:
            recorded = float(result["test_metrics"][metric])
            if not math.isclose(
                recorded,
                recomputed_metrics[metric],
                rel_tol=1e-8,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    f"Recorded {metric} differs from predictions in {job_dir}: "
                    f"{recorded} != {recomputed_metrics[metric]}"
                )
        if labels_reference is None:
            labels_reference = labels
        elif not np.array_equal(labels_reference, labels):
            raise ValueError("Fixed test label order differs across fold models")
        probability_sets.append(probabilities)
        fold_results.append(result)
    if labels_reference is None:
        raise RuntimeError("No Stage 2 fold results were found")
    ensemble_probabilities = np.mean(np.stack(probability_sets, axis=0), axis=0)
    ensemble_metrics = metrics_from_probabilities(
        ensemble_probabilities,
        labels_reference,
    )
    validation_records = [result["validation_metrics"] for result in fold_results]
    test_records = [result["test_metrics"] for result in fold_results]
    summary = {
        "experiment": "DNABERT-2 + Real + online EvoAug on revised NT enhancers",
        "fold_count": 4,
        "standard_deviation_ddof": 1,
        "run_compatibility_sha256": run_fingerprint,
        "selected_max_augs_per_seq": {
            str(result["fold_id_zero_based"]): result["selected_max_augs_per_seq"]
            for result in fold_results
        },
        "validation_four_fold": aggregate_metric_records(
            validation_records,
            REPORT_METRICS,
        ),
        "test_four_fold_models": aggregate_metric_records(test_records, REPORT_METRICS),
        "final_test_soft_voting": {
            metric: ensemble_metrics[metric] for metric in REPORT_METRICS
        },
        "folds": fold_results,
        "checkpoint_paths": {
            str(result["fold_id_zero_based"]): {
                "stage1_best": result["selected_stage1_model"],
                "stage2_final": result["final_model"],
            }
            for result in fold_results
        },
    }
    write_json(args.output_root / "cross_validation_summary.json", summary)
    np.savez_compressed(
        args.output_root / "final_test_soft_voting_predictions.npz",
        probabilities=ensemble_probabilities.astype(np.float32),
        labels=labels_reference,
    )
    (args.output_root / "SUCCESS").touch()
    LOGGER.info("Final aggregate written to %s", args.output_root)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    if args.mode == "prepare":
        run_prepare(args)
    elif args.mode == "stage1":
        run_stage1(args)
    elif args.mode == "select":
        run_select(args)
    elif args.mode == "stage2":
        run_stage2(args)
    elif args.mode == "aggregate":
        run_aggregate(args)
    else:  # pragma: no cover - argparse enforces choices
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
