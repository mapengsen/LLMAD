#!/usr/bin/env python3
"""Run the paper-aligned two-generator DDIM augmentation experiment for revised NT donors.

The script deliberately keeps generation and downstream evaluation separate:

* ``diffusion_train`` trains two independent bit-diffusion U-Nets, one for each
  label, using only the real training portion of Fold 1.
* ``sample`` uses deterministic DDIM (eta=0 by default) and the two checkpoints
  to generate exactly 30,000 labelled sequences at the requested label ratio.
* ``prepare_augmented`` writes an auditable real/synthetic dataset and a fixed
  four-fold plan.  Only the real pool is passed to KFold; synthetic rows are
  appended to each fold's training subset by ``train_fold``.
* ``train_fold`` fine-tunes DNABERT-2 on one fold and evaluates on real-only
  validation and the independent real-only test set.
* ``aggregate`` reports the mean test MCC and its standard error across folds.

All writes are confined to the requested output directories.  The raw NT
parquet files are read but never opened for writing.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn.metrics
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


LOGGER = logging.getLogger("ddim_splice_donor")
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = Path(
    os.environ.get("DDIM_REPO_ROOT", str(SCRIPT_PATH.parents[2]))
).resolve()
RAW_DATA_DIR = REPO_ROOT / "data/NT/splice_sites_donors"
DEFAULT_SYNTHETIC_DIR = REPO_ROOT / "data/DDIM_synthetic/splice_sites_donor"
DEFAULT_AUGMENTED_DIR = (
    REPO_ROOT / "data/DDIM_NT_splice_sites_donor_real_plus_synthetic_kfold_dnabert2"
)
DEFAULT_RUN_ROOT = (
    REPO_ROOT
    / "analysis_results/ddim_nt_splice_sites_donor_dnabert2_cv4_lr1e-4_bs64"
)
MODEL_DIR = REPO_ROOT / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M"
NUCLEOTIDES = "ACGT"
COMPLEMENT = str.maketrans("ACGT", "TGCA")
UNCONDITIONAL_CLASS = 2
EXPECTED_TRAIN_ROWS = 30_000
EXPECTED_TEST_ROWS = 3_000
EXPECTED_FOLD_COUNT = 4
GENERATOR_FOLD_NUMBER = 1
DEFAULT_SYNTHETIC_LABEL1_TO_LABEL0_RATIO = 1.01
SEED = 42


def configure_logging(output_root: Optional[Path] = None) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.FileHandler(output_root / "experiment.log", encoding="utf-8")
        )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signed_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a canonical SHA-256 signature together with its audit payload."""
    safe_payload = json_safe(payload)
    canonical = json.dumps(
        safe_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "payload": safe_payload,
    }


def model_artifact_sha256(model_path: Path) -> str:
    """Hash model/tokenizer artifacts while ignoring generated cache files."""
    included_suffixes = {".bin", ".json", ".model", ".py", ".safetensors", ".txt"}
    files = sorted(
        path
        for path in model_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in included_suffixes
        and "__pycache__" not in path.parts
    )
    if not files:
        raise FileNotFoundError(f"No model artifacts found in {model_path}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(model_path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, byteorder="big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def classifier_protocol_signature(
    args: argparse.Namespace,
    classifier_seed_base: int,
    include_test_csv: bool,
) -> Dict[str, Any]:
    """Sign code, model, data, and settings used by a classifier fold."""
    augmented_filenames = [
        "PREPARED",
        "conversion_summary.json",
        "fold_indices.npz",
        "real_kfold_pool.csv",
        "synthetic_train.csv",
    ]
    if include_test_csv:
        augmented_filenames.append("test.csv")
    augmented_hashes = {
        filename: sha256_file(args.augmented_dir / filename)
        for filename in augmented_filenames
    }
    payload = {
        "schema_version": 1,
        "script_sha256": sha256_file(SCRIPT_PATH),
        "dnabert2_support_sha256": sha256_file(
            REPO_ROOT / "compared_models/models/DNABERT_2/finetune/train.py"
        ),
        "augmented_dir": str(args.augmented_dir),
        "augmented_files_sha256": augmented_hashes,
        "model_path": str(args.model_path),
        "model_artifact_sha256": model_artifact_sha256(args.model_path),
        "kfold_seed": args.seed,
        "classifier_seed_base": classifier_seed_base,
        "classifier_precision": args.classifier_precision,
        "classifier_lr_scheduler": args.classifier_lr_scheduler,
        "classifier_warmup_ratio": args.classifier_warmup_ratio,
        "classifier_max_epochs": args.classifier_max_epochs,
        "learning_rate": 1e-4,
        "batch_size": 64,
        "smoke_test": bool(args.smoke_test),
        "smoke_real_rows": args.smoke_real_rows,
        "smoke_test_rows": args.smoke_test_rows,
        "skip_test": bool(args.skip_test),
        "validation_gated_test": True,
        "software_versions": {
            "python": ".".join(str(item) for item in sys.version_info[:3]),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
    }
    return signed_payload(payload)


def fold_run_signature(
    protocol_signature: Mapping[str, Any],
    fold_id: int,
    classifier_seed: int,
) -> Dict[str, Any]:
    return signed_payload(
        {
            "protocol_signature_sha256": protocol_signature["sha256"],
            "fold_id_zero_based": fold_id,
            "classifier_seed": classifier_seed,
        }
    )


def validate_classifier_input_profile(args: argparse.Namespace) -> None:
    """Reject reduced prepared data before it can produce a formal success marker."""
    summary_path = args.augmented_dir / "conversion_summary.json"
    summary = read_json(summary_path)
    if args.smoke_test:
        return
    expected_rows = {
        "combined_train": EXPECTED_TRAIN_ROWS * 2,
        "real_kfold_pool": EXPECTED_TRAIN_ROWS,
        "real_test": EXPECTED_TEST_ROWS,
        "synthetic_train": EXPECTED_TRAIN_ROWS,
    }
    if summary.get("smoke_test") is not False or summary.get("rows") != expected_rows:
        raise ValueError(
            f"Formal train_fold requires a non-smoke 30000/30000/3000 prepared dataset; "
            f"invalid profile in {summary_path}"
        )


def atomic_write_csv(path: Path, rows: Iterable[Tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "label"])
        writer.writerows(rows)
    temporary.replace(path)


def read_supervised_csv(path: Path) -> Tuple[List[str], np.ndarray]:
    sequences: List[str] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["sequence", "label"]:
            raise ValueError(f"Expected sequence,label header in {path}, got {header}")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Malformed row {row_number} in {path}")
            sequence = row[0].strip().upper()
            label = int(row[1])
            validate_sequence(sequence, path, row_number)
            if label not in (0, 1):
                raise ValueError(f"Expected binary label at {path}:{row_number}")
            sequences.append(sequence)
            labels.append(label)
    return sequences, np.asarray(labels, dtype=np.int64)


def validate_sequence(sequence: str, source: Path, row_number: Optional[int] = None) -> None:
    if not sequence or set(sequence) - set(NUCLEOTIDES):
        suffix = f":{row_number}" if row_number is not None else ""
        raise ValueError(f"Non-ACGT sequence at {source}{suffix}")


def read_raw_parquet(path: Path, expected_rows: int) -> Tuple[List[str], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    required = {"sequence", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must contain {sorted(required)}, got {list(frame.columns)}")
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} rows in {path}, got {len(frame):,}")
    sequences = [str(value).strip().upper() for value in frame["sequence"].tolist()]
    labels = frame["label"].astype(np.int64).to_numpy()
    for index, sequence in enumerate(sequences):
        validate_sequence(sequence, path, index + 2)
    if not set(labels.tolist()).issubset({0, 1}):
        raise ValueError(f"Non-binary labels in {path}")
    lengths = sorted(set(map(len, sequences)))
    if lengths != [600]:
        raise ValueError(f"Expected 600-bp sequences in {path}, got lengths {lengths}")
    return sequences, labels


def load_raw_data(raw_data_dir: Path) -> Tuple[List[str], np.ndarray, List[str], np.ndarray]:
    train_sequences, train_labels = read_raw_parquet(
        raw_data_dir / "train.parquet", EXPECTED_TRAIN_ROWS
    )
    test_sequences, test_labels = read_raw_parquet(
        raw_data_dir / "test.parquet", EXPECTED_TEST_ROWS
    )
    return train_sequences, train_labels, test_sequences, test_labels


def label_counts(labels: Sequence[int]) -> Dict[str, int]:
    values, counts = np.unique(np.asarray(labels, dtype=np.int64), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def build_kfold_splits(
    row_count: int,
    seed: int,
    n_splits: int = EXPECTED_FOLD_COUNT,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if row_count < n_splits:
        raise ValueError(f"Need at least {n_splits} rows for {n_splits}-fold CV")
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (train_index.astype(np.int64), validation_index.astype(np.int64))
        for train_index, validation_index in splitter.split(np.arange(row_count))
    ]


def build_generator_train_validation_split(
    labels: Sequence[int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a stratified 90/10 split inside Fold 1's real training rows."""
    labels_array = np.asarray(labels, dtype=np.int64)
    if len(labels_array) < 10:
        raise ValueError("Need at least 10 Fold 1 rows for generator validation")
    if not set(labels_array.tolist()).issubset({0, 1}):
        raise ValueError("Generator validation split expects binary labels")
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.1,
        random_state=seed,
    )
    train_index, validation_index = next(
        splitter.split(np.zeros(len(labels_array), dtype=np.int8), labels_array)
    )
    return train_index.astype(np.int64), validation_index.astype(np.int64)


def synthetic_label_counts(
    total_rows: int,
    label1_to_label0_ratio: float,
) -> Dict[int, int]:
    """Return integer counts closest to label0:label1 = 1:ratio."""
    if total_rows <= 0:
        raise ValueError("Synthetic row count must be positive")
    if not math.isfinite(label1_to_label0_ratio) or label1_to_label0_ratio <= 0:
        raise ValueError("The label1/label0 ratio must be a positive finite number")
    label0_rows = int(round(total_rows / (1.0 + label1_to_label0_ratio)))
    label0_rows = min(max(label0_rows, 1), total_rows - 1)
    return {0: label0_rows, 1: total_rows - label0_rows}


def canonical_sequence(sequence: str) -> str:
    reverse_complement = sequence.translate(COMPLEMENT)[::-1]
    return min(sequence, reverse_complement)


def one_hot_minus_one_plus_one(sequences: Sequence[str]) -> np.ndarray:
    """Return [N,1,4,L] bit-diffusion input in {-1,+1}."""
    if not sequences:
        raise ValueError("Cannot encode an empty sequence collection")
    length = len(sequences[0])
    if any(len(sequence) != length for sequence in sequences):
        raise ValueError("All sequences must have the same length")
    encoded_bytes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    encoded_bytes = encoded_bytes.reshape(len(sequences), length)
    encoded = np.full((len(sequences), 4, length), -1.0, dtype=np.float32)
    for channel, nucleotide in enumerate(NUCLEOTIDES):
        encoded[:, channel, :] = np.where(
            encoded_bytes == ord(nucleotide), 1.0, -1.0
        )
    return encoded[:, None, :, :]


class SequenceTensorDataset(Dataset):
    def __init__(self, encoded: np.ndarray, labels: np.ndarray):
        if encoded.shape[0] != len(labels):
            raise ValueError("Encoded sequence and label counts differ")
        self.encoded = encoded
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.encoded[index]),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


class Residual(nn.Module):
    def __init__(self, function: nn.Module):
        super().__init__()
        self.function = function

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.function(x, *args, **kwargs) + x


class DiffusionLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        variance = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (variance + eps).rsqrt() * self.gain


class PreNorm(nn.Module):
    def __init__(self, channels: int, function: nn.Module):
        super().__init__()
        self.norm = DiffusionLayerNorm(channels)
        self.function = function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.function(self.norm(x))


class LearnedSinusoidalPosEmb(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        if dimension % 2:
            raise ValueError("learned_sinusoidal_dim must be even")
        self.weights = nn.Parameter(torch.randn(dimension // 2))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        time = time.float().reshape(-1, 1)
        frequencies = time * self.weights.reshape(1, -1) * (2.0 * math.pi)
        fourier = torch.cat([frequencies.sin(), frequencies.cos()], dim=-1)
        return torch.cat([time, fourier], dim=-1)


class DiffusionBlock(nn.Module):
    def __init__(self, channels: int, output_channels: int, groups: int = 4):
        super().__init__()
        group_count = min(groups, output_channels)
        while output_channels % group_count != 0 and group_count > 1:
            group_count -= 1
        self.projection = nn.Conv2d(channels, output_channels, 3, padding=1)
        self.norm = nn.GroupNorm(group_count, output_channels)
        self.activation = nn.SiLU()

    def forward(
        self,
        x: torch.Tensor,
        scale_shift: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x = self.projection(x)
        x = self.norm(x)
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1.0) + shift
        return self.activation(x)


class ResnetBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        output_channels: int,
        time_embedding_dim: int,
        groups: int = 4,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(), nn.Linear(time_embedding_dim, output_channels * 2)
        )
        self.block1 = DiffusionBlock(channels, output_channels, groups=groups)
        self.block2 = DiffusionBlock(output_channels, output_channels, groups=groups)
        self.residual = (
            nn.Conv2d(channels, output_channels, 1)
            if channels != output_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        time_embedding = self.time_mlp(time_embedding).reshape(
            time_embedding.shape[0], -1, 1, 1
        )
        scale_shift = time_embedding.chunk(2, dim=1)
        hidden = self.block1(x, scale_shift=scale_shift)
        hidden = self.block2(hidden)
        return hidden + self.residual(x)


class LinearAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dimension_per_head: int = 32):
        super().__init__()
        self.scale = dimension_per_head**-0.5
        self.heads = heads
        hidden = heads * dimension_per_head
        self.to_qkv = nn.Conv2d(channels, hidden * 3, 1, bias=False)
        self.to_output = nn.Sequential(
            nn.Conv2d(hidden, channels, 1), DiffusionLayerNorm(channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        query, key, value = self.to_qkv(x).chunk(3, dim=1)
        query, key, value = [
            tensor.reshape(batch, self.heads, -1, height * width)
            for tensor in (query, key, value)
        ]
        query = query.softmax(dim=-2) * self.scale
        key = key.softmax(dim=-1)
        value = value / (height * width)
        context = torch.einsum("bhdn,bhen->bhde", key, value)
        output = torch.einsum("bhde,bhdn->bhen", context, query)
        output = output.reshape(batch, -1, height, width)
        return self.to_output(output)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dimension_per_head: int = 32):
        super().__init__()
        self.scale = 10.0
        self.heads = heads
        hidden = heads * dimension_per_head
        self.to_qkv = nn.Conv2d(channels, hidden * 3, 1, bias=False)
        self.to_output = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        query, key, value = self.to_qkv(x).chunk(3, dim=1)
        query, key, value = [
            tensor.reshape(batch, self.heads, -1, height * width)
            for tensor in (query, key, value)
        ]
        query = F.normalize(query, dim=-2)
        key = F.normalize(key, dim=-2)
        similarity = torch.einsum("bhdi,bhdj->bhij", query, key) * self.scale
        attention = similarity.softmax(dim=-1)
        output = torch.einsum("bhij,bhdj->bhid", attention, value)
        output = output.reshape(batch, -1, height, width)
        return self.to_output(output)


def upsample(channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(channels, output_channels, 3, padding=1),
    )


def downsample(channels: int, output_channels: int) -> nn.Conv2d:
    return nn.Conv2d(channels, output_channels, 4, stride=2, padding=1)


class ConditionalUnet(nn.Module):
    """2-D U-Net over a [1, 4, sequence_length] DNA bit-diffusion image."""

    def __init__(
        self,
        dimension: int = 100,
        dimension_multipliers: Tuple[int, ...] = (1, 2, 4),
        input_channels: int = 1,
        output_channels: int = 1,
        groups: int = 4,
        class_count: int = 3,
        learned_sinusoidal_dim: int = 18,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.init_dimension = dimension
        self.class_count = class_count
        self.init_conv = nn.Conv2d(input_channels, dimension, 7, padding=3)
        dimensions = [dimension, *[dimension * m for m in dimension_multipliers]]
        in_out = list(zip(dimensions[:-1], dimensions[1:]))
        time_dimension = dimension * 4
        self.time_mlp = nn.Sequential(
            LearnedSinusoidalPosEmb(learned_sinusoidal_dim),
            nn.Linear(learned_sinusoidal_dim + 1, time_dimension),
            nn.GELU(),
            nn.Linear(time_dimension, time_dimension),
        )
        self.class_embedding = nn.Embedding(class_count, time_dimension)
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        for index, (channels, output) in enumerate(in_out):
            last = index == len(in_out) - 1
            self.downs.append(
                nn.ModuleList(
                    [
                        ResnetBlock(channels, channels, time_dimension, groups),
                        ResnetBlock(channels, channels, time_dimension, groups),
                        Residual(PreNorm(channels, LinearAttention(channels))),
                        downsample(channels, output)
                        if not last
                        else nn.Conv2d(channels, output, 3, padding=1),
                    ]
                )
            )
        middle = dimensions[-1]
        self.mid_block1 = ResnetBlock(middle, middle, time_dimension, groups)
        self.mid_attention = Residual(PreNorm(middle, Attention(middle)))
        self.mid_block2 = ResnetBlock(middle, middle, time_dimension, groups)
        for index, (channels, output) in enumerate(reversed(in_out)):
            last = index == len(in_out) - 1
            self.ups.append(
                nn.ModuleList(
                    [
                        ResnetBlock(output + channels, output, time_dimension, groups),
                        ResnetBlock(output + channels, output, time_dimension, groups),
                        Residual(PreNorm(output, LinearAttention(output))),
                        upsample(output, channels)
                        if not last
                        else nn.Conv2d(output, channels, 3, padding=1),
                    ]
                )
            )
        self.final_res_block = ResnetBlock(dimension * 2, dimension, time_dimension, groups)
        self.final_conv = nn.Conv2d(dimension, output_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        classes: torch.Tensor,
    ) -> torch.Tensor:
        x = self.init_conv(x)
        residual = x.clone()
        time_embedding = self.time_mlp(time)
        time_embedding = time_embedding + self.class_embedding(classes)
        hidden_states: List[torch.Tensor] = []
        for block1, block2, attention, down in self.downs:
            x = block1(x, time_embedding)
            hidden_states.append(x)
            x = block2(x, time_embedding)
            x = attention(x)
            hidden_states.append(x)
            x = down(x)
        x = self.mid_block1(x, time_embedding)
        x = self.mid_attention(x)
        x = self.mid_block2(x, time_embedding)
        for block1, block2, attention, up in self.ups:
            x = torch.cat((x, hidden_states.pop()), dim=1)
            x = block1(x, time_embedding)
            x = torch.cat((x, hidden_states.pop()), dim=1)
            x = block2(x, time_embedding)
            x = attention(x)
            x = up(x)
        x = torch.cat((x, residual), dim=1)
        x = self.final_res_block(x, time_embedding)
        return self.final_conv(x)


class DiffusionSchedule:
    def __init__(self, timesteps: int, device: torch.device):
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2")
        beta_start = 0.0001
        beta_end = 0.2
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = self.alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1.0 - self.alphas_cumprod).sqrt()

    def extract(self, values: torch.Tensor, time: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        selected = values.gather(0, time)
        return selected.reshape(time.shape[0], *((1,) * (len(shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        time: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        return self.extract(self.sqrt_alphas_cumprod, time, x_start.shape) * x_start + self.extract(
            self.sqrt_one_minus_alphas_cumprod, time, x_start.shape
        ) * noise


def diffusion_loss(
    model: nn.Module,
    schedule: DiffusionSchedule,
    x_start: torch.Tensor,
    time: torch.Tensor,
    labels: torch.Tensor,
    unconditional_probability: float = 0.1,
) -> torch.Tensor:
    noise = torch.randn_like(x_start)
    noisy = schedule.q_sample(x_start, time, noise)
    masked_labels = labels.clone()
    mask = torch.rand(labels.shape[0], device=labels.device) < unconditional_probability
    masked_labels[mask] = UNCONDITIONAL_CLASS
    predicted_noise = model(noisy, time, masked_labels)
    return F.smooth_l1_loss(predicted_noise, noise)


@torch.no_grad()
def ddim_sample_batch(
    model: nn.Module,
    schedule: DiffusionSchedule,
    labels: torch.Tensor,
    guidance_scale: float,
    eta: float,
) -> torch.Tensor:
    batch = labels.shape[0]
    device = labels.device
    sequence_length = 600
    sample = torch.randn((batch, 1, 4, sequence_length), device=device)
    model.eval()
    for timestep in tqdm(
        range(len(schedule.betas) - 1, -1, -1),
        desc="DDIM steps",
        total=len(schedule.betas),
        leave=False,
    ):
        time = torch.full((batch,), timestep, device=device, dtype=torch.long)
        doubled_sample = torch.cat((sample, sample), dim=0)
        doubled_time = torch.cat((time, time), dim=0)
        doubled_labels = torch.cat(
            (labels, torch.full_like(labels, UNCONDITIONAL_CLASS)), dim=0
        )
        predicted = model(doubled_sample, doubled_time, doubled_labels)
        conditional_noise, unconditional_noise = predicted.chunk(2, dim=0)
        predicted_noise = (1.0 + guidance_scale) * conditional_noise - guidance_scale * unconditional_noise
        alpha_t = schedule.alphas_cumprod[timestep]
        alpha_previous = (
            schedule.alphas_cumprod[timestep - 1]
            if timestep > 0
            else torch.ones((), device=device)
        )
        sqrt_one_minus_alpha = (1.0 - alpha_t).sqrt()
        predicted_x0 = (sample - sqrt_one_minus_alpha * predicted_noise) / alpha_t.sqrt()
        sigma = eta * (
            ((1.0 - alpha_previous) / (1.0 - alpha_t))
            * (1.0 - alpha_t / alpha_previous)
        ).clamp_min(0.0).sqrt()
        direction = (1.0 - alpha_previous - sigma.square()).clamp_min(0.0).sqrt()
        sample = alpha_previous.sqrt() * predicted_x0 + direction * predicted_noise
        if eta:
            sample = sample + sigma * torch.randn_like(sample)
    return sample


def build_diffusion_model(config: Mapping[str, Any]) -> ConditionalUnet:
    return ConditionalUnet(
        dimension=int(config["dimension"]),
        dimension_multipliers=tuple(config["dimension_multipliers"]),
        input_channels=int(config["input_channels"]),
        output_channels=int(config["output_channels"]),
        groups=int(config["resnet_block_groups"]),
        class_count=int(config["class_count"]),
        learned_sinusoidal_dim=int(config["learned_sinusoidal_dim"]),
    )


def model_state_on_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    return {key: value.detach().cpu() for key, value in base_model.state_dict().items()}


def write_diffusion_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    ema_model: nn.Module,
    config: Mapping[str, Any],
    epoch: int,
    update_count: int,
) -> None:
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(
        {
            "config": json_safe(config),
            "epoch": epoch,
            "update_count": update_count,
            "model_state_dict": model_state_on_cpu(model),
            "ema_state_dict": model_state_on_cpu(ema_model),
        },
        temporary,
    )
    temporary.replace(checkpoint_path)


def diffusion_config(
    args: argparse.Namespace,
    timesteps: int,
    generator_label: int,
    generator_rows: int,
    generator_validation_rows: int,
) -> Dict[str, Any]:
    return {
        "dimension": 100,
        "dimension_multipliers": [1, 2, 4],
        "input_channels": 1,
        "output_channels": 1,
        "resnet_block_groups": 4,
        "learned_sinusoidal_dim": 18,
        "class_count": 3,
        "unconditional_class": UNCONDITIONAL_CLASS,
        "timesteps": timesteps,
        "beta_schedule": {"type": "linear", "start": 0.0001, "end": 0.2},
        "loss": "Huber / smooth_l1_loss",
        "ema_beta": 0.999,
        "ema_start_step": 2000,
        "one_hot_channels": NUCLEOTIDES,
        "input_mapping": "0 -> -1, 1 -> +1",
        "sequence_length_bp": 600,
        "generator_type": "independent_per_label",
        "generator_label": generator_label,
        "generator_fold_number": GENERATOR_FOLD_NUMBER,
        "generator_source": "real_fold_1_training_rows_only",
        "generator_training_rows": generator_rows,
        "generator_validation_rows": generator_validation_rows,
        "generator_validation_split": "stratified 90/10 inside Fold 1 real training subset",
        "learning_rate": args.diffusion_learning_rate,
        "batch_size": args.diffusion_batch_size,
        "gradient_accumulation_steps": args.diffusion_gradient_accumulation,
        "gradient_clip_norm": 0.2,
        "epochs": args.diffusion_epochs,
        "guidance_scale": args.guidance_scale,
        "ddim_eta": args.ddim_eta,
        "seed": args.seed,
        "smoke_test": bool(args.smoke_test),
    }


def train_single_diffusion_generator(
    args: argparse.Namespace,
    generator_label: int,
    train_sequences: Sequence[str],
    train_labels: np.ndarray,
    validation_sequences: Sequence[str],
    validation_labels: np.ndarray,
    output_dir: Path,
    device: torch.device,
    device_count: int,
    timesteps: int,
) -> Dict[str, Any]:
    """Train and checkpoint one independent generator for one binary label."""
    if len(train_sequences) != len(train_labels):
        raise ValueError("Generator sequences and labels have different lengths")
    if len(train_sequences) == 0 or not np.all(train_labels == generator_label):
        raise ValueError(f"Generator label {generator_label} received invalid training rows")
    if len(validation_sequences) != len(validation_labels):
        raise ValueError("Generator validation sequences and labels have different lengths")
    if len(validation_sequences) == 0 or not np.all(validation_labels == generator_label):
        raise ValueError(f"Generator label {generator_label} received invalid validation rows")

    set_global_seed(args.seed + 10_000 + generator_label)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = diffusion_config(
        args,
        timesteps,
        generator_label,
        len(train_sequences),
        len(validation_sequences),
    )
    write_json(output_dir / "diffusion_config.json", config)
    encoded = one_hot_minus_one_plus_one(train_sequences)
    dataset = SequenceTensorDataset(encoded, train_labels)
    loader = DataLoader(
        dataset,
        batch_size=args.diffusion_batch_size,
        shuffle=True,
        num_workers=0 if args.smoke_test else args.diffusion_num_workers,
        pin_memory=False,
        drop_last=False,
    )
    validation_encoded = one_hot_minus_one_plus_one(validation_sequences)
    validation_dataset = SequenceTensorDataset(validation_encoded, validation_labels)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.diffusion_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    base_model = build_diffusion_model(config).to(device)
    model: nn.Module = base_model
    if device_count > 1 and not args.smoke_test:
        model = nn.DataParallel(base_model, device_ids=list(range(device_count)))
    ema_model = copy.deepcopy(base_model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.diffusion_learning_rate)
    schedule = DiffusionSchedule(timesteps, device)
    checkpoint_path = output_dir / "diffusion_checkpoint.pt"
    last_checkpoint_path = output_dir / "last_diffusion_checkpoint.pt"
    log_path = output_dir / "diffusion_train_log.jsonl"
    if log_path.exists():
        log_path.unlink()
    epochs = 1 if args.smoke_test else args.diffusion_epochs
    max_batches = 2 if args.smoke_test else args.diffusion_max_batches
    accumulation = args.diffusion_gradient_accumulation
    ema_step = 0
    update_count = 0
    best_validation_loss = math.inf
    best_epoch = 0
    LOGGER.info(
        "DDIM generator label=%d: rows=%d, devices=%d, epochs=%d, timesteps=%d, batch=%d",
        generator_label,
        len(dataset),
        device_count,
        epochs,
        timesteps,
        args.diffusion_batch_size,
    )
    for epoch in tqdm(
        range(1, epochs + 1),
        desc=f"DDIM label-{generator_label} epochs",
        unit="epoch",
    ):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        batch_count = 0
        epoch_loader = tqdm(
            loader,
            desc=f"label-{generator_label} epoch {epoch}",
            unit="batch",
            leave=False,
        )
        for batch_index, (x_start, labels) in enumerate(epoch_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            x_start = x_start.to(device)
            labels = labels.to(device)
            time = torch.randint(0, timesteps, (labels.shape[0],), device=device)
            loss = diffusion_loss(model, schedule, x_start, time, labels)
            (loss / accumulation).backward()
            loss_total += float(loss.detach().cpu())
            batch_count += 1
            should_step = (batch_index + 1) % accumulation == 0
            if max_batches is not None and batch_count == max_batches:
                should_step = True
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.2)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_count += 1
                ema_step += 1
                current_model = model.module if isinstance(model, nn.DataParallel) else model
                with torch.no_grad():
                    if ema_step < 2000:
                        ema_model.load_state_dict(current_model.state_dict())
                    else:
                        for ema_parameter, current_parameter in zip(
                            ema_model.parameters(), current_model.parameters()
                        ):
                            ema_parameter.mul_(0.999).add_(current_parameter, alpha=0.001)
            epoch_loader.set_postfix(loss=f"{float(loss):.5f}")
        if batch_count == 0:
            raise RuntimeError(f"Diffusion label-{generator_label} loader produced no batches")
        mean_loss = loss_total / batch_count
        validation_loss_total = 0.0
        validation_batch_count = 0
        ema_model.eval()
        validation_iterator = tqdm(
            validation_loader,
            desc=f"label-{generator_label} validation {epoch}",
            unit="batch",
            leave=False,
        )
        with torch.no_grad():
            for validation_x, validation_y in validation_iterator:
                validation_x = validation_x.to(device)
                validation_y = validation_y.to(device)
                validation_time = torch.randint(
                    0, timesteps, (validation_y.shape[0],), device=device
                )
                validation_loss = diffusion_loss(
                    ema_model,
                    schedule,
                    validation_x,
                    validation_time,
                    validation_y,
                )
                validation_loss_total += float(validation_loss.detach().cpu())
                validation_batch_count += 1
                validation_iterator.set_postfix(
                    loss=f"{float(validation_loss):.5f}"
                )
        if validation_batch_count == 0:
            raise RuntimeError(
                f"Diffusion label-{generator_label} validation loader produced no batches"
            )
        validation_mean_loss = validation_loss_total / validation_batch_count
        write_diffusion_checkpoint(
            last_checkpoint_path, model, ema_model, config, epoch, update_count
        )
        if validation_mean_loss < best_validation_loss:
            best_validation_loss = validation_mean_loss
            best_epoch = epoch
            shutil.copy2(last_checkpoint_path, checkpoint_path)
        record = {
            "epoch": epoch,
            "generator_label": generator_label,
            "mean_huber_loss": mean_loss,
            "validation_huber_loss": validation_mean_loss,
            "best_validation_huber_loss": best_validation_loss,
            "best_epoch": best_epoch,
            "batches": batch_count,
            "optimizer_updates": update_count,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        LOGGER.info(
            "DDIM label-%d epoch %d: train_huber=%.6f val_huber=%.6f best_epoch=%d",
            generator_label,
            epoch,
            mean_loss,
            validation_mean_loss,
            best_epoch,
        )
    summary = {
        "status": "completed",
        "generator_label": generator_label,
        "generator_training_rows": len(train_sequences),
        "generator_validation_rows": len(validation_sequences),
        "generator_label_counts": label_counts(train_labels),
        "generator_validation_label_counts": label_counts(validation_labels),
        "checkpoint": str(checkpoint_path),
        "last_checkpoint": str(last_checkpoint_path),
        "best_epoch": best_epoch,
        "best_validation_huber_loss": best_validation_loss,
        "config": config,
    }
    write_json(output_dir / "diffusion_training_summary.json", summary)
    return summary


def run_diffusion_train(args: argparse.Namespace) -> None:
    train_sequences, train_labels, _, _ = load_raw_data(args.raw_data_dir)
    if args.smoke_test:
        train_sequences = train_sequences[: args.smoke_real_rows]
        train_labels = train_labels[: args.smoke_real_rows]
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-compatible PPU/GPU is required for diffusion training")
    device_count = torch.cuda.device_count()
    if device_count < 1:
        raise RuntimeError("No visible PPU/GPU devices")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    timesteps = 10 if args.smoke_test else args.diffusion_timesteps

    # Generate once from Fold 1's real training subset.  The same generated
    # files are later appended to the training portion of every classifier fold.
    splits = build_kfold_splits(len(train_sequences), args.seed)
    fold1_train_indices = splits[GENERATOR_FOLD_NUMBER - 1][0]
    fold1_sequences = [train_sequences[index] for index in fold1_train_indices.tolist()]
    fold1_labels = train_labels[fold1_train_indices]
    generator_train_indices, generator_validation_indices = (
        build_generator_train_validation_split(fold1_labels, args.seed)
    )
    generator_train_sequences = [
        fold1_sequences[index] for index in generator_train_indices.tolist()
    ]
    generator_train_labels = fold1_labels[generator_train_indices]
    generator_validation_sequences = [
        fold1_sequences[index] for index in generator_validation_indices.tolist()
    ]
    generator_validation_labels = fold1_labels[generator_validation_indices]
    args.output_root.mkdir(parents=True, exist_ok=True)
    generator_labels = (
        (args.generator_label,)
        if args.generator_label is not None
        else (0, 1)
    )
    write_json(
        args.output_root / "diffusion_experiment_config.json",
        {
            "status": "running",
            "generator_type": "two_independent_generators",
            "generator_labels": list(generator_labels),
            "generator_fold_number": GENERATOR_FOLD_NUMBER,
            "generator_source_rows": len(fold1_sequences),
            "generator_source_label_counts": label_counts(fold1_labels),
            "generator_train_rows": len(generator_train_sequences),
            "generator_validation_rows": len(generator_validation_sequences),
            "generator_train_label_counts": label_counts(generator_train_labels),
            "generator_validation_label_counts": label_counts(generator_validation_labels),
            "raw_train_rows": len(train_sequences),
            "raw_test_rows": EXPECTED_TEST_ROWS,
            "device_count": device_count,
            "timesteps": timesteps,
            "seed": args.seed,
        },
    )
    summaries: Dict[str, Any] = {}
    for generator_label in generator_labels:
        label_mask = generator_train_labels == generator_label
        label_sequences = [
            sequence
            for sequence, keep in zip(generator_train_sequences, label_mask.tolist())
            if keep
        ]
        label_targets = np.full(len(label_sequences), generator_label, dtype=np.int64)
        validation_mask = generator_validation_labels == generator_label
        validation_label_sequences = [
            sequence
            for sequence, keep in zip(
                generator_validation_sequences, validation_mask.tolist()
            )
            if keep
        ]
        validation_label_targets = np.full(
            len(validation_label_sequences), generator_label, dtype=np.int64
        )
        if not label_sequences or not validation_label_sequences:
            raise ValueError(
                f"Fold 1 generator split lacks train/validation rows for label {generator_label}"
            )
        summaries[str(generator_label)] = train_single_diffusion_generator(
            args,
            generator_label,
            label_sequences,
            label_targets,
            validation_label_sequences,
            validation_label_targets,
            args.output_root / f"label_{generator_label}",
            device,
            device_count,
            timesteps,
        )
    write_json(
        args.output_root / "diffusion_training_summary.json",
        {
            "status": "completed",
            "raw_train_rows": len(train_sequences),
            "generator_fold_number": GENERATOR_FOLD_NUMBER,
            "generator_source_rows": len(fold1_sequences),
            "generator_source_label_counts": label_counts(fold1_labels),
            "generator_train_rows": len(generator_train_sequences),
            "generator_validation_rows": len(generator_validation_sequences),
            "generator_train_label_counts": label_counts(generator_train_labels),
            "generator_validation_label_counts": label_counts(generator_validation_labels),
            "generators": summaries,
        },
    )


def load_ema_diffusion_model(
    checkpoint_path: Path, device: torch.device
) -> Tuple[nn.Module, DiffusionSchedule, Dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    model = build_diffusion_model(config).to(device)
    model.load_state_dict(checkpoint["ema_state_dict"])
    schedule = DiffusionSchedule(int(config["timesteps"]), device)
    model.eval()
    return model, schedule, config


def sequences_from_bit_samples(samples: torch.Tensor) -> List[str]:
    channels = samples[:, 0].argmax(dim=1).detach().cpu().numpy()
    return ["".join(NUCLEOTIDES[index] for index in row.tolist()) for row in channels]


def generate_unique_class_sequences(
    model: nn.Module,
    schedule: DiffusionSchedule,
    label: int,
    count: int,
    batch_size: int,
    guidance_scale: float,
    eta: float,
    protected: set[str],
    seed: int,
) -> List[str]:
    generated: List[str] = []
    attempts = 0
    max_attempts = max(20, math.ceil(count / max(batch_size, 1)) * 20)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    while len(generated) < count and attempts < max_attempts:
        current = min(batch_size, count - len(generated))
        # Use a fresh global seed per batch so the PPU RNG is deterministic while
        # still producing different DDIM initial noise across batches.
        batch_seed = torch.randint(
            0, 2**31 - 1, (), generator=generator, device="cpu"
        )
        torch.manual_seed(int(batch_seed.item()))
        labels = torch.full((current,), label, dtype=torch.long, device=next(model.parameters()).device)
        samples = ddim_sample_batch(model, schedule, labels, guidance_scale, eta)
        for sequence in sequences_from_bit_samples(samples):
            key = canonical_sequence(sequence)
            if key in protected:
                continue
            protected.add(key)
            generated.append(sequence)
            if len(generated) == count:
                break
        attempts += 1
        if attempts % 5 == 0:
            LOGGER.info(
                "DDIM label=%d: accepted=%d/%d after %d batches",
                label, len(generated), count, attempts,
            )
    if len(generated) != count:
        raise RuntimeError(
            f"Could not generate {count} unique non-overlapping label-{label} sequences; "
            f"accepted {len(generated)} after {attempts} batches"
        )
    return generated


def run_sample(args: argparse.Namespace) -> None:
    set_global_seed(args.seed)
    train_sequences, train_labels, test_sequences, _ = load_raw_data(args.raw_data_dir)
    if args.smoke_test:
        train_sequences = train_sequences[: args.smoke_real_rows]
        train_labels = train_labels[: args.smoke_real_rows]
        test_sequences = test_sequences[: args.smoke_test_rows]
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-compatible PPU/GPU is required for DDIM sampling")
    device_count = torch.cuda.device_count()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    requested = args.num_samples or len(train_sequences)
    if requested != len(train_sequences):
        raise ValueError("Sampling must request exactly the real train count")
    counts = synthetic_label_counts(
        requested, args.synthetic_label1_to_label0_ratio
    )
    diffusion_root = args.diffusion_root or (args.output_root.parent / "diffusion")
    checkpoints = {
        0: args.label0_checkpoint or (diffusion_root / "label_0" / "diffusion_checkpoint.pt"),
        1: args.label1_checkpoint or (diffusion_root / "label_1" / "diffusion_checkpoint.pt"),
    }
    protected = {canonical_sequence(sequence) for sequence in train_sequences + test_sequences}
    all_rows: List[Tuple[str, int]] = []
    sampling_configs: Dict[int, Dict[str, Any]] = {}
    args.synthetic_dir.mkdir(parents=True, exist_ok=True)
    for label in (0, 1):
        LOGGER.info("Sampling %d DDIM sequences for label %d", counts[label], label)
        model, schedule, config = load_ema_diffusion_model(checkpoints[label], device)
        sampling_configs[label] = config
        if int(config.get("generator_label", label)) != label:
            raise ValueError(
                f"Checkpoint {checkpoints[label]} is not the label-{label} generator"
            )
        if device_count > 1 and not args.smoke_test:
            model = nn.DataParallel(model, device_ids=list(range(device_count)))
        sequences = generate_unique_class_sequences(
            model,
            schedule,
            label,
            counts[label],
            args.sampling_batch_size,
            float(config["guidance_scale"]),
            float(config["ddim_eta"]),
            protected,
            args.seed + label + 1000,
        )
        atomic_write_csv(
            args.synthetic_dir / f"synthetic_label{label}.csv",
            ((sequence, label) for sequence in sequences),
        )
        all_rows.extend((sequence, label) for sequence in sequences)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    random.Random(args.seed).shuffle(all_rows)
    synthetic_csv = args.synthetic_dir / "synthetic_train.csv"
    atomic_write_csv(synthetic_csv, all_rows)
    with (args.synthetic_dir / "synthetic_train.fna").open(
        "w", encoding="utf-8"
    ) as handle:
        for index, (sequence, label) in enumerate(all_rows):
            handle.write(f">ddim_splice_sites_donor_{index:06d}|label={label}\n")
            handle.write(f"{sequence}\n")
    write_json(
        args.synthetic_dir / "synthetic_metadata.json",
        {
            "status": "completed",
            "source_raw_train_rows": len(train_sequences),
            "synthetic_rows": len(all_rows),
            "label_counts": label_counts([label for _, label in all_rows]),
            "requested_label_ratio": "label0:label1=1:%.2f"
            % args.synthetic_label1_to_label0_ratio,
            "realized_label1_to_label0_ratio": counts[1] / counts[0],
            "label_generation": {
                "label0_checkpoint": str(checkpoints[0]),
                "label1_checkpoint": str(checkpoints[1]),
                "generator_fold_number": GENERATOR_FOLD_NUMBER,
                "synthetic_label0_rows": counts[0],
                "synthetic_label1_rows": counts[1],
            },
            "sequence_length_bp": 600,
            "sampling": {
                "algorithm": "DDIM",
                "timesteps": {
                    "label0": int(sampling_configs[0]["timesteps"]),
                    "label1": int(sampling_configs[1]["timesteps"]),
                },
                "eta": {
                    "label0": float(sampling_configs[0]["ddim_eta"]),
                    "label1": float(sampling_configs[1]["ddim_eta"]),
                },
                "guidance_scale": {
                    "label0": float(sampling_configs[0]["guidance_scale"]),
                    "label1": float(sampling_configs[1]["guidance_scale"]),
                },
                "ema_checkpoints": {
                    "label0": str(checkpoints[0]),
                    "label1": str(checkpoints[1]),
                },
            },
            "overlap_policy": "reject exact and reverse-complement overlap with real train/test and synthetic duplicates",
            "raw_input_sha256": {
                "train.parquet": sha256_file(args.raw_data_dir / "train.parquet"),
                "test.parquet": sha256_file(args.raw_data_dir / "test.parquet"),
            },
        },
    )
    LOGGER.info("Wrote %d synthetic sequences to %s", len(all_rows), synthetic_csv)


def safe_prepare_target(target: Path, expected_marker: Optional[str] = None) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if expected_marker is not None and (target / expected_marker).is_file():
        return
    existing = [path for path in target.iterdir() if path.name not in {".DS_Store"}]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite non-empty target {target}; use a new output directory"
        )


def run_prepare_augmented(args: argparse.Namespace) -> None:
    train_sequences, train_labels, test_sequences, test_labels = load_raw_data(args.raw_data_dir)
    synthetic_sequences, synthetic_labels = read_supervised_csv(
        args.synthetic_dir / "synthetic_train.csv"
    )
    if args.smoke_test:
        train_sequences = train_sequences[: args.smoke_real_rows]
        train_labels = train_labels[: args.smoke_real_rows]
        test_sequences = test_sequences[: args.smoke_test_rows]
        test_labels = test_labels[: args.smoke_test_rows]
        expected_synthetic = len(train_sequences)
        synthetic_sequences = synthetic_sequences[:expected_synthetic]
        synthetic_labels = synthetic_labels[:expected_synthetic]
    if len(synthetic_sequences) != len(train_sequences):
        raise ValueError(
            f"Synthetic rows ({len(synthetic_sequences)}) must equal real train rows ({len(train_sequences)})"
        )
    safe_prepare_target(args.augmented_dir)
    args.augmented_dir.mkdir(parents=True, exist_ok=True)
    real_pool = args.augmented_dir / "real_kfold_pool.csv"
    train_csv = args.augmented_dir / "train.csv"
    dev_csv = args.augmented_dir / "dev.csv"
    test_csv = args.augmented_dir / "test.csv"
    synthetic_csv = args.augmented_dir / "synthetic_train.csv"
    combined_csv = args.augmented_dir / "combined_train.csv"
    atomic_write_csv(real_pool, zip(train_sequences, train_labels.tolist()))
    split_at = int(round(len(train_sequences) * 0.9))
    atomic_write_csv(train_csv, zip(train_sequences[:split_at], train_labels[:split_at].tolist()))
    atomic_write_csv(dev_csv, zip(train_sequences[split_at:], train_labels[split_at:].tolist()))
    atomic_write_csv(test_csv, zip(test_sequences, test_labels.tolist()))
    atomic_write_csv(synthetic_csv, zip(synthetic_sequences, synthetic_labels.tolist()))
    atomic_write_csv(
        combined_csv,
        list(zip(train_sequences, train_labels.tolist()))
        + list(zip(synthetic_sequences, synthetic_labels.tolist())),
    )
    splits = build_kfold_splits(len(train_sequences), args.seed)
    np.savez_compressed(
        args.augmented_dir / "fold_indices.npz",
        **{
            f"fold_{index + 1}_train_indices": train_index
            for index, (train_index, _) in enumerate(splits)
        },
        **{
            f"fold_{index + 1}_validation_indices": validation_index
            for index, (_, validation_index) in enumerate(splits)
        },
    )
    write_json(
        args.augmented_dir / "fold_plan.json",
        {
            "splitter": "sklearn.model_selection.KFold",
            "n_splits": 4,
            "shuffle": True,
            "random_state": args.seed,
            "pool_order": "raw train.parquet source order",
            "test_in_splitter": False,
            "generator_source": "Fold 1 real training subset",
            "generator_fold_number": GENERATOR_FOLD_NUMBER,
            "synthetic_label_ratio": "label0:label1=1:%.2f"
            % args.synthetic_label1_to_label0_ratio,
            "synthetic_label_counts": label_counts(synthetic_labels),
            "folds": [
                {
                    "fold_id_zero_based": index,
                    "fold_number_one_based": index + 1,
                    "real_train_rows": len(train_index),
                    "real_validation_rows": len(validation_index),
                    "real_train_label_counts": label_counts(train_labels[train_index]),
                    "real_validation_label_counts": label_counts(train_labels[validation_index]),
                    "synthetic_train_rows": len(synthetic_sequences),
                }
                for index, (train_index, validation_index) in enumerate(splits)
            ],
        },
    )
    overlap_sets = {
        "real_train": {canonical_sequence(sequence) for sequence in train_sequences},
        "real_test": {canonical_sequence(sequence) for sequence in test_sequences},
        "synthetic": {canonical_sequence(sequence) for sequence in synthetic_sequences},
    }
    write_json(
        args.augmented_dir / "conversion_summary.json",
        {
            "format": "DNABERT-2 supervised sequence classification CSV",
            "task_name": "splice_sites_donors",
            "sources": {
                "raw_train": str(args.raw_data_dir / "train.parquet"),
                "raw_test": str(args.raw_data_dir / "test.parquet"),
                "synthetic": str(args.synthetic_dir / "synthetic_train.csv"),
            },
            "source_sha256": {
                "raw_train": sha256_file(args.raw_data_dir / "train.parquet"),
                "raw_test": sha256_file(args.raw_data_dir / "test.parquet"),
                "synthetic": sha256_file(args.synthetic_dir / "synthetic_train.csv"),
            },
            "split_policy": {
                "real_kfold_pool": "all raw train.parquet rows in source order",
                "fold_rule": "ordinary shuffled 4-fold KFold over real_kfold_pool",
                "augmentation_rule": "all synthetic_train.csv rows appended to every fold training subset only",
                "fixed_test": "raw test.parquet converted to test.csv and never used for fold selection",
                "generator_source": "Fold 1 real training subset; reused for all four classifier folds",
            },
            "training_profile": {
                "model": "DNABERT-2-117M",
                "learning_rate": 1e-4,
                "batch_size": 64,
                "folds": 4,
            },
            "rows": {
                "real_kfold_pool": len(train_sequences),
                "synthetic_train": len(synthetic_sequences),
                "combined_train": len(train_sequences) + len(synthetic_sequences),
                "real_test": len(test_sequences),
            },
            "label_counts": {
                "real_kfold_pool": label_counts(train_labels),
                "synthetic_train": label_counts(synthetic_labels),
                "real_test": label_counts(test_labels),
            },
            "integrity": {
                "real_kfold_pool_only_real_nt": True,
                "synthetic_only_in_fold_train": True,
                "validation_and_test_only_real_nt": True,
                "sequence_or_reverse_complement_overlap_counts": {
                    "real_train__synthetic": len(overlap_sets["real_train"] & overlap_sets["synthetic"]),
                    "real_test__synthetic": len(overlap_sets["real_test"] & overlap_sets["synthetic"]),
                },
            },
            "smoke_test": bool(args.smoke_test),
        },
    )
    (args.augmented_dir / "PREPARED").touch()
    LOGGER.info("Prepared augmented data under %s", args.augmented_dir)


class TokenizedSequenceDataset(Dataset):
    def __init__(
        self,
        sequences: Sequence[str],
        labels: np.ndarray,
        tokenizer: Any,
        max_length: int = 512,
    ):
        if len(sequences) != len(labels):
            raise ValueError("Sequence and label counts differ")
        tokenized = tokenizer(
            list(sequences),
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids = tokenized["input_ids"]
        self.attention_mask = tokenized["attention_mask"]
        self.labels = torch.tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
        }


def load_dnabert2_support() -> Any:
    finetune_dir = REPO_ROOT / "compared_models/models/DNABERT_2/finetune"
    if str(finetune_dir) not in sys.path:
        sys.path.insert(0, str(finetune_dir))
    from train import disable_legacy_triton_flash_attention

    return disable_legacy_triton_flash_attention


def classification_metrics(eval_prediction: Any) -> Dict[str, float]:
    predictions = eval_prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predictions = np.asarray(predictions)
    if predictions.ndim > 1:
        predictions = np.argmax(predictions, axis=-1)
    labels = np.asarray(eval_prediction.label_ids).reshape(-1)
    predictions = predictions.reshape(-1)
    return {
        "mcc": float(sklearn.metrics.matthews_corrcoef(labels, predictions)),
        "accuracy": float(sklearn.metrics.accuracy_score(labels, predictions)),
        "f1": float(
            sklearn.metrics.f1_score(labels, predictions, average="macro", zero_division=0)
        ),
    }


def prediction_diagnostics(
    raw_predictions: Any,
    labels: Sequence[int],
) -> Dict[str, Any]:
    """Summarize class coverage and numerical health for collapse detection."""
    if isinstance(raw_predictions, tuple):
        raw_predictions = raw_predictions[0]
    logits = np.asarray(raw_predictions)
    if logits.ndim == 1:
        predicted = logits.astype(np.int64)
    else:
        predicted = np.argmax(logits, axis=-1).astype(np.int64)
    expected = np.asarray(labels, dtype=np.int64).reshape(-1)
    predicted = predicted.reshape(-1)
    if len(predicted) != len(expected):
        raise ValueError(
            f"Prediction count {len(predicted)} does not match label count {len(expected)}"
        )
    return {
        "predicted_label_counts": label_counts(predicted),
        "true_label_counts": label_counts(expected),
        "predicted_class_count": int(len(np.unique(predicted))),
        "logits_shape": list(logits.shape),
        "valid_binary_logits_shape": bool(
            logits.ndim == 2 and logits.shape[0] == len(expected) and logits.shape[1] == 2
        ),
        "confusion_matrix_label_order_0_1": sklearn.metrics.confusion_matrix(
            expected, predicted, labels=[0, 1]
        ).tolist(),
        "finite_logits": bool(np.isfinite(logits).all()),
        "logit_mean": float(np.mean(logits)),
        "logit_std": float(np.std(logits)),
    }


def runtime_manifest() -> Dict[str, Any]:
    return {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "visible_device_count": int(torch.cuda.device_count()),
        "device_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
    }


def run_train_fold(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Each DNABERT-2 fold must run with exactly one visible PPU/GPU; set CUDA_VISIBLE_DEVICES"
        )
    torch.cuda.set_device(0)
    classifier_seed_base = (
        args.seed if args.classifier_seed_base is None else args.classifier_seed_base
    )
    classifier_seed = classifier_seed_base + args.fold_id
    set_global_seed(classifier_seed)
    fold_dir = args.output_root / f"fold_{args.fold_id + 1}"
    result_path = fold_dir / "fold_result.json"
    success_path = fold_dir / "SUCCESS"
    if not (args.augmented_dir / "PREPARED").is_file():
        raise FileNotFoundError("Run prepare_augmented before train_fold")
    validate_classifier_input_profile(args)
    has_result = result_path.is_file()
    has_success = success_path.is_file()
    if has_result or has_success:
        if not (has_result and has_success):
            raise RuntimeError(
                f"Incomplete prior fold artifacts in {fold_dir}; use a fresh --output-root"
            )
        existing_result = read_json(result_path)
        current_protocol_signature = classifier_protocol_signature(
            args,
            classifier_seed_base,
            include_test_csv=True,
        )
        current_fold_signature = fold_run_signature(
            current_protocol_signature,
            args.fold_id,
            classifier_seed,
        )
        existing_mcc = existing_result.get("test_mcc")
        reuse_is_valid = bool(
            existing_result.get("status") == "tested"
            and not existing_result.get("smoke_test", True)
            and existing_result.get("validation_gate_passed")
            and existing_result.get("test_output_valid")
            and existing_result.get("real_train_rows") == EXPECTED_TRAIN_ROWS * 3 // 4
            and existing_result.get("synthetic_train_rows") == EXPECTED_TRAIN_ROWS
            and existing_result.get("validation_rows") == EXPECTED_TRAIN_ROWS // 4
            and existing_result.get("test_rows") == EXPECTED_TEST_ROWS
            and existing_mcc is not None
            and math.isfinite(float(existing_mcc))
            and existing_result.get("fold_run_signature_sha256")
            == current_fold_signature["sha256"]
        )
        if not reuse_is_valid:
            raise RuntimeError(
                f"Prior fold result is stale or non-formal in {fold_dir}; "
                "use a fresh --output-root"
            )
        LOGGER.info("Reusing verified completed fold %d", args.fold_id + 1)
        return
    if fold_dir.is_dir() and any(fold_dir.iterdir()):
        raise RuntimeError(
            f"Unverified prior artifacts exist in {fold_dir}; use a fresh --output-root"
        )
    protocol_signature = classifier_protocol_signature(
        args,
        classifier_seed_base,
        include_test_csv=False,
    )
    with np.load(args.augmented_dir / "fold_indices.npz") as plan:
        real_train_indices = plan[f"fold_{args.fold_id + 1}_train_indices"].astype(np.int64)
        real_validation_indices = plan[
            f"fold_{args.fold_id + 1}_validation_indices"
        ].astype(np.int64)
    real_sequences, real_labels = read_supervised_csv(
        args.augmented_dir / "real_kfold_pool.csv"
    )
    synthetic_sequences, synthetic_labels = read_supervised_csv(
        args.augmented_dir / "synthetic_train.csv"
    )
    if not args.smoke_test and (
        len(real_sequences) != EXPECTED_TRAIN_ROWS
        or len(synthetic_sequences) != EXPECTED_TRAIN_ROWS
    ):
        raise ValueError(
            "Formal train_fold requires exactly 30000 real-pool and 30000 synthetic rows"
        )
    if args.smoke_test:
        real_train_indices = real_train_indices[
            : min(args.smoke_real_rows, len(real_train_indices))
        ]
        real_validation_indices = real_validation_indices[
            : min(args.smoke_real_rows, len(real_validation_indices))
        ]
        synthetic_sequences = synthetic_sequences[: args.smoke_real_rows]
        synthetic_labels = synthetic_labels[: args.smoke_real_rows]
    train_sequences = [real_sequences[index] for index in real_train_indices.tolist()]
    train_labels = real_labels[real_train_indices]
    train_sequences = train_sequences + synthetic_sequences
    train_labels = np.concatenate((train_labels, synthetic_labels))
    validation_sequences = [
        real_sequences[index] for index in real_validation_indices.tolist()
    ]
    validation_labels = real_labels[real_validation_indices]
    output_dir = fold_dir / "trainer"
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info(
        "Fold %d: real_train=%d synthetic_train=%d real_validation=%d real_test=deferred "
        "precision=%s scheduler=%s warmup_ratio=%.4f classifier_seed=%d",
        args.fold_id + 1,
        len(real_train_indices),
        len(synthetic_sequences),
        len(real_validation_indices),
        args.classifier_precision,
        args.classifier_lr_scheduler,
        args.classifier_warmup_ratio,
        classifier_seed,
    )
    try:
        import transformers

        disable_legacy_triton_flash_attention = load_dnabert2_support()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(args.model_path),
            model_max_length=512,
            padding_side="right",
            use_fast=True,
            trust_remote_code=True,
            local_files_only=True,
        )
        train_dataset = TokenizedSequenceDataset(train_sequences, train_labels, tokenizer)
        validation_dataset = TokenizedSequenceDataset(
            validation_sequences, validation_labels, tokenizer
        )
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            str(args.model_path),
            num_labels=2,
            trust_remote_code=True,
            local_files_only=True,
        )
        disable_legacy_triton_flash_attention(model)
        training_kwargs: Dict[str, Any] = {
            "output_dir": str(output_dir),
            "overwrite_output_dir": False,
            "do_train": True,
            "do_eval": True,
            "per_device_train_batch_size": 64,
            "per_device_eval_batch_size": 64,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1e-4,
            "optim": "adamw_torch",
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "weight_decay": 0.1,
            "max_grad_norm": 1.0,
            "num_train_epochs": (
                1.0 if args.smoke_test else args.classifier_max_epochs
            ),
            "max_steps": 1 if args.smoke_test else -1,
            "warmup_ratio": args.classifier_warmup_ratio,
            "lr_scheduler_type": args.classifier_lr_scheduler,
            "logging_strategy": "steps",
            "logging_steps": 1 if args.smoke_test else 10,
            "save_strategy": "epoch",
            "load_best_model_at_end": True,
            "metric_for_best_model": "mcc",
            "greater_is_better": True,
            "save_total_limit": 1,
            "eval_accumulation_steps": 1,
            "bf16": args.classifier_precision == "bf16",
            "fp16": False,
            "tf32": False,
            "gradient_checkpointing": False,
            "dataloader_num_workers": 0 if args.smoke_test else 4,
            "dataloader_pin_memory": True,
            "report_to": [],
            "seed": classifier_seed,
            "data_seed": classifier_seed,
            "run_name": f"ddim_dnabert2_splice_sites_donors_fold{args.fold_id + 1}",
        }
        if args.classifier_lr_scheduler == "reduce_lr_on_plateau":
            training_kwargs["lr_scheduler_kwargs"] = {
                "patience": 1,
                "factor": 0.5,
                "mode": "max",
            }
        argument_parameters = inspect.signature(transformers.TrainingArguments).parameters
        if "eval_strategy" in argument_parameters:
            training_kwargs["eval_strategy"] = "epoch"
        else:
            training_kwargs["evaluation_strategy"] = "epoch"
        if "save_only_model" in argument_parameters:
            training_kwargs["save_only_model"] = True
        training_args = transformers.TrainingArguments(**training_kwargs)
        callbacks = [
            transformers.EarlyStoppingCallback(
                early_stopping_patience=1 if args.smoke_test else 5
            )
        ]
        trainer_kwargs: Dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": validation_dataset,
            "data_collator": transformers.default_data_collator,
            "compute_metrics": classification_metrics,
            "callbacks": callbacks,
        }
        trainer_parameters = inspect.signature(transformers.Trainer).parameters
        if "processing_class" in trainer_parameters:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = transformers.Trainer(**trainer_kwargs)
        train_result = trainer.train()
        validation_prediction = trainer.predict(
            validation_dataset, metric_key_prefix="validation"
        )
        validation_metrics = dict(validation_prediction.metrics)
        validation_diagnostics = prediction_diagnostics(
            validation_prediction.predictions,
            validation_prediction.label_ids,
        )
        validation_mcc = float(validation_metrics["validation_mcc"])
        validation_collapsed = bool(
            not math.isfinite(validation_mcc)
            or not validation_diagnostics["finite_logits"]
            or not validation_diagnostics["valid_binary_logits_shape"]
            or validation_diagnostics["predicted_class_count"] < 2
            or validation_mcc <= 0.0
        )
        validation_gate_passed = not validation_collapsed
        validation_logits = validation_prediction.predictions
        if isinstance(validation_logits, tuple):
            validation_logits = validation_logits[0]
        np.savez_compressed(
            fold_dir / "validation_predictions.npz",
            labels=np.asarray(validation_prediction.label_ids, dtype=np.int64),
            logits=np.asarray(validation_logits, dtype=np.float32),
        )

        test_metrics: Optional[Dict[str, Any]] = None
        test_diagnostics: Optional[Dict[str, Any]] = None
        test_mcc: Optional[float] = None
        test_output_valid = False
        test_rows: Optional[int] = None
        test_skip_reason: Optional[str] = None
        if args.skip_test:
            test_skip_reason = "requested_by_skip_test"
        elif not validation_gate_passed:
            test_skip_reason = "validation_gate_rejected"
        else:
            # Do not read or tokenize the held-out test set until the validation-only
            # gate has accepted the trained checkpoint.
            test_sequences, test_labels = read_supervised_csv(
                args.augmented_dir / "test.csv"
            )
            if args.smoke_test:
                test_sequences = test_sequences[: args.smoke_test_rows]
                test_labels = test_labels[: args.smoke_test_rows]
            test_rows = len(test_sequences)
            if not args.smoke_test and test_rows != EXPECTED_TEST_ROWS:
                raise ValueError("Formal train_fold requires exactly 3000 real test rows")
            test_dataset = TokenizedSequenceDataset(
                test_sequences, test_labels, tokenizer
            )
            test_prediction = trainer.predict(test_dataset, metric_key_prefix="test")
            test_metrics = dict(test_prediction.metrics)
            test_diagnostics = prediction_diagnostics(
                test_prediction.predictions,
                test_prediction.label_ids,
            )
            test_mcc = float(test_metrics["test_mcc"])
            test_output_valid = bool(
                math.isfinite(test_mcc)
                and test_diagnostics["finite_logits"]
                and test_diagnostics["valid_binary_logits_shape"]
            )
            if not test_output_valid:
                test_skip_reason = "invalid_test_output"
            test_logits = test_prediction.predictions
            if isinstance(test_logits, tuple):
                test_logits = test_logits[0]
            np.savez_compressed(
                fold_dir / "test_predictions.npz",
                labels=np.asarray(test_prediction.label_ids, dtype=np.int64),
                logits=np.asarray(test_logits, dtype=np.float32),
            )
            protocol_payload = copy.deepcopy(protocol_signature["payload"])
            protocol_payload["augmented_files_sha256"]["test.csv"] = sha256_file(
                args.augmented_dir / "test.csv"
            )
            protocol_signature = signed_payload(protocol_payload)
        current_fold_signature = fold_run_signature(
            protocol_signature,
            args.fold_id,
            classifier_seed,
        )
        if test_output_valid and args.smoke_test:
            result_status = "smoke_tested"
        elif test_output_valid:
            result_status = "tested"
        elif test_mcc is not None:
            result_status = "test_rejected"
        elif validation_gate_passed:
            result_status = "validated_not_tested"
        else:
            result_status = "validation_rejected"
        result = {
            "status": result_status,
            "fold_id_zero_based": args.fold_id,
            "fold_number_one_based": args.fold_id + 1,
            "kfold_seed": args.seed,
            "classifier_seed_base": classifier_seed_base,
            "classifier_seed": classifier_seed,
            "smoke_test": bool(args.smoke_test),
            "learning_rate": 1e-4,
            "batch_size": 64,
            "real_train_rows": len(real_train_indices),
            "synthetic_train_rows": len(synthetic_sequences),
            "validation_rows": len(real_validation_indices),
            "test_rows": test_rows,
            "classifier_precision": args.classifier_precision,
            "classifier_lr_scheduler": args.classifier_lr_scheduler,
            "classifier_warmup_ratio": args.classifier_warmup_ratio,
            "classifier_warmup_steps": int(
                training_args.get_warmup_steps(trainer.state.max_steps)
            ),
            "classifier_max_epochs": args.classifier_max_epochs,
            "validation_collapsed": validation_collapsed,
            "validation_gate_passed": validation_gate_passed,
            "validation_real_only": True,
            "test_real_only": True,
            "test_evaluated": test_mcc is not None,
            "test_output_valid": test_output_valid,
            "test_skip_reason": test_skip_reason,
            "validation_gated_test": True,
            "synthetic_in_validation": False,
            "synthetic_in_test": False,
            "validation_metrics": validation_metrics,
            "validation_diagnostics": validation_diagnostics,
            "test_metrics": test_metrics,
            "test_diagnostics": test_diagnostics,
            "test_mcc": test_mcc,
            "protocol_signature_sha256": protocol_signature["sha256"],
            "protocol_signature": protocol_signature["payload"],
            "fold_run_signature_sha256": current_fold_signature["sha256"],
            "trainer_global_steps": int(trainer.state.global_step),
            "best_validation_mcc": (
                None
                if trainer.state.best_metric is None
                else float(trainer.state.best_metric)
            ),
            "train_metrics": dict(train_result.metrics),
            "runtime": runtime_manifest(),
        }
        write_json(result_path, result)
        if result_status == "tested":
            for checkpoint in output_dir.glob("checkpoint-*"):
                if checkpoint.is_dir():
                    shutil.rmtree(checkpoint)
            success_path.touch()
        LOGGER.info(
            "Fold %d completed: validation_mcc=%.6f collapsed=%s test_mcc=%s",
            args.fold_id + 1,
            validation_mcc,
            validation_collapsed,
            "skipped" if test_mcc is None else f"{test_mcc:.6f}",
        )
    except Exception:
        LOGGER.exception("Fold %d failed", args.fold_id + 1)
        raise


def run_aggregate(args: argparse.Namespace) -> None:
    results: List[Dict[str, Any]] = []
    for fold_id in tqdm(range(4), desc="Aggregating folds", unit="fold"):
        result_path = args.output_root / f"fold_{fold_id + 1}" / "fold_result.json"
        if not result_path.is_file():
            raise FileNotFoundError(result_path)
        result = read_json(result_path)
        if not result.get("test_real_only") or result.get("synthetic_in_test"):
            raise ValueError(f"Data provenance check failed for {result_path}")
        if (
            result.get("status") != "tested"
            or result.get("smoke_test")
            or result.get("validation_collapsed")
            or not result.get("validation_gate_passed")
            or not result.get("validation_gated_test")
            or not result.get("test_evaluated")
            or not result.get("test_output_valid")
        ):
            raise ValueError(f"Validation/test gate check failed for {result_path}")
        expected_counts = {
            "real_train_rows": EXPECTED_TRAIN_ROWS * 3 // 4,
            "synthetic_train_rows": EXPECTED_TRAIN_ROWS,
            "validation_rows": EXPECTED_TRAIN_ROWS // 4,
            "test_rows": EXPECTED_TEST_ROWS,
        }
        actual_counts = {field: result.get(field) for field in expected_counts}
        if actual_counts != expected_counts:
            raise ValueError(
                f"Formal fold row counts are invalid in {result_path}: {actual_counts}"
            )
        test_mcc = result.get("test_mcc")
        if test_mcc is None or not math.isfinite(float(test_mcc)):
            raise ValueError(f"Non-finite or missing test MCC in {result_path}")
        results.append(result)
    comparable_fields = (
        "kfold_seed",
        "classifier_seed_base",
        "learning_rate",
        "batch_size",
        "classifier_precision",
        "classifier_lr_scheduler",
        "classifier_warmup_ratio",
        "classifier_max_epochs",
        "synthetic_train_rows",
        "classifier_warmup_steps",
        "protocol_signature_sha256",
    )
    reference_config = {field: results[0].get(field) for field in comparable_fields}
    for result in results[1:]:
        candidate_config = {field: result.get(field) for field in comparable_fields}
        if candidate_config != reference_config:
            raise ValueError(
                "Fold configurations differ; refusing to report a mixed-protocol MCC/SE"
            )
    values = np.asarray([float(result["test_mcc"]) for result in results], dtype=np.float64)
    mean_mcc = float(values.mean())
    standard_error = float(values.std(ddof=1) / math.sqrt(len(values)))
    summary = {
        "test_mcc": mean_mcc,
        "test_se": standard_error,
        "fold_count": len(values),
        "fold_test_mcc": values.tolist(),
        "metric": "test MCC",
        "standard_error": "sample standard deviation across four fold test MCC values divided by sqrt(4)",
        "data_provenance": {
            "validation_real_only": True,
            "test_real_only": True,
            "synthetic_train_only": True,
        },
    }
    write_json(args.output_root / "cross_validation_summary.json", summary)
    write_json(
        args.output_root / "final_test_mcc_se.json",
        {"test_mcc": mean_mcc, "test_se": standard_error},
    )
    print(f"Test MCC: {mean_mcc:.6f}")
    print(f"SE: {standard_error:.6f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        required=True,
        choices=("diffusion_train", "sample", "prepare_augmented", "train_fold", "aggregate"),
    )
    parser.add_argument("--raw-data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYNTHETIC_DIR)
    parser.add_argument("--augmented-dir", type=Path, default=DEFAULT_AUGMENTED_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--diffusion-root", type=Path)
    parser.add_argument("--label0-checkpoint", type=Path)
    parser.add_argument("--label1-checkpoint", type=Path)
    parser.add_argument(
        "--generator-label",
        type=int,
        help="Train only this independent DDIM generator (0 or 1); useful for parallel single-PPU jobs.",
    )
    parser.add_argument("--model-path", type=Path, default=MODEL_DIR)
    parser.add_argument("--fold-id", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--classifier-seed-base",
        type=int,
        help=(
            "Base DNABERT-2 initialization/data-loader seed; fold id is added. "
            "The KFold split remains fixed by --seed."
        ),
    )
    parser.add_argument(
        "--classifier-precision",
        choices=("bf16", "fp32"),
        default="bf16",
    )
    parser.add_argument(
        "--classifier-lr-scheduler",
        choices=("reduce_lr_on_plateau", "linear", "cosine"),
        default="reduce_lr_on_plateau",
    )
    parser.add_argument("--classifier-warmup-ratio", type=float, default=0.0)
    parser.add_argument("--classifier-max-epochs", type=float, default=1000.0)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip fixed-test evaluation during validation-only configuration selection.",
    )
    parser.add_argument(
        "--validation-gated-test",
        action="store_true",
        default=True,
        help=(
            "Deprecated compatibility flag; validation-gated test evaluation is "
            "always enforced."
        ),
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-real-rows", type=int, default=128)
    parser.add_argument("--smoke-test-rows", type=int, default=32)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--synthetic-label1-to-label0-ratio",
        type=float,
        default=DEFAULT_SYNTHETIC_LABEL1_TO_LABEL0_RATIO,
    )
    parser.add_argument("--sampling-batch-size", type=int, default=64)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    parser.add_argument("--diffusion-timesteps", type=int, default=100)
    parser.add_argument("--diffusion-epochs", type=int, default=150)
    parser.add_argument("--diffusion-batch-size", type=int, default=16)
    parser.add_argument("--diffusion-learning-rate", type=float, default=1e-5)
    parser.add_argument("--diffusion-gradient-accumulation", type=int, default=8)
    parser.add_argument("--diffusion-num-workers", type=int, default=4)
    parser.add_argument("--diffusion-max-batches", type=int)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    for attribute in (
        "raw_data_dir",
        "synthetic_dir",
        "augmented_dir",
        "output_root",
        "model_path",
        "checkpoint",
        "diffusion_root",
        "label0_checkpoint",
        "label1_checkpoint",
    ):
        value = getattr(args, attribute)
        if value is not None:
            setattr(args, attribute, value.expanduser().resolve())
    if args.seed != SEED:
        raise ValueError("This experiment fixes --seed at 42")
    if args.classifier_seed_base is not None and args.classifier_seed_base < 0:
        raise ValueError("--classifier-seed-base must be non-negative")
    if not 0.0 <= args.classifier_warmup_ratio < 1.0:
        raise ValueError("--classifier-warmup-ratio must be in [0, 1)")
    if (
        args.classifier_lr_scheduler == "reduce_lr_on_plateau"
        and args.classifier_warmup_ratio != 0.0
    ):
        raise ValueError(
            "--classifier-warmup-ratio must be 0 with reduce_lr_on_plateau"
        )
    if not math.isfinite(args.classifier_max_epochs) or args.classifier_max_epochs <= 0:
        raise ValueError("--classifier-max-epochs must be positive and finite")
    if args.mode == "train_fold" and args.fold_id not in range(4):
        raise ValueError("--fold-id must be one of 0,1,2,3")
    if args.generator_label is not None:
        if args.mode != "diffusion_train":
            raise ValueError("--generator-label is only valid with --mode diffusion_train")
        if args.generator_label not in (0, 1):
            raise ValueError("--generator-label must be 0 or 1")
    if args.mode == "aggregate" and args.smoke_test:
        raise ValueError("Aggregate smoke results with the normal aggregate mode")
    if args.smoke_real_rows <= 0 or args.smoke_test_rows <= 0:
        raise ValueError("Smoke-test row counts must be positive")
    if args.diffusion_batch_size <= 0 or args.sampling_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    if args.diffusion_gradient_accumulation <= 0:
        raise ValueError("Gradient accumulation must be positive")
    if (
        not math.isfinite(args.synthetic_label1_to_label0_ratio)
        or args.synthetic_label1_to_label0_ratio <= 0
    ):
        raise ValueError("Synthetic label1/label0 ratio must be positive and finite")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    configure_logging(args.output_root)
    if args.mode == "diffusion_train":
        run_diffusion_train(args)
    elif args.mode == "sample":
        run_sample(args)
    elif args.mode == "prepare_augmented":
        run_prepare_augmented(args)
    elif args.mode == "train_fold":
        run_train_fold(args)
    elif args.mode == "aggregate":
        run_aggregate(args)
    else:  # pragma: no cover
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
