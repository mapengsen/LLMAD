#!/usr/bin/env python3
"""Train label-specific WGAN-GP models for revised NT DNA sequences.

The script intentionally keeps DNA sequences discrete at the data boundary:
real sequences are encoded as A/C/G/T one-hot tensors, the generator is
trained against continuous per-position simplex vectors, and generated
sequences are decoded with an argmax at each position.  It also owns the
provenance checks used by the downstream 4-fold experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


DNA_ALPHABET = "ACGT"
DNA_TO_INDEX = {base: index for index, base in enumerate(DNA_ALPHABET)}
INDEX_TO_DNA = np.asarray(list(DNA_ALPHABET))
DEFAULT_SEED = 42


def set_seed(seed: int) -> None:
    """Set all local RNGs used by data preparation and model training."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reverse_complement(sequence: str) -> str:
    table = str.maketrans("ACGT", "TGCA")
    return sequence.translate(table)[::-1]


def canonical_key(sequence: str) -> str:
    sequence = sequence.upper()
    return min(sequence, reverse_complement(sequence))


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def detect_column(columns: Iterable[Any], candidates: Sequence[str], kind: str) -> str:
    normalized = {str(column).lstrip("\ufeff").strip(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return str(normalized[candidate])
    lowered = {str(key).lower(): value for key, value in normalized.items()}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return str(lowered[candidate.lower()])
    raise ValueError(f"无法在列 {sorted(normalized)} 中识别 {kind} 字段。")


def read_frame(path: Path, *, require_label: bool = True) -> pd.DataFrame:
    """Read parquet/CSV and normalize to at least sequence and label columns."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"数据文件不存在：{path}")
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)
    frame = frame.copy()
    frame.columns = [str(column).lstrip("\ufeff").strip() for column in frame.columns]
    sequence_column = detect_column(
        frame.columns,
        ("sequence", "seq", "dna_sequence", "dna_seq", "text"),
        "sequence",
    )
    if require_label:
        label_column = detect_column(
            frame.columns,
            ("label", "target", "y"),
            "label",
        )
    else:
        label_column = None
    if frame[sequence_column].isna().any():
        raise ValueError(f"{path} 含空 sequence。")
    output = pd.DataFrame(
        {"sequence": frame[sequence_column].astype(str).str.strip().str.upper()}
    )
    if label_column is not None:
        labels = pd.to_numeric(frame[label_column], errors="coerce")
        if labels.isna().any() or not labels.mod(1).eq(0).all():
            raise ValueError(f"{path} 的 label 不是整数。")
        output["label"] = labels.astype(np.int64)
    if "id" in frame.columns:
        output["id"] = frame["id"].astype(str)
    elif "name" in frame.columns:
        output["id"] = frame["name"].astype(str)
    return output


def validate_frame(
    frame: pd.DataFrame,
    source: str,
    *,
    expected_length: int | None = None,
    binary: bool = True,
) -> int:
    if "sequence" not in frame.columns:
        raise ValueError(f"{source} 缺少 sequence 列。")
    if "label" not in frame.columns:
        raise ValueError(f"{source} 缺少 label 列。")
    if frame.empty:
        raise ValueError(f"{source} 为空。")
    if frame["sequence"].isna().any() or frame["label"].isna().any():
        raise ValueError(f"{source} 含空 sequence/label。")
    lengths = frame["sequence"].str.len()
    if expected_length is not None and not lengths.eq(expected_length).all():
        raise ValueError(
            f"{source} 序列长度不一致：expected={expected_length}, "
            f"observed={lengths.value_counts().sort_index().to_dict()}"
        )
    bad = ~frame["sequence"].str.fullmatch(r"[ACGT]+")
    if bad.any():
        examples = frame.loc[bad, "sequence"].head(3).tolist()
        raise ValueError(f"{source} 含 A/C/G/T 之外字符，示例：{examples}")
    labels = sorted(int(value) for value in frame["label"].unique())
    if binary and labels != [0, 1]:
        raise ValueError(f"{source} 不是二分类，labels={labels}")
    return int(lengths.mode().iloc[0])


def frame_summary(path: Path) -> dict[str, Any]:
    """Return the requested data-format audit without exposing full sequences."""
    if path.suffix.lower() == ".parquet":
        raw = pd.read_parquet(path)
    else:
        raw = pd.read_csv(path)
    frame = read_frame(path)
    length_counts = frame["sequence"].str.len().value_counts().sort_index()
    return {
        "file": str(path.resolve()),
        "sha256": sha256_file(path),
        "rows": int(len(frame)),
        "columns": [str(column) for column in raw.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in raw.dtypes.items()},
        "sequence_length_counts": {
            str(int(length)): int(count) for length, count in length_counts.items()
        },
        "sequence_unique_rows": int(frame["sequence"].nunique()),
        "canonical_unique_rows": int(frame["sequence"].map(canonical_key).nunique()),
        "label_counts": {
            str(int(label)): int(count)
            for label, count in frame["label"].value_counts().sort_index().items()
        },
        "bad_acgt_rows": int((~frame["sequence"].str.fullmatch(r"[ACGT]+")).sum()),
        "sample": {
            "sequence": frame.iloc[0]["sequence"],
            "label": int(frame.iloc[0]["label"]),
        },
    }


def audit_data(
    raw_task_dir: Path,
    processed_task_dir: Path | None,
    output_json: Path,
) -> dict[str, Any]:
    raw_train_path = raw_task_dir / "train.parquet"
    raw_test_path = raw_task_dir / "test.parquet"
    raw_train = read_frame(raw_train_path)
    raw_test = read_frame(raw_test_path)
    raw_length = validate_frame(raw_train, "raw train")
    validate_frame(raw_test, "raw test", expected_length=raw_length)
    raw_train_keys = {canonical_key(sequence) for sequence in raw_train["sequence"]}
    raw_test_keys = {canonical_key(sequence) for sequence in raw_test["sequence"]}
    audit: dict[str, Any] = {
        "raw_task": raw_task_dir.name,
        "raw_split_contract": {
            "train": str(raw_train_path.resolve()),
            "validation": None,
            "test": str(raw_test_path.resolve()),
            "note": "原始 revised NT 文件只有 train/test；validation 是下游预处理产生的保留集。",
        },
        "raw_train": frame_summary(raw_train_path),
        "raw_test": frame_summary(raw_test_path),
        "raw_train_test_canonical_overlap": int(len(raw_train_keys & raw_test_keys)),
    }
    if processed_task_dir is not None:
        split_summaries: dict[str, Any] = {}
        for split in ("train", "dev", "test"):
            split_path = processed_task_dir / f"{split}.csv"
            if split_path.is_file():
                split_summaries[split] = frame_summary(split_path)
        if "train" not in split_summaries or "dev" not in split_summaries:
            raise FileNotFoundError(
                f"下游 train/dev 不完整：{processed_task_dir}；"
                "请先生成 revised NT 的 90/10 train/dev 划分。"
            )
        processed_train = read_frame(processed_task_dir / "train.csv")
        processed_dev = read_frame(processed_task_dir / "dev.csv")
        processed_test = read_frame(processed_task_dir / "test.csv")
        validate_frame(processed_train, "processed train", expected_length=raw_length)
        validate_frame(processed_dev, "processed dev", expected_length=raw_length)
        validate_frame(processed_test, "processed test", expected_length=raw_length)
        processed_train_keys = {canonical_key(sequence) for sequence in processed_train["sequence"]}
        processed_dev_keys = {canonical_key(sequence) for sequence in processed_dev["sequence"]}
        processed_test_keys = {canonical_key(sequence) for sequence in processed_test["sequence"]}
        audit["processed_splits"] = split_summaries
        audit["processed_provenance"] = {
            "train_subset_of_raw_train": processed_train_keys <= raw_train_keys,
            "dev_subset_of_raw_train": processed_dev_keys <= raw_train_keys,
            "test_subset_of_raw_test": processed_test_keys <= raw_test_keys,
            "train_dev_canonical_overlap": int(len(processed_train_keys & processed_dev_keys)),
            "train_test_canonical_overlap": int(len(processed_train_keys & processed_test_keys)),
            "dev_test_canonical_overlap": int(len(processed_dev_keys & processed_test_keys)),
            "wgan_input": str((processed_task_dir / "train.csv").resolve()),
            "wgan_excluded": [
                str((processed_task_dir / "dev.csv").resolve()),
                str((processed_task_dir / "test.csv").resolve()),
            ],
        }
        provenance = audit["processed_provenance"]
        if not (
            provenance["train_subset_of_raw_train"]
            and provenance["dev_subset_of_raw_train"]
            and provenance["test_subset_of_raw_test"]
        ):
            raise ValueError("processed train/dev/test 与 raw train/test 的 provenance 校验失败。")
        if any(
            provenance[key] != 0
            for key in (
                "train_dev_canonical_overlap",
                "train_test_canonical_overlap",
                "dev_test_canonical_overlap",
            )
        ):
            raise ValueError("processed train/dev/test 存在 canonical overlap。")
    atomic_write_json(output_json, audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True))
    return audit


def sequences_to_one_hot(sequences: Sequence[str]) -> np.ndarray:
    if not sequences:
        raise ValueError("不能对空序列集合编码。")
    length = len(sequences[0])
    output = np.zeros((len(sequences), 4, length), dtype=np.float32)
    for row, sequence in enumerate(tqdm(sequences, desc="one-hot 编码", unit="seq", leave=False)):
        if len(sequence) != length:
            raise ValueError("one-hot 输入序列长度不一致。")
        for position, base in enumerate(sequence):
            output[row, DNA_TO_INDEX[base], position] = 1.0
    return output


class ResidualBlock(nn.Module):
    """A compact same-length 1-D ResNet block."""

    def __init__(self, channels: int, *, critic: bool) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.activation = nn.LeakyReLU(0.2, inplace=True) if critic else nn.ReLU(inplace=True)
        self.scale = 1.0 / math.sqrt(2.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.conv1(inputs))
        hidden = self.conv2(hidden)
        return (inputs + hidden) * self.scale


class Generator(nn.Module):
    def __init__(self, sequence_length: int, latent_dim: int, hidden_channels: int, blocks: int) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.blocks = blocks
        self.projection = nn.Linear(latent_dim, hidden_channels * sequence_length)
        self.residual_blocks = nn.ModuleList(
            [ResidualBlock(hidden_channels, critic=False) for _ in range(blocks)]
        )
        self.output = nn.Conv1d(hidden_channels, 4, kernel_size=5, padding=2)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(noise).view(
            noise.shape[0], self.hidden_channels, self.sequence_length
        )
        for block in self.residual_blocks:
            hidden = block(hidden)
        logits = self.output(F.relu(hidden))
        return torch.softmax(logits, dim=1)


class Critic(nn.Module):
    def __init__(self, sequence_length: int, hidden_channels: int, blocks: int) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_channels = hidden_channels
        self.blocks = blocks
        self.input = nn.Conv1d(4, hidden_channels, kernel_size=5, padding=2)
        self.residual_blocks = nn.ModuleList(
            [ResidualBlock(hidden_channels, critic=True) for _ in range(blocks)]
        )
        self.output = nn.Linear(hidden_channels, 1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        hidden = F.leaky_relu(self.input(sequence), negative_slope=0.2)
        for block in self.residual_blocks:
            hidden = block(hidden)
        pooled = hidden.mean(dim=-1)
        return self.output(pooled).view(-1)


def gradient_penalty(
    critic: Critic,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> torch.Tensor:
    batch_size = real.shape[0]
    alpha = torch.rand(batch_size, 1, 1, device=real.device)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolated)
    gradients = torch.autograd.grad(
        outputs=scores.sum(),
        inputs=interpolated,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    flattened = gradients.reshape(batch_size, -1)
    return (flattened.norm(2, dim=1) - 1.0).pow(2).mean()


def save_training_state(
    path: Path,
    generator: Generator,
    critic: Critic,
    generator_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    history: list[dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "generator_state": {key: value.detach().cpu() for key, value in generator.state_dict().items()},
        "critic_state": {key: value.detach().cpu() for key, value in critic.state_dict().items()},
        "generator_optimizer": generator_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict(),
        "epoch": int(epoch),
        "config": config,
        "history": history,
    }
    torch.save(state, path)


def train_one_label(
    *,
    sequences: Sequence[str],
    label: int,
    output_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    latent_dim: int,
    hidden_channels: int,
    residual_blocks: int,
    learning_rate: float,
    beta1: float,
    beta2: float,
    adam_eps: float,
    gradient_penalty_weight: float,
    critic_steps: int,
    gradient_clip_norm: float,
    seed: int,
    save_every: int,
    resume: bool,
) -> dict[str, Any]:
    set_seed(seed)
    sequence_length = len(sequences[0])
    encoded = sequences_to_one_hot(sequences)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(encoded)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
    )
    generator = Generator(sequence_length, latent_dim, hidden_channels, residual_blocks).to(device)
    critic = Critic(sequence_length, hidden_channels, residual_blocks).to(device)
    generator_optimizer = torch.optim.AdamW(
        generator.parameters(),
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=adam_eps,
        weight_decay=0.0,
    )
    critic_optimizer = torch.optim.AdamW(
        critic.parameters(),
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=adam_eps,
        weight_decay=0.0,
    )
    config = {
        "label": int(label),
        "sequence_length": int(sequence_length),
        "latent_dim": int(latent_dim),
        "hidden_channels": int(hidden_channels),
        "residual_blocks": int(residual_blocks),
        "kernel_size": 5,
        "padding": 2,
        "gradient_penalty_lambda": float(gradient_penalty_weight),
        "critic_steps": int(critic_steps),
        "gradient_clip_norm": float(gradient_clip_norm),
        "optimizer": "AdamW",
        "learning_rate": float(learning_rate),
        "betas": [float(beta1), float(beta2)],
        "adam_eps": float(adam_eps),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "train_rows": int(len(sequences)),
        "seed": int(seed),
        "device": str(device),
    }
    last_path = output_dir / f"wgan_label{label}_last.pt"
    start_epoch = 0
    history: list[dict[str, float]] = []
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location="cpu")
        generator.load_state_dict(checkpoint["generator_state"])
        critic.load_state_dict(checkpoint["critic_state"])
        generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        history = list(checkpoint.get("history", []))
        generator.to(device)
        critic.to(device)
        print(f"恢复 WGAN label={label}，从 epoch={start_epoch + 1} 继续。", flush=True)

    progress = tqdm(
        range(start_epoch, epochs),
        desc=f"WGAN-GP label={label}",
        unit="epoch",
    )
    for epoch in progress:
        generator.train()
        critic.train()
        loader_iter = iter(loader)
        critic_losses: list[float] = []
        generator_losses: list[float] = []
        penalties: list[float] = []
        steps = max(1, math.ceil(len(sequences) / batch_size))
        for _ in range(steps):
            real_batch = next(loader_iter, None)
            if real_batch is None:
                loader_iter = iter(loader)
                real_batch = next(loader_iter)
            real = real_batch[0].to(device, non_blocking=False)
            for _critic_step in range(critic_steps):
                if _critic_step > 0:
                    real_batch = next(loader_iter, None)
                    if real_batch is None:
                        loader_iter = iter(loader)
                        real_batch = next(loader_iter)
                    real = real_batch[0].to(device, non_blocking=False)
                noise = torch.randn(real.shape[0], latent_dim, device=device)
                with torch.no_grad():
                    fake = generator(noise)
                real_score = critic(real)
                fake_score = critic(fake)
                penalty = gradient_penalty(critic, real, fake)
                critic_loss = fake_score.mean() - real_score.mean() + gradient_penalty_weight * penalty
                critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                if gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), gradient_clip_norm)
                critic_optimizer.step()
                critic_losses.append(float(critic_loss.detach().cpu()))
                penalties.append(float(penalty.detach().cpu()))

            noise = torch.randn(real.shape[0], latent_dim, device=device)
            fake = generator(noise)
            generator_loss = -critic(fake).mean()
            generator_optimizer.zero_grad(set_to_none=True)
            generator_loss.backward()
            if gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(generator.parameters(), gradient_clip_norm)
            generator_optimizer.step()
            generator_losses.append(float(generator_loss.detach().cpu()))

        record = {
            "epoch": float(epoch + 1),
            "critic_loss": float(np.mean(critic_losses)),
            "generator_loss": float(np.mean(generator_losses)),
            "gradient_penalty": float(np.mean(penalties)),
        }
        history.append(record)
        progress.set_postfix(
            critic=f"{record['critic_loss']:.3f}",
            generator=f"{record['generator_loss']:.3f}",
            gp=f"{record['gradient_penalty']:.3f}",
        )
        if (epoch + 1) % save_every == 0 or epoch + 1 == epochs:
            save_training_state(
                last_path,
                generator,
                critic,
                generator_optimizer,
                critic_optimizer,
                epoch,
                config,
                history,
            )
    final_path = output_dir / f"wgan_label{label}.pt"
    save_training_state(
        final_path,
        generator,
        critic,
        generator_optimizer,
        critic_optimizer,
        max(0, epochs - 1),
        config,
        history,
    )
    return {
        "label": int(label),
        "checkpoint": str(final_path),
        "last_checkpoint": str(last_path),
        "history": history,
        "config": config,
    }


@torch.no_grad()
def generate_sequences(
    checkpoint_path: Path,
    count: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    sampling_mode: str = "categorical",
    expected_label: int | None = None,
    expected_sequence_length: int | None = None,
) -> list[str]:
    if sampling_mode not in {"categorical", "argmax"}:
        raise ValueError(f"不支持的 sampling_mode={sampling_mode!r}。")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    if expected_label is not None and int(config.get("label", -1)) != expected_label:
        raise ValueError(
            f"checkpoint label 不匹配：expected={expected_label}, "
            f"observed={config.get('label')}，文件={checkpoint_path}"
        )
    if (
        expected_sequence_length is not None
        and int(config.get("sequence_length", -1)) != expected_sequence_length
    ):
        raise ValueError(
            f"checkpoint 序列长度不匹配：expected={expected_sequence_length}, "
            f"observed={config.get('sequence_length')}，文件={checkpoint_path}"
        )
    generator = Generator(
        int(config["sequence_length"]),
        int(config["latent_dim"]),
        int(config["hidden_channels"]),
        int(config["residual_blocks"]),
    )
    generator.load_state_dict(checkpoint["generator_state"])
    generator.to(device)
    generator.eval()
    set_seed(seed)
    sequences: list[str] = []
    progress = tqdm(
        range(0, count, batch_size),
        desc=f"生成 label={config['label']}",
        unit="batch",
    )
    for start in progress:
        current = min(batch_size, count - start)
        noise = torch.randn(current, int(config["latent_dim"]), device=device)
        probabilities = generator(noise)
        if sampling_mode == "categorical":
            # 将每个位点的 [A,C,G,T] 概率作为 categorical 分布采样，
            # 避免 argmax 将很小的概率差异放大成单一碱基序列。
            flat_probabilities = probabilities.transpose(1, 2).reshape(-1, 4)
            indices = torch.multinomial(flat_probabilities, num_samples=1).view(
                current, int(config["sequence_length"])
            )
        else:
            indices = probabilities.argmax(dim=1)
        indices = indices.detach().cpu().numpy()
        sequences.extend("".join(INDEX_TO_DNA[row]) for row in indices)
    return sequences


def remove_duplicates_and_leakage(
    candidates: pd.DataFrame,
    real_train: pd.DataFrame,
    real_valid: pd.DataFrame,
    real_test: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    real_train_exact = set(real_train["sequence"])
    real_valid_exact = set(real_valid["sequence"])
    real_test_exact = set(real_test["sequence"])
    real_train_canonical = {canonical_key(sequence) for sequence in real_train["sequence"]}
    real_valid_canonical = {canonical_key(sequence) for sequence in real_valid["sequence"]}
    real_test_canonical = {canonical_key(sequence) for sequence in real_test["sequence"]}
    seen_canonical: set[str] = set()
    seen_exact: set[str] = set()
    kept: list[dict[str, Any]] = []
    counts = {
        "candidate_rows": int(len(candidates)),
        "dropped_exact_duplicate_within_synthetic": 0,
        "dropped_reverse_complement_duplicate_within_synthetic": 0,
        "dropped_exact_overlap_real_train": 0,
        "dropped_reverse_complement_overlap_real_train": 0,
        "dropped_exact_overlap_real_valid": 0,
        "dropped_reverse_complement_overlap_real_valid": 0,
        "dropped_exact_overlap_real_test": 0,
        "dropped_reverse_complement_overlap_real_test": 0,
    }
    for row in tqdm(candidates.itertuples(index=False), total=len(candidates), desc="去重和防泄漏", unit="seq"):
        sequence = str(row.sequence)
        key = canonical_key(sequence)
        if sequence in real_train_exact:
            counts["dropped_exact_overlap_real_train"] += 1
            continue
        if key in real_train_canonical:
            counts["dropped_reverse_complement_overlap_real_train"] += 1
            continue
        if sequence in real_valid_exact:
            counts["dropped_exact_overlap_real_valid"] += 1
            continue
        if key in real_valid_canonical:
            counts["dropped_reverse_complement_overlap_real_valid"] += 1
            continue
        if sequence in real_test_exact:
            counts["dropped_exact_overlap_real_test"] += 1
            continue
        if key in real_test_canonical:
            counts["dropped_reverse_complement_overlap_real_test"] += 1
            continue
        if key in seen_canonical:
            if sequence in seen_exact:
                counts["dropped_exact_duplicate_within_synthetic"] += 1
            else:
                counts["dropped_reverse_complement_duplicate_within_synthetic"] += 1
            continue
        seen_canonical.add(key)
        seen_exact.add(sequence)
        kept.append({"id": f"wgan_{len(kept):07d}", "sequence": sequence, "label": int(row.label)})
    return pd.DataFrame(kept, columns=["id", "sequence", "label"]), counts


def gc_fraction(sequence: str) -> float:
    return float((sequence.count("G") + sequence.count("C")) / len(sequence))


def sampled_edit_distance(
    synthetic: Sequence[str],
    real: Sequence[str],
    *,
    max_synthetic: int,
    max_real: int,
    seed: int,
) -> dict[str, Any]:
    """Estimate nearest edit distance on a reproducible bounded sample."""
    if not synthetic or not real:
        return {"available": False, "reason": "empty input"}
    rng = np.random.default_rng(seed)
    synthetic_indices = rng.choice(len(synthetic), size=min(max_synthetic, len(synthetic)), replace=False)
    real_indices = rng.choice(len(real), size=min(max_real, len(real)), replace=False)
    synthetic_sample = [synthetic[int(index)] for index in synthetic_indices]
    real_sample = [real[int(index)] for index in real_indices]
    try:
        from rapidfuzz.distance import Levenshtein

        distance_fn = Levenshtein.distance
        method = "rapidfuzz_levenshtein"
    except ImportError:
        distance_fn = lambda left, right: sum(a != b for a, b in zip(left, right))
        method = "sampled_hamming_equal_length_fallback"
    nearest: list[int] = []
    for sequence in tqdm(
        synthetic_sample,
        desc=f"edit distance ({method})",
        unit="seq",
        leave=False,
    ):
        nearest.append(min(int(distance_fn(sequence, candidate)) for candidate in real_sample))
    values = np.asarray(nearest, dtype=np.float64)
    return {
        "available": True,
        "method": method,
        "synthetic_sample_rows": int(len(synthetic_sample)),
        "real_reference_sample_rows": int(len(real_sample)),
        "nearest_distance_min": float(values.min()),
        "nearest_distance_mean": float(values.mean()),
        "nearest_distance_median": float(np.median(values)),
        "nearest_distance_p25": float(np.quantile(values, 0.25)),
        "nearest_distance_p75": float(np.quantile(values, 0.75)),
    }


def quality_report(
    synthetic_path: Path,
    real_train_path: Path,
    real_valid_path: Path,
    real_test_path: Path,
    output_json: Path,
    *,
    seed: int,
    max_edit_synthetic: int,
    max_edit_real: int,
) -> dict[str, Any]:
    synthetic = read_frame(synthetic_path)
    real_train = read_frame(real_train_path)
    real_valid = read_frame(real_valid_path)
    real_test = read_frame(real_test_path)
    sequence_length = validate_frame(real_train, "quality real train")
    validate_frame(real_valid, "quality real valid", expected_length=sequence_length)
    validate_frame(real_test, "quality real test", expected_length=sequence_length)
    validate_frame(synthetic, "quality synthetic", expected_length=sequence_length)
    synthetic_exact = set(synthetic["sequence"])
    synthetic_canonical = {canonical_key(sequence) for sequence in synthetic["sequence"]}
    real_train_exact = set(real_train["sequence"])
    real_valid_exact = set(real_valid["sequence"])
    real_test_exact = set(real_test["sequence"])
    real_train_canonical = {canonical_key(sequence) for sequence in real_train["sequence"]}
    real_valid_canonical = {canonical_key(sequence) for sequence in real_valid["sequence"]}
    real_test_canonical = {canonical_key(sequence) for sequence in real_test["sequence"]}
    gc_real = real_train["sequence"].map(gc_fraction)
    gc_synthetic = synthetic["sequence"].map(gc_fraction)
    report: dict[str, Any] = {
        "synthetic_file": str(synthetic_path.resolve()),
        "synthetic_sha256": sha256_file(synthetic_path),
        "rows": int(len(synthetic)),
        "label_counts": {
            str(int(label)): int(count)
            for label, count in synthetic["label"].value_counts().sort_index().items()
        },
        "sequence_length": {
            "min": int(synthetic["sequence"].str.len().min()),
            "max": int(synthetic["sequence"].str.len().max()),
            "unique_values": sorted(int(value) for value in synthetic["sequence"].str.len().unique()),
        },
        "bad_acgt_rows": int((~synthetic["sequence"].str.fullmatch(r"[ACGT]+")).sum()),
        "unique_ratio_exact": float(len(synthetic_exact) / max(1, len(synthetic))),
        "unique_ratio_canonical": float(len(synthetic_canonical) / max(1, len(synthetic))),
        "overlap_with_real_train_exact": int(len(synthetic_exact & real_train_exact)),
        "overlap_with_real_train_canonical": int(len(synthetic_canonical & real_train_canonical)),
        "overlap_with_real_valid_exact": int(len(synthetic_exact & real_valid_exact)),
        "overlap_with_real_valid_canonical": int(len(synthetic_canonical & real_valid_canonical)),
        "overlap_with_real_test_exact": int(len(synthetic_exact & real_test_exact)),
        "overlap_with_real_test_canonical": int(len(synthetic_canonical & real_test_canonical)),
        "gc_content": {
            "real_train_mean": float(gc_real.mean()),
            "real_train_std": float(gc_real.std(ddof=1)),
            "synthetic_mean": float(gc_synthetic.mean()),
            "synthetic_std": float(gc_synthetic.std(ddof=1)),
            "synthetic_p05": float(gc_synthetic.quantile(0.05)),
            "synthetic_p50": float(gc_synthetic.quantile(0.50)),
            "synthetic_p95": float(gc_synthetic.quantile(0.95)),
        },
        "per_label": {},
        "edit_distance": sampled_edit_distance(
            synthetic["sequence"].tolist(),
            real_train["sequence"].tolist(),
            max_synthetic=max_edit_synthetic,
            max_real=max_edit_real,
            seed=seed,
        ),
    }
    for label in sorted(int(value) for value in synthetic["label"].unique()):
        syn_label = synthetic.loc[synthetic["label"].eq(label), "sequence"]
        real_label = real_train.loc[real_train["label"].eq(label), "sequence"]
        report["per_label"][str(label)] = {
            "synthetic_rows": int(len(syn_label)),
            "real_train_rows": int(len(real_label)),
            "synthetic_gc_mean": float(syn_label.map(gc_fraction).mean()),
            "real_train_gc_mean": float(real_label.map(gc_fraction).mean()),
            "synthetic_unique_ratio_exact": float(syn_label.nunique() / max(1, len(syn_label))),
        }
    atomic_write_json(output_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return report


def build_augmented_dataset(
    *,
    real_train_path: Path,
    real_dev_path: Path,
    real_test_path: Path,
    synthetic_path: Path,
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"输出目录非空，拒绝覆盖：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    real_train = read_frame(real_train_path)
    real_dev = read_frame(real_dev_path)
    real_test = read_frame(real_test_path)
    synthetic = read_frame(synthetic_path)
    length = validate_frame(real_train, "build real train")
    validate_frame(real_dev, "build real dev", expected_length=length)
    validate_frame(real_test, "build real test", expected_length=length)
    validate_frame(synthetic, "build synthetic", expected_length=length)
    real_train_keys = {canonical_key(sequence) for sequence in real_train["sequence"]}
    real_dev_keys = {canonical_key(sequence) for sequence in real_dev["sequence"]}
    real_test_keys = {canonical_key(sequence) for sequence in real_test["sequence"]}
    synthetic_keys = [canonical_key(sequence) for sequence in synthetic["sequence"]]
    if len(synthetic_keys) != len(set(synthetic_keys)):
        raise ValueError("synthetic 仍包含 exact/reverse-complement 重复。")
    synthetic_key_set = set(synthetic_keys)
    if (
        real_train_keys & synthetic_key_set
        or real_dev_keys & synthetic_key_set
        or real_test_keys & synthetic_key_set
    ):
        raise ValueError("synthetic 与真实 train/dev/test 存在 canonical overlap。")
    for frame, name in (
        (real_train, "train.csv"),
        (real_dev, "dev.csv"),
        (real_test, "test.csv"),
    ):
        frame[["sequence", "label"]].to_csv(output_dir / name, index=False)
    real_dev[["sequence", "label"]].to_csv(output_dir / "valid.csv", index=False)
    real_train[["sequence", "label"]].to_csv(output_dir / "real_kfold_pool.csv", index=False)
    synthetic[["sequence", "label"]].to_csv(output_dir / "synthetic_train.csv", index=False)
    combined = pd.concat(
        [
            real_train[["sequence", "label"]].assign(source="real_train"),
            synthetic[["sequence", "label"]].assign(source="wgan_synthetic"),
        ],
        ignore_index=True,
    )
    combined.to_csv(output_dir / "combined_train.csv", index=False)
    summary = {
        "format": "WGAN-GP label-specific synthetic + DNABERT-2 4-fold CSV",
        "source": {
            "real_train": str(real_train_path.resolve()),
            "real_dev": str(real_dev_path.resolve()),
            "real_test": str(real_test_path.resolve()),
            "synthetic": str(synthetic_path.resolve()),
        },
        "splits": {
            "train": {"file": "train.csv", "rows": int(len(real_train))},
            "dev": {"file": "dev.csv", "rows": int(len(real_dev))},
            "valid": {"file": "valid.csv", "rows": int(len(real_dev))},
            "test": {"file": "test.csv", "rows": int(len(real_test))},
            "real_kfold_pool": {"file": "real_kfold_pool.csv", "rows": int(len(real_train))},
            "synthetic_train": {"file": "synthetic_train.csv", "rows": int(len(synthetic))},
            "combined_train": {"file": "combined_train.csv", "rows": int(len(combined))},
        },
        "sequence_length_bp": int(length),
        "labels": {
            "real_train": {
                str(int(label)): int(count)
                for label, count in real_train["label"].value_counts().sort_index().items()
            },
            "synthetic_train": {
                str(int(label)): int(count)
                for label, count in synthetic["label"].value_counts().sort_index().items()
            },
        },
        "integrity": {
            "kfold_pool_only_real_nt": True,
            "synthetic_only_in_fold_train": True,
            "validation_and_test_only_real_nt": True,
            "synthetic_not_in_real_train_or_test": True,
            "synthetic_not_in_real_dev": True,
            "synthetic_unique_exact_and_reverse_complement": True,
            "synthetic_balanced_binary_labels": (
                set(int(value) for value in synthetic["label"].unique()) == {0, 1}
            ),
        },
        "sha256": {
            name: sha256_file(output_dir / name)
            for name in (
                "train.csv",
                "dev.csv",
                "valid.csv",
                "test.csv",
                "real_kfold_pool.csv",
                "synthetic_train.csv",
                "combined_train.csv",
            )
        },
    }
    atomic_write_json(output_dir / "conversion_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="检查 raw train/test 和 processed train/dev/test。")
    inspect_parser.add_argument("--raw-task-dir", type=Path, required=True)
    inspect_parser.add_argument("--processed-task-dir", type=Path)
    inspect_parser.add_argument("--output-json", type=Path, required=True)

    train_parser = subparsers.add_parser("train", help="按 label 训练 WGAN-GP。")
    train_parser.add_argument("--train-file", type=Path, required=True)
    train_parser.add_argument("--output-dir", type=Path, required=True)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--labels", default="0,1")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--latent-dim", type=int, default=128)
    train_parser.add_argument("--hidden-channels", type=int, default=32)
    train_parser.add_argument("--residual-blocks", type=int, default=5)
    train_parser.add_argument("--learning-rate", type=float, default=0.01)
    train_parser.add_argument("--beta1", type=float, default=0.9)
    train_parser.add_argument("--beta2", type=float, default=0.99)
    train_parser.add_argument(
        "--adam-eps",
        type=float,
        default=1e-8,
        help="AdamW epsilon；高学习率 formal 运行可显式设为 0.01。",
    )
    train_parser.add_argument("--gradient-penalty-lambda", type=float, default=10.0)
    train_parser.add_argument("--critic-steps", type=int, default=5)
    train_parser.add_argument(
        "--gradient-clip-norm",
        type=float,
        default=1.0,
        help="WGAN-GP 高 lr 下的数值稳定保护；0 表示关闭。",
    )
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--save-every", type=int, default=1)
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--max-samples-per-label", type=int)
    train_parser.add_argument("--summary-name", default="wgan_training_summary.json")

    generate_parser = subparsers.add_parser("generate", help="生成、去重并输出 synthetic_train.csv。")
    generate_parser.add_argument("--train-file", type=Path, required=True)
    generate_parser.add_argument("--valid-file", type=Path, required=True)
    generate_parser.add_argument("--test-file", type=Path, required=True)
    generate_parser.add_argument("--checkpoint-dir", type=Path, required=True)
    generate_parser.add_argument("--output-dir", type=Path, required=True)
    generate_parser.add_argument("--device", default="cuda")
    generate_parser.add_argument("--target-count", type=int)
    generate_parser.add_argument("--batch-size", type=int, default=256)
    generate_parser.add_argument("--oversample-factor", type=int, default=2)
    generate_parser.add_argument("--max-rounds", type=int, default=5)
    generate_parser.add_argument(
        "--sampling-mode",
        choices=("categorical", "argmax"),
        default="categorical",
        help="从生成器位点概率采样，或使用逐位 argmax；默认 categorical。",
    )
    generate_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    quality_parser = subparsers.add_parser("quality", help="计算 synthetic 数据质量和 novelty。")
    quality_parser.add_argument("--synthetic-file", type=Path, required=True)
    quality_parser.add_argument("--real-train-file", type=Path, required=True)
    quality_parser.add_argument("--real-valid-file", type=Path, required=True)
    quality_parser.add_argument("--real-test-file", type=Path, required=True)
    quality_parser.add_argument("--output-json", type=Path, required=True)
    quality_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    quality_parser.add_argument("--max-edit-synthetic", type=int, default=1000)
    quality_parser.add_argument("--max-edit-real", type=int, default=1000)

    build_parser_ = subparsers.add_parser("build", help="构建 real+synthetic 下游数据目录。")
    build_parser_.add_argument("--real-train-file", type=Path, required=True)
    build_parser_.add_argument("--real-dev-file", type=Path, required=True)
    build_parser_.add_argument("--real-test-file", type=Path, required=True)
    build_parser_.add_argument("--synthetic-file", type=Path, required=True)
    build_parser_.add_argument("--output-dir", type=Path, required=True)
    build_parser_.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "inspect":
        audit_data(args.raw_task_dir, args.processed_task_dir, args.output_json)
        return
    if args.command == "train":
        if args.epochs < 1 or args.batch_size < 1 or args.critic_steps < 1:
            raise ValueError("epochs/batch-size/critic-steps 必须为正数。")
        if args.gradient_clip_norm < 0:
            raise ValueError("gradient-clip-norm 不能为负数。")
        if args.adam_eps <= 0:
            raise ValueError("adam-eps 必须为正数。")
        train_frame = read_frame(args.train_file)
        sequence_length = validate_frame(train_frame, "WGAN train input")
        del sequence_length
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("请求 CUDA，但当前容器不可见 CUDA/PPU 设备。")
        labels = [int(value.strip()) for value in args.labels.split(",") if value.strip()]
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        summaries = []
        for label in labels:
            label_sequences = train_frame.loc[train_frame["label"].eq(label), "sequence"].tolist()
            if args.max_samples_per_label is not None:
                label_sequences = label_sequences[: args.max_samples_per_label]
            if len(label_sequences) < 2:
                raise ValueError(f"label={label} 的 WGAN 训练样本不足。")
            summaries.append(
                train_one_label(
                    sequences=label_sequences,
                    label=label,
                    output_dir=output_dir,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    latent_dim=args.latent_dim,
                    hidden_channels=args.hidden_channels,
                    residual_blocks=args.residual_blocks,
                    learning_rate=args.learning_rate,
                    beta1=args.beta1,
                    beta2=args.beta2,
                    adam_eps=args.adam_eps,
                    gradient_penalty_weight=args.gradient_penalty_lambda,
                    critic_steps=args.critic_steps,
                    gradient_clip_norm=args.gradient_clip_norm,
                    seed=args.seed + label,
                    save_every=max(1, args.save_every),
                    resume=args.resume,
                )
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
        atomic_write_json(output_dir / args.summary_name, {"labels": summaries})
        return
    if args.command == "generate":
        train_frame = read_frame(args.train_file)
        valid_frame = read_frame(args.valid_file)
        test_frame = read_frame(args.test_file)
        sequence_length = validate_frame(train_frame, "generate train")
        validate_frame(valid_frame, "generate valid", expected_length=sequence_length)
        validate_frame(test_frame, "generate test", expected_length=sequence_length)
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("请求 CUDA，但当前容器不可见 CUDA/PPU 设备。")
        candidate_parts: list[pd.DataFrame] = []
        labels = sorted(int(value) for value in train_frame["label"].unique())
        if args.oversample_factor < 1 or args.max_rounds < 1:
            raise ValueError("oversample-factor 和 max-rounds 必须为正数。")
        target_counts: dict[int, int] = {}
        for label in labels:
            target_counts[label] = (
                int(args.target_count)
                if args.target_count is not None
                else int(train_frame["label"].eq(label).sum())
            )
            if target_counts[label] < 1:
                raise ValueError(f"label={label} 的 target-count 必须为正数。")

        filtered = pd.DataFrame(columns=["id", "sequence", "label"])
        filter_counts: dict[str, int] = {}
        rounds_used = 0
        for label in labels:
            checkpoint_path = args.checkpoint_dir / f"wgan_label{label}.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"缺少 WGAN checkpoint：{checkpoint_path}")
        for round_index in range(args.max_rounds):
            rounds_used = round_index + 1
            current_counts = {
                label: int(filtered["label"].eq(label).sum())
                for label in labels
            }
            for label in labels:
                if current_counts[label] >= target_counts[label]:
                    continue
                requested = max(
                    target_counts[label],
                    target_counts[label] * args.oversample_factor,
                )
                sequences = generate_sequences(
                    args.checkpoint_dir / f"wgan_label{label}.pt",
                    requested,
                    args.batch_size,
                    device,
                    args.seed + label + round_index * 100_003,
                    sampling_mode=args.sampling_mode,
                    expected_label=label,
                    expected_sequence_length=sequence_length,
                )
                candidate_parts.append(
                    pd.DataFrame({"sequence": sequences, "label": label})
                )
            candidates = pd.concat(candidate_parts, ignore_index=True)
            filtered, filter_counts = remove_duplicates_and_leakage(
                candidates, train_frame, valid_frame, test_frame
            )
            if all(
                int(filtered["label"].eq(label).sum()) >= target_counts[label]
                for label in labels
            ):
                break
        final_counts = {
            label: int(filtered["label"].eq(label).sum()) for label in labels
        }
        missing = {
            str(label): target_counts[label] - final_counts[label]
            for label in labels
            if final_counts[label] < target_counts[label]
        }
        if missing:
            raise RuntimeError(
                "去重/防泄漏后无法达到目标 synthetic 数量；"
                f"missing={missing}, max_rounds={args.max_rounds}。"
            )
        filtered = pd.concat(
            [filtered.loc[filtered["label"].eq(label)].head(target_counts[label]) for label in labels],
            ignore_index=True,
        )
        filtered.to_csv(output_dir / "synthetic_train.csv", index=False)
        generation_summary = {
            "train_input": str(args.train_file.resolve()),
            "valid_excluded_from_generation": str(args.valid_file.resolve()),
            "test_excluded_from_generation": str(args.test_file.resolve()),
            "checkpoints": [str(args.checkpoint_dir / f"wgan_label{label}.pt") for label in labels],
            "target_count_per_label": {
                str(label): int(target_counts[label]) for label in labels
            },
            "candidate_rows": int(sum(len(part) for part in candidate_parts)),
            "generation_rounds": int(rounds_used),
            "sampling_mode": args.sampling_mode,
            "synthetic_rows_after_filter": int(len(filtered)),
            "synthetic_label_counts": {
                str(int(label)): int(count)
                for label, count in filtered["label"].value_counts().sort_index().items()
            },
            "filter_counts": filter_counts,
            "seed": int(args.seed),
        }
        atomic_write_json(output_dir / "generation_summary.json", generation_summary)
        print(json.dumps(generation_summary, indent=2, ensure_ascii=False, sort_keys=True))
        return
    if args.command == "quality":
        quality_report(
            args.synthetic_file,
            args.real_train_file,
            args.real_valid_file,
            args.real_test_file,
            args.output_json,
            seed=args.seed,
            max_edit_synthetic=args.max_edit_synthetic,
            max_edit_real=args.max_edit_real,
        )
        return
    if args.command == "build":
        build_augmented_dataset(
            real_train_path=args.real_train_file,
            real_dev_path=args.real_dev_file,
            real_test_path=args.real_test_file,
            synthetic_path=args.synthetic_file,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        return
    raise AssertionError(f"未知命令：{args.command}")


if __name__ == "__main__":
    main()
