#!/usr/bin/env python
"""Train a DNA-Diffusion-style conditional model and sample H2AFZ with DDIM.

The implementation is intentionally self-contained so that the experiment does
not depend on a mutable third-party checkout.  It follows the paper/framework
protocol used for this experiment: ACGT one-hot inputs mapped to ``[-1, 1]``,
label-conditioned U-Net with ResNet blocks and attention, classifier-free
conditioning, Huber noise loss, AdamW, EMA, and DDIM sampling.  The original
DNA-Diffusion U-Net has a hard-coded width of 200; this version keeps the same
topology while making the final conditioning path work for 1,000 bp H2AFZ.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel.distributed as distributed_parallel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from tqdm.auto import tqdm


DNA_ALPHABET = "ACGT"
DNA_TO_INDEX = np.full(256, -1, dtype=np.int8)
for _index, _base in enumerate(DNA_ALPHABET):
    DNA_TO_INDEX[ord(_base)] = _index
    DNA_TO_INDEX[ord(_base.lower())] = _index
DNA_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def canonical_key(sequence: str) -> str:
    reverse_complement = sequence.translate(DNA_COMPLEMENT)[::-1]
    return min(sequence, reverse_complement)


def canonical_sequence_sha256(sequences: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for key in sorted(canonical_key(sequence) for sequence in sequences):
        digest.update(key.encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                "LOCAL_RANK is outside the visible device range: "
                f"local_rank={local_rank}, device_count={torch.cuda.device_count()}"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        if world_size > 1:
            raise RuntimeError("Multi-process diffusion training requires CUDA/PPU")
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, rank: int = 0) -> None:
    effective_seed = int(seed) + int(rank)
    os.environ.setdefault("PYTHONHASHSEED", str(effective_seed))
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective_seed)


def validate_frame(frame: pd.DataFrame, source: Path, expected_length: int = 1000) -> pd.DataFrame:
    required = {"sequence", "label"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source} 缺少列: {missing}")
    frame = frame.loc[:, ["sequence", "label"]].copy()
    frame["sequence"] = frame["sequence"].astype(str).str.upper().str.strip()
    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype(np.int64)
    if frame.empty:
        raise ValueError(f"{source} 为空")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{source} 的 label 必须是 0/1")
    lengths = sorted(frame["sequence"].str.len().unique().tolist())
    if lengths != [expected_length]:
        raise ValueError(
            f"{source} 的序列长度必须为 {expected_length}，实际出现 {lengths}"
        )
    bad_rows = frame["sequence"].map(lambda sequence: bool(set(sequence) - set(DNA_ALPHABET)))
    if bool(bad_rows.any()):
        raise ValueError(f"{source} 含非 A/C/G/T 序列")
    return frame.reset_index(drop=True)


def select_rows(frame: pd.DataFrame, max_rows: Optional[int], seed: int) -> pd.DataFrame:
    if max_rows is None or max_rows >= len(frame):
        return frame.reset_index(drop=True)
    if max_rows < 2:
        raise ValueError("--max-train-rows 至少为 2")
    rng = np.random.RandomState(seed)
    selected: List[int] = []
    labels = frame["label"].to_numpy()
    per_label = max_rows // 2
    for label in (0, 1):
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < per_label:
            raise ValueError(f"label={label} 的样本不足以构造 smoke 子集")
        selected.extend(rng.choice(candidates, size=per_label, replace=False).tolist())
    if max_rows % 2:
        candidates = np.flatnonzero(labels == 0)
        selected.append(int(rng.choice(candidates, size=1)[0]))
    selected.sort()
    return frame.iloc[selected].reset_index(drop=True)


def load_train_frame(raw_root: Path, max_rows: Optional[int], seed: int) -> Tuple[pd.DataFrame, Path]:
    source = raw_root / "H2AFZ" / "train.parquet"
    if not source.is_file():
        raise FileNotFoundError(f"找不到 H2AFZ train parquet: {source}")
    frame = validate_frame(pd.read_parquet(source), source)
    return select_rows(frame, max_rows, seed), source


def load_test_frame(raw_root: Path) -> Tuple[pd.DataFrame, Path]:
    source = raw_root / "H2AFZ" / "test.parquet"
    if not source.is_file():
        raise FileNotFoundError(f"找不到 H2AFZ test parquet: {source}")
    return validate_frame(pd.read_parquet(source), source), source


def stratified_group_split(
    frame: pd.DataFrame,
    validation_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Create a deterministic validation split without sequence/RC leakage."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("--validation-fraction 必须在 (0, 1) 范围内")
    indices = np.arange(len(frame), dtype=np.int64)
    labels = frame["label"].to_numpy()
    groups = frame["sequence"].map(canonical_key).to_numpy()
    unique_group_count = len(set(groups.tolist()))
    if unique_group_count < 2:
        raise ValueError("生成器 train/validation 至少需要 2 个 canonical sequence group")
    requested_splits = max(2, int(round(1.0 / validation_fraction)))
    n_splits = min(requested_splits, unique_group_count)
    try:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )
        candidates = list(splitter.split(indices, labels, groups))
        rule = (
            f"StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, "
            f"random_state={seed}), group=sequence_or_reverse_complement"
        )
    except (ImportError, TypeError, ValueError):
        from sklearn.model_selection import GroupShuffleSplit

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=seed,
        )
        candidates = list(splitter.split(indices, labels, groups))
        rule = (
            f"GroupShuffleSplit(test_size={validation_fraction}, "
            f"random_state={seed}), group=sequence_or_reverse_complement"
        )
    target_validation_rows = max(1, int(round(len(frame) * validation_fraction)))
    train_indices, validation_indices = min(
        candidates,
        key=lambda split: abs(len(split[1]) - target_validation_rows),
    )
    train_indices = np.asarray(sorted(train_indices), dtype=np.int64)
    validation_indices = np.asarray(sorted(validation_indices), dtype=np.int64)
    if len(train_indices) == 0 or len(validation_indices) == 0:
        raise ValueError("生成器 train/validation 划分产生空集合")
    train_groups = set(groups[train_indices].tolist())
    validation_groups = set(groups[validation_indices].tolist())
    overlap = len(train_groups & validation_groups)
    if overlap:
        raise ValueError(f"生成器 train/validation canonical group overlap={overlap}")
    return train_indices, validation_indices, rule


def select_generator_fold(
    frame: pd.DataFrame,
    fold_id: Optional[int],
    total_folds: int,
    seed: int,
) -> Tuple[pd.DataFrame, str]:
    """Select the real-train side of one deterministic classifier fold."""

    if fold_id is None:
        return frame.reset_index(drop=True), "all_real_train"
    if total_folds < 2:
        raise ValueError("--generator-total-folds 必须至少为 2")
    if fold_id not in range(total_folds):
        raise ValueError(
            f"--generator-fold-id 必须在 [0, {total_folds - 1}]，实际 {fold_id}"
        )
    indices = np.arange(len(frame), dtype=np.int64)
    labels = frame["label"].to_numpy()
    groups = frame["sequence"].map(canonical_key).to_numpy()
    try:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(
            n_splits=total_folds,
            shuffle=True,
            random_state=seed,
        )
        splits = list(splitter.split(indices, labels, groups))
        rule = (
            f"StratifiedGroupKFold(n_splits={total_folds}, shuffle=True, "
            f"random_state={seed}), group=sequence_or_reverse_complement"
        )
    except (ImportError, TypeError):
        from sklearn.model_selection import KFold

        splitter = KFold(n_splits=total_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(indices))
        rule = f"KFold(n_splits={total_folds}, shuffle=True, random_state={seed})"
    train_indices, validation_indices = splits[fold_id]
    train_groups = set(groups[np.asarray(train_indices, dtype=np.int64)].tolist())
    validation_groups = set(groups[np.asarray(validation_indices, dtype=np.int64)].tolist())
    overlap = len(train_groups & validation_groups)
    if overlap:
        raise ValueError(
            f"generator fold={fold_id + 1} real train/validation group overlap={overlap}"
        )
    return frame.iloc[np.asarray(train_indices, dtype=np.int64)].reset_index(drop=True), rule


def encode_batch(sequences: Sequence[str]) -> torch.Tensor:
    if not sequences:
        raise ValueError("不能编码空 batch")
    length = len(sequences[0])
    joined = "".join(sequences).encode("ascii")
    codes = np.frombuffer(joined, dtype=np.uint8).reshape(len(sequences), length)
    indices = DNA_TO_INDEX[codes]
    if np.any(indices < 0):
        raise ValueError("batch 中含非 A/C/G/T 字符")
    one_hot = np.zeros((len(sequences), 4, length), dtype=np.float32)
    rows = np.arange(len(sequences))[:, None]
    columns = np.arange(length)[None, :]
    one_hot[rows, indices, columns] = 1.0
    # The paper/framework uses {0, 1} one-hot values remapped to [-1, 1].
    return torch.from_numpy(one_hot[:, None, :, :] * 2.0 - 1.0)


class SequenceDataset(Dataset):
    def __init__(self, sequences: Sequence[str], labels: Sequence[int]):
        if len(sequences) != len(labels):
            raise ValueError("sequence 和 label 数量不一致")
        self.sequences = list(sequences)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> Tuple[str, int]:
        return self.sequences[index], int(self.labels[index])


def diffusion_collate(batch: Sequence[Tuple[str, int]]) -> Dict[str, Any]:
    sequences, labels = zip(*batch)
    return {
        "x": encode_batch(sequences),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


class LearnedSinusoidalPosEmb(nn.Module):
    """The learned Fourier timestep embedding used by DNA-Diffusion."""

    def __init__(self, dim: int):
        super().__init__()
        if dim % 2:
            raise ValueError("learned sinusoidal dimension must be even")
        self.weights = nn.Parameter(torch.randn(dim // 2))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        time = time.float().reshape(-1, 1)
        frequencies = time * self.weights.reshape(1, -1) * (2.0 * math.pi)
        return torch.cat((time, frequencies.sin(), frequencies.cos()), dim=-1)


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        variance = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (variance + eps).rsqrt() * self.g


class Block(nn.Module):
    def __init__(self, channels: int, output_channels: int, groups: int = 4):
        super().__init__()
        if output_channels % groups:
            raise ValueError(f"GroupNorm groups={groups} 不整除 channels={output_channels}")
        self.proj = nn.Conv2d(channels, output_channels, 3, padding=1)
        self.norm = nn.GroupNorm(groups, output_channels)
        self.act = nn.SiLU()

    def forward(
        self,
        x: torch.Tensor,
        scale_shift: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x = self.norm(self.proj(x))
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1.0) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, channels: int, output_channels: int, time_dim: int, groups: int = 4):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, output_channels * 2))
        self.block1 = Block(channels, output_channels, groups=groups)
        self.block2 = Block(output_channels, output_channels, groups=groups)
        self.residual = (
            nn.Conv2d(channels, output_channels, 1)
            if channels != output_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.mlp(time_emb).reshape(x.shape[0], -1, 1, 1).chunk(2, dim=1)
        hidden = self.block1(x, scale_shift=(scale, shift))
        hidden = self.block2(hidden)
        return hidden + self.residual(x)


class LinearAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_channels = heads * dim_head
        self.to_qkv = nn.Conv2d(channels, hidden_channels * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv2d(hidden_channels, channels, 1), LayerNorm2d(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        query, key, value = self.to_qkv(x).chunk(3, dim=1)
        query = query.reshape(batch, self.heads, -1, height * width)
        key = key.reshape(batch, self.heads, -1, height * width)
        value = value.reshape(batch, self.heads, -1, height * width)
        query = query.softmax(dim=-2) * self.scale
        key = key.softmax(dim=-1)
        value = value / float(height * width)
        context = torch.einsum("bhdn,bhen->bhde", key, value)
        output = torch.einsum("bhde,bhdn->bhen", context, query)
        output = output.reshape(batch, -1, height, width)
        return self.to_out(output)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dim_head: int = 32, scale: float = 10.0):
        super().__init__()
        self.scale = scale
        self.heads = heads
        hidden_channels = heads * dim_head
        self.to_qkv = nn.Conv2d(channels, hidden_channels * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        query, key, value = self.to_qkv(x).chunk(3, dim=1)
        query = query.reshape(batch, self.heads, -1, height * width)
        key = key.reshape(batch, self.heads, -1, height * width)
        value = value.reshape(batch, self.heads, -1, height * width)
        query = F.normalize(query, dim=2)
        key = F.normalize(key, dim=2)
        similarity = torch.einsum("b h d i, b h d j -> b h i j", query, key) * self.scale
        weights = similarity.softmax(dim=-1)
        output = torch.einsum("b h i j, b h d j -> b h i d", weights, value)
        output = output.permute(0, 1, 3, 2).reshape(batch, -1, height, width)
        return self.to_out(output)


class DNAUNet(nn.Module):
    """DNA-Diffusion U-Net adapted from fixed width 200 to arbitrary sequence length."""

    def __init__(
        self,
        sequence_length: int,
        dim: int = 200,
        dim_mults: Sequence[int] = (1, 2, 4),
        groups: int = 4,
        learned_sinusoidal_dim: int = 18,
        num_classes: int = 3,
    ):
        super().__init__()
        if sequence_length % 4:
            raise ValueError("当前 U-Net 需要序列长度可被 4 整除")
        self.sequence_length = int(sequence_length)
        self.model_dim = int(dim)
        self.dim_mults = tuple(int(value) for value in dim_mults)
        self.num_classes = int(num_classes)
        self.init_conv = nn.Conv2d(1, dim, 7, padding=3)
        dims = [dim, *(dim * multiplier for multiplier in self.dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            LearnedSinusoidalPosEmb(learned_sinusoidal_dim),
            nn.Linear(learned_sinusoidal_dim + 1, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.label_emb = nn.Embedding(num_classes, time_dim)

        self.downs = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(in_out):
            is_last = index >= len(in_out) - 1
            downsample: nn.Module
            if is_last:
                downsample = nn.Conv2d(dim_in, dim_out, 3, padding=1)
            else:
                downsample = nn.Conv2d(dim_in, dim_out, 4, stride=2, padding=1)
            self.downs.append(
                nn.ModuleList(
                    [
                        ResnetBlock(dim_in, dim_in, time_dim, groups),
                        ResnetBlock(dim_in, dim_in, time_dim, groups),
                        LinearAttention(dim_in),
                        downsample,
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block1 = ResnetBlock(mid_dim, mid_dim, time_dim, groups)
        self.mid_attn = Attention(mid_dim)
        self.mid_block2 = ResnetBlock(mid_dim, mid_dim, time_dim, groups)

        self.ups = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = index >= len(in_out) - 1
            if is_last:
                upsample = nn.Conv2d(dim_out, dim_in, 3, padding=1)
            else:
                # The paper describes transposed convolutions for the up path.
                upsample = nn.ConvTranspose2d(dim_out, dim_in, 4, stride=2, padding=1)
            self.ups.append(
                nn.ModuleList(
                    [
                        ResnetBlock(dim_out + dim_in, dim_out, time_dim, groups),
                        ResnetBlock(dim_out + dim_in, dim_out, time_dim, groups),
                        LinearAttention(dim_out),
                        upsample,
                    ]
                )
            )

        self.final_res_block = ResnetBlock(dim * 2, dim, time_dim, groups)
        self.final_conv = nn.Conv2d(dim, 1, 1)
        # DNA-Diffusion's released U-Net has a 4 x 200 final cross-attention
        # reshape.  A learned width projection preserves this conditioning for
        # H2AFZ's 4 x 1000 representation without truncating the sequence.
        self.final_time_projection = nn.Linear(time_dim, 4 * sequence_length)

    def forward(self, x: torch.Tensor, time: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        x = self.init_conv(x)
        residual = x.clone()
        time_embedding = self.time_mlp(time)
        time_embedding = time_embedding + self.label_emb(classes)
        skip_connections: List[torch.Tensor] = []

        for block1, block2, attention, downsample in self.downs:
            x = block1(x, time_embedding)
            skip_connections.append(x)
            x = block2(x, time_embedding)
            x = x + attention(x)
            skip_connections.append(x)
            x = downsample(x)

        x = self.mid_block1(x, time_embedding)
        x = x + self.mid_attn(x)
        x = self.mid_block2(x, time_embedding)

        for block1, block2, attention, upsample in self.ups:
            skip = skip_connections.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = block1(torch.cat((x, skip), dim=1), time_embedding)
            skip = skip_connections.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = block2(torch.cat((x, skip), dim=1), time_embedding)
            x = x + attention(x)
            x = upsample(x)

        if x.shape[-2:] != residual.shape[-2:]:
            x = F.interpolate(x, size=residual.shape[-2:], mode="nearest")
        x = self.final_res_block(torch.cat((x, residual), dim=1), time_embedding)
        x = self.final_conv(x)
        x = x + self.final_time_projection(time_embedding).reshape(
            x.shape[0], 1, 4, self.sequence_length
        )
        return x


class GaussianDiffusion:
    def __init__(self, timesteps: int = 50, beta_start: float = 1e-4, beta_end: float = 0.2):
        if timesteps < 2:
            raise ValueError("timesteps 必须至少为 2")
        self.timesteps = int(timesteps)
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = alpha_bar.sqrt()
        self.sqrt_one_minus_alpha_bar = (1.0 - alpha_bar).sqrt()

    def to(self, device: torch.device) -> "GaussianDiffusion":
        for name in (
            "betas",
            "alphas",
            "alpha_bar",
            "sqrt_alpha_bar",
            "sqrt_one_minus_alpha_bar",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def _extract(self, values: torch.Tensor, timesteps: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        return values.gather(0, timesteps).reshape(timesteps.shape[0], *((1,) * (len(shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_start)
        signal = self._extract(self.sqrt_alpha_bar, timesteps, x_start.shape)
        noise_scale = self._extract(self.sqrt_one_minus_alpha_bar, timesteps, x_start.shape)
        return signal * x_start + noise_scale * noise, noise


class EMA:
    def __init__(self, model: nn.Module, beta: float = 0.995, warmup_steps: int = 500):
        self.beta = float(beta)
        self.warmup_steps = int(warmup_steps)
        self.model = _unwrap_model(model)
        self.ema_model = self._copy_model(self.model)
        self.ema_model.eval()
        for parameter in self.ema_model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _copy_model(model: nn.Module) -> nn.Module:
        import copy

        copy_model = copy.deepcopy(model)
        return copy_model

    @torch.no_grad()
    def update(self, step: int) -> None:
        source = _unwrap_model(self.model)
        if step < self.warmup_steps:
            self.ema_model.load_state_dict(source.state_dict())
            return
        source_state = source.state_dict()
        target_state = self.ema_model.state_dict()
        for key, value in target_state.items():
            source_value = source_state[key].detach()
            if value.is_floating_point():
                value.mul_(self.beta).add_(source_value, alpha=1.0 - self.beta)
            else:
                value.copy_(source_value)


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def model_config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    dim_mults = tuple(int(value) for value in args.dim_mults.split(","))
    return {
        "sequence_length": 1000,
        "dim": int(args.model_dim),
        "dim_mults": list(dim_mults),
        "groups": int(args.resnet_groups),
        "learned_sinusoidal_dim": int(args.learned_sinusoidal_dim),
        "num_classes": 3,
    }


def build_model(config: Mapping[str, Any], device: torch.device) -> DNAUNet:
    model = DNAUNet(
        sequence_length=int(config["sequence_length"]),
        dim=int(config["dim"]),
        dim_mults=tuple(int(value) for value in config["dim_mults"]),
        groups=int(config["groups"]),
        learned_sinusoidal_dim=int(config["learned_sinusoidal_dim"]),
        num_classes=int(config["num_classes"]),
    )
    return model.to(device)


def train_one_epoch(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ema: EMA,
    device: torch.device,
    precision: str,
    class_dropout: float,
    grad_accumulation: int,
    global_step: int,
    max_steps: int,
    rank: int,
    epoch: int,
) -> Tuple[float, int, bool]:
    model.train()
    loss_total = 0.0
    loss_batches = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(
        loader,
        desc=f"diffusion train epoch {epoch}",
        unit="batch",
        disable=rank != 0,
        leave=False,
    )
    total_batches = len(loader)
    for batch_index, batch in enumerate(progress):
        is_update = ((batch_index + 1) % grad_accumulation == 0) or (batch_index + 1 == total_batches)
        no_sync = (
            model.no_sync()
            if isinstance(model, DistributedDataParallel) and not is_update
            else nullcontext()
        )
        with no_sync:
            x_start = batch["x"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            timesteps = torch.randint(
                0, diffusion.timesteps, (x_start.shape[0],), device=device, dtype=torch.long
            )
            noisy, noise = diffusion.q_sample(x_start, timesteps)
            drop_mask = torch.rand(labels.shape, device=device) < class_dropout
            classes = torch.where(labels == 0, torch.ones_like(labels), torch.full_like(labels, 2))
            classes = torch.where(drop_mask, torch.zeros_like(classes), classes)
            with autocast_context(device, precision):
                predicted_noise = model(noisy, timesteps.float() / max(1, diffusion.timesteps - 1), classes)
                loss = F.smooth_l1_loss(predicted_noise.float(), noise.float())
                scaled_loss = loss / float(grad_accumulation)
            scaled_loss.backward()
        loss_total += float(loss.detach().cpu())
        loss_batches += 1
        if is_update:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            ema.update(global_step)
            if rank == 0:
                progress.set_postfix(loss=f"{loss_total / max(1, loss_batches):.4f}", step=global_step)
            if max_steps > 0 and global_step >= max_steps:
                break
    return loss_total / max(1, loss_batches), global_step, max_steps > 0 and global_step >= max_steps


@torch.no_grad()
def evaluate(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    loader: DataLoader,
    device: torch.device,
    precision: str,
    class_dropout: float,
    rank: int,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in tqdm(loader, desc="diffusion validation", unit="batch", disable=rank != 0, leave=False):
        x_start = batch["x"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        timesteps = torch.randint(0, diffusion.timesteps, (x_start.shape[0],), device=device)
        noisy, noise = diffusion.q_sample(x_start, timesteps)
        classes = torch.where(labels == 0, torch.ones_like(labels), torch.full_like(labels, 2))
        with autocast_context(device, precision):
            predicted_noise = model(
                noisy,
                timesteps.float() / max(1, diffusion.timesteps - 1),
                classes,
            )
            loss = F.smooth_l1_loss(predicted_noise.float(), noise.float())
        total += float(loss.cpu()) * int(x_start.shape[0])
        count += int(x_start.shape[0])
    return total / max(1, count)


def save_diffusion_checkpoint(
    path: Path,
    model: nn.Module,
    ema: EMA,
    config: Mapping[str, Any],
    diffusion: GaussianDiffusion,
    metadata: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    checkpoint = {
        "model_state_dict": {key: value.detach().cpu() for key, value in _unwrap_model(model).state_dict().items()},
        "ema_state_dict": {key: value.detach().cpu() for key, value in ema.ema_model.state_dict().items()},
        "model_config": dict(config),
        "diffusion_config": {
            "timesteps": int(diffusion.timesteps),
            "beta_start": float(diffusion.betas[0].cpu()),
            "beta_end": float(diffusion.betas[-1].cpu()),
        },
        "metadata": dict(metadata),
    }
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train_diffusion(args: argparse.Namespace) -> None:
    rank, world_size, _, device = setup_distributed()
    try:
        seed_everything(args.seed, rank)
        raw_root = Path(args.raw_root).expanduser().resolve()
        loaded_frame, source_path = load_train_frame(
            raw_root, args.max_train_rows, args.seed
        )
        frame, generator_fold_rule = select_generator_fold(
            loaded_frame,
            args.generator_fold_id,
            args.generator_total_folds,
            args.fold_seed,
        )
        generator_fold_pool_rows = len(frame)
        generator_fold_pool_label_counts = {
            str(int(label)): int(count)
            for label, count in frame["label"].value_counts().sort_index().items()
        }
        generator_fold_pool_canonical_sha256 = canonical_sequence_sha256(
            frame["sequence"].tolist()
        )
        if args.train_label is not None:
            if args.train_label not in (0, 1):
                raise ValueError("--train-label 只能是 0 或 1")
            frame = frame.loc[frame["label"] == int(args.train_label)].reset_index(drop=True)
        if len(frame) < 2:
            raise ValueError(
                "用于训练生成器的真实数据少于 2 条："
                f"fold={args.generator_fold_id}, label={args.train_label}"
            )
        train_indices, validation_indices, generator_validation_split_rule = (
            stratified_group_split(frame, args.validation_fraction, args.seed)
        )
        train_dataset = SequenceDataset(
            frame.iloc[train_indices]["sequence"].tolist(),
            frame.iloc[train_indices]["label"].to_numpy(),
        )
        validation_dataset = SequenceDataset(
            frame.iloc[validation_indices]["sequence"].tolist(),
            frame.iloc[validation_indices]["label"].to_numpy(),
        )
        train_sampler = (
            DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=args.seed,
                drop_last=False,
            )
            if world_size > 1
            else None
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=train_sampler is None,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=False,
            collate_fn=diffusion_collate,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=False,
            collate_fn=diffusion_collate,
        )
        config = model_config_from_args(args)
        if world_size > 1 and args.skip_ddp_init_sync:
            # PPU SDK 2.1.0 aborts inside DDP's initial parameter broadcast.
            # Its parameter-shape verification also enters the same unstable
            # collective path.  All ranks initialize the same architecture
            # from the same seed, so both initialization collectives are
            # unnecessary for this controlled run.  Gradient all-reduce
            # remains enabled by DDP below.
            seed_everything(args.seed, 0)
            required_hooks = ("_sync_module_states", "_verify_param_shape_across_processes")
            missing_hooks = [name for name in required_hooks if not hasattr(distributed_parallel, name)]
            if missing_hooks:
                raise RuntimeError(
                    "当前 PyTorch 缺少 DDP 初始化入口，无法跳过 PPU 初始化 collective: "
                    f"{missing_hooks}"
                )
            distributed_parallel._sync_module_states = lambda **_: None
            distributed_parallel._verify_param_shape_across_processes = lambda *_, **__: None
        model = build_model(config, device)
        if world_size > 1 and args.skip_ddp_init_sync:
            # Restore rank-specific stochastic streams after deterministic
            # same-seed model initialization.
            seed_everything(args.seed, rank)
        if world_size > 1:
            model = DistributedDataParallel(model, device_ids=[device.index], output_device=device.index)
        diffusion = GaussianDiffusion(args.timesteps, args.beta_start, args.beta_end).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.weight_decay,
        )
        ema = EMA(model, beta=args.ema_beta, warmup_steps=args.ema_warmup_steps)
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            write_json(
                output_dir / "training_manifest.json",
                {
                    "task": "revised NT H2AFZ",
                    "source_train": str(source_path),
                    "source_train_sha256": sha256_file(source_path),
                    "source_rows_loaded": int(len(loaded_frame)),
                    "source_rows_used": int(len(frame)),
                    "source_label_counts_loaded": {
                        str(int(label)): int(count)
                        for label, count in loaded_frame["label"].value_counts().sort_index().items()
                    },
                    "generator_fold_id_zero_based": args.generator_fold_id,
                    "generator_fold_number_one_based": (
                        None
                        if args.generator_fold_id is None
                        else int(args.generator_fold_id) + 1
                    ),
                    "generator_total_folds": int(args.generator_total_folds),
                    "generator_fold_seed": int(args.fold_seed),
                    "generator_fold_rule": generator_fold_rule,
                    "generator_fold_pool_rows_before_label_filter": int(
                        generator_fold_pool_rows
                    ),
                    "generator_fold_pool_label_counts_before_label_filter": (
                        generator_fold_pool_label_counts
                    ),
                    "generator_fold_pool_canonical_sha256": (
                        generator_fold_pool_canonical_sha256
                    ),
                    "training_label": args.train_label,
                    "train_rows": int(len(train_dataset)),
                    "validation_rows": int(len(validation_dataset)),
                    "generator_validation_split_rule": generator_validation_split_rule,
                    "generator_train_validation_canonical_overlap": 0,
                    "world_size": int(world_size),
                    "per_device_batch_size": int(args.batch_size),
                    "base_global_batch_size": int(args.batch_size * world_size),
                    "effective_global_batch_size": int(args.batch_size * world_size * args.grad_accumulation),
                    "gradient_accumulation": int(args.grad_accumulation),
                    "learning_rate": float(args.learning_rate),
                    "adam_betas": [float(args.adam_beta1), float(args.adam_beta2)],
                    "weight_decay": float(args.weight_decay),
                    "huber_loss": "smooth_l1_loss",
                    "ema_beta": float(args.ema_beta),
                    "ema_warmup_steps": int(args.ema_warmup_steps),
                    "classifier_free_dropout": float(args.class_dropout),
                    "model_config": config,
                    "diffusion_config": {
                        "timesteps": int(args.timesteps),
                        "beta_start": float(args.beta_start),
                        "beta_end": float(args.beta_end),
                    },
                    "seed": int(args.seed),
                    "precision": args.precision,
                },
            )
        if world_size > 1:
            dist.barrier()

        best_validation = float("inf")
        stale_evaluations = 0
        global_step = 0
        checkpoint_provenance = {
            "training_label": args.train_label,
            "generator_fold_id_zero_based": args.generator_fold_id,
            "generator_fold_number_one_based": (
                None
                if args.generator_fold_id is None
                else int(args.generator_fold_id) + 1
            ),
            "generator_total_folds": int(args.generator_total_folds),
            "generator_fold_seed": int(args.fold_seed),
            "generator_fold_rule": generator_fold_rule,
            "generator_fold_pool_rows_before_label_filter": int(
                generator_fold_pool_rows
            ),
            "generator_fold_pool_canonical_sha256": (
                generator_fold_pool_canonical_sha256
            ),
            "generator_training_rows_before_local_validation_split": int(len(frame)),
            "generator_validation_split_rule": generator_validation_split_rule,
            "generator_train_validation_canonical_overlap": 0,
        }
        log_path = output_dir / "training_log.jsonl"
        should_stop = False
        for epoch in range(1, args.max_epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch - 1)
            train_loss, global_step, reached_max_steps = train_one_epoch(
                model,
                diffusion,
                train_loader,
                optimizer,
                ema,
                device,
                args.precision,
                args.class_dropout,
                args.grad_accumulation,
                global_step,
                args.max_steps,
                rank,
                epoch,
            )
            if world_size > 1:
                dist.barrier()
            validation_loss: Optional[float] = None
            if epoch % args.validate_every == 0 or reached_max_steps or epoch == args.max_epochs:
                if rank == 0:
                    validation_loss = evaluate(
                        ema.ema_model,
                        diffusion,
                        validation_loader,
                        device,
                        args.precision,
                        args.class_dropout,
                        rank,
                    )
                    if validation_loss < best_validation:
                        best_validation = validation_loss
                        stale_evaluations = 0
                        save_diffusion_checkpoint(
                            output_dir / "diffusion_best.pt",
                            model,
                            ema,
                            config,
                            diffusion,
                            {
                                **checkpoint_provenance,
                                "epoch": epoch,
                                "global_step": global_step,
                                "validation_loss": validation_loss,
                                "checkpoint_type": "ema_best",
                            },
                        )
                    else:
                        stale_evaluations += 1
                    with log_path.open("a", encoding="utf-8") as log_handle:
                        log_handle.write(
                            json.dumps(
                                {
                                    "epoch": epoch,
                                    "global_step": global_step,
                                    "train_loss": train_loss,
                                    "validation_loss": validation_loss,
                                    "best_validation_loss": best_validation,
                                    "stale_evaluations": stale_evaluations,
                                    "timestamp": time.time(),
                                }
                            )
                            + "\n"
                        )
                    print(
                        f"diffusion epoch={epoch} step={global_step} "
                        f"train_loss={train_loss:.6f} val_loss={validation_loss:.6f} "
                        f"best={best_validation:.6f}",
                        flush=True,
                    )
                    should_stop = (
                        epoch >= args.min_epochs and stale_evaluations >= args.patience
                    )
                if world_size > 1:
                    stop_tensor = torch.tensor([int(should_stop)], device=device, dtype=torch.int32)
                    dist.broadcast(stop_tensor, src=0)
                    should_stop = bool(stop_tensor.item())
                if reached_max_steps or should_stop:
                    break
            elif rank == 0:
                with log_path.open("a", encoding="utf-8") as log_handle:
                    log_handle.write(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "global_step": global_step,
                                "train_loss": train_loss,
                                "validation_loss": None,
                                "timestamp": time.time(),
                            }
                        )
                        + "\n"
                    )
            if reached_max_steps:
                break

        if world_size > 1:
            dist.barrier()
        if rank == 0:
            if not (output_dir / "diffusion_best.pt").is_file():
                save_diffusion_checkpoint(
                    output_dir / "diffusion_best.pt",
                    model,
                    ema,
                    config,
                    diffusion,
                    {
                        **checkpoint_provenance,
                        "epoch": epoch,
                        "global_step": global_step,
                        "validation_loss": best_validation,
                        "checkpoint_type": "ema_fallback",
                    },
                )
            print(f"diffusion training complete: {output_dir / 'diffusion_best.pt'}", flush=True)
    finally:
        cleanup_distributed()


@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    labels: torch.Tensor,
    device: torch.device,
    ddim_steps: int,
    guidance_scale: float,
    precision: str,
) -> torch.Tensor:
    if ddim_steps < 2 or ddim_steps > diffusion.timesteps:
        raise ValueError("ddim_steps 必须在 [2, timesteps] 范围内")
    times = np.linspace(0, diffusion.timesteps - 1, ddim_steps, dtype=np.int64).tolist()[::-1]
    x = torch.randn(
        labels.shape[0], 1, 4, int(model.sequence_length), device=device, dtype=torch.float32
    )
    model.eval()
    for step_index, current_time in enumerate(
        tqdm(times, desc="DDIM denoising", unit="step", leave=False, disable=device.index not in (None, 0))
    ):
        timestep = torch.full((labels.shape[0],), float(current_time) / max(1, diffusion.timesteps - 1), device=device)
        timestep_long = torch.full((labels.shape[0],), current_time, device=device, dtype=torch.long)
        unconditional_classes = torch.zeros_like(labels)
        conditional_classes = torch.where(
            labels == 0, torch.ones_like(labels), torch.full_like(labels, 2)
        )
        with autocast_context(device, precision):
            model_input = torch.cat((x, x), dim=0)
            time_input = torch.cat((timestep, timestep), dim=0)
            class_input = torch.cat((unconditional_classes, conditional_classes), dim=0)
            predicted = model(model_input, time_input, class_input)
            predicted_unconditional, predicted_conditional = predicted.chunk(2, dim=0)
            predicted_noise = predicted_unconditional + guidance_scale * (
                predicted_conditional - predicted_unconditional
            )
        alpha_current = diffusion._extract(diffusion.alpha_bar, timestep_long, x.shape)
        alpha_previous = (
            diffusion._extract(
                diffusion.alpha_bar,
                torch.full_like(timestep_long, times[step_index + 1]),
                x.shape,
            )
            if step_index + 1 < len(times)
            else torch.ones_like(alpha_current)
        )
        predicted_x0 = (x - (1.0 - alpha_current).sqrt() * predicted_noise.float()) / alpha_current.sqrt()
        predicted_x0 = predicted_x0.clamp(-1.0, 1.0)
        if step_index + 1 == len(times):
            x = predicted_x0
            continue
        # eta=0 is deterministic DDIM, matching the implicit sampling path.
        direction = (1.0 - alpha_previous).clamp(min=0.0).sqrt() * predicted_noise.float()
        x = alpha_previous.sqrt() * predicted_x0 + direction
    return x


def decode_sequences(samples: torch.Tensor) -> List[str]:
    nucleotide_indices = samples.detach().float().cpu().numpy()[:, 0].argmax(axis=1)
    return ["".join(DNA_ALPHABET[index] for index in row) for row in nucleotide_indices]


def load_checkpoint(path: Path, device: torch.device) -> Tuple[DNAUNet, GaussianDiffusion, Mapping[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 diffusion checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    config = checkpoint["model_config"]
    model = build_model(config, device)
    model.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    diffusion_config = checkpoint["diffusion_config"]
    diffusion = GaussianDiffusion(
        int(diffusion_config["timesteps"]),
        float(diffusion_config["beta_start"]),
        float(diffusion_config["beta_end"]),
    ).to(device)
    return model, diffusion, checkpoint


def sample_diffusion(args: argparse.Namespace) -> None:
    rank, world_size, _, device = setup_distributed()
    try:
        shard_count = int(args.shard_count)
        shard_id = int(args.shard_id)
        if shard_count < 1 or not 0 <= shard_id < shard_count:
            raise ValueError(
                f"非法 sampling shard：shard_id={shard_id}, shard_count={shard_count}"
            )
        if shard_count > 1 and world_size > 1:
            raise ValueError("独立 sampling shard 不能与 torch.distributed 同时使用")
        # Independent single-PPU workers must not reuse the same random stream,
        # otherwise all workers would produce identical synthetic shards.
        seed_everything(args.seed + shard_id, rank)
        raw_root = Path(args.raw_root).expanduser().resolve()
        loaded_frame, source_path = load_train_frame(
            raw_root, args.max_train_rows, args.seed
        )
        if args.fixed_label is not None and args.fixed_label not in (0, 1):
            raise ValueError("--fixed-label 只能是 0 或 1")
        if args.num_samples > len(loaded_frame):
            raise ValueError(
                f"num_samples={args.num_samples} 不能超过可用真实 train 行数 {len(loaded_frame)}"
            )
        frame = loaded_frame.iloc[: args.num_samples].reset_index(drop=True)
        model, diffusion, checkpoint = load_checkpoint(
            Path(args.checkpoint).expanduser().resolve(), device
        )
        checkpoint_training_label = checkpoint.get("metadata", {}).get("training_label")
        if (
            args.fixed_label is not None
            and checkpoint_training_label is not None
            and int(checkpoint_training_label) != int(args.fixed_label)
        ):
            raise ValueError(
                "fixed label 与生成器训练标签不一致："
                f"checkpoint={checkpoint_training_label}, requested={args.fixed_label}"
            )
        if int(model.sequence_length) != 1000:
            raise ValueError("当前实验要求 H2AFZ 序列长度为 1000")
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = output_dir / "synthetic_train.csv"
        if shard_count == 1 and rank == 0 and final_path.exists() and not args.overwrite:
            raise FileExistsError(f"输出已存在，拒绝覆盖: {final_path}")
        shard_dir = output_dir / ".shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        if shard_count == 1:
            indices = np.arange(rank, len(frame), world_size, dtype=np.int64)
            shard_path = shard_dir / f"synthetic_rank{rank:03d}.csv"
        else:
            indices = np.arange(shard_id, len(frame), shard_count, dtype=np.int64)
            shard_path = shard_dir / f"synthetic_shard{shard_id:03d}.csv"
        label_values = (
            np.full(len(indices), int(args.fixed_label), dtype=np.int64)
            if args.fixed_label is not None
            else frame.iloc[indices]["label"].to_numpy(dtype=np.int64)
        )
        labels = torch.tensor(label_values, dtype=torch.long, device=device)
        real_keys = {
            canonical_key(sequence)
            for sequence in loaded_frame["sequence"].tolist()
        }
        # Test data never controls the sampling acceptance loop.  It is loaded
        # only after generation for a fail-only overlap audit, preserving a
        # blind fixed test while still preventing accidental exact reuse.
        accepted: List[Tuple[str, int]] = []
        target_counts = {
            int(label): int(count)
            for label, count in pd.Series(labels.detach().cpu().numpy()).value_counts().to_dict().items()
        }
        accepted_counts = {label: 0 for label in target_counts}
        accepted_keys: set[str] = set()
        attempts = 0
        max_attempts = max(100, len(indices) * args.max_attempt_multiplier)
        batch_size = int(args.sample_batch_size)
        progress = tqdm(
            total=len(indices),
            desc=f"generate synthetic rank={rank}",
            unit="seq",
            disable=rank != 0,
        )
        while len(accepted) < len(indices):
            remaining = len(indices) - len(accepted)
            current_size = min(batch_size, remaining)
            # Keep sampling labels whose requested quota is not full.  A
            # rejected sample leaves its class quota untouched.
            batch_label_values: List[int] = []
            for label in sorted(target_counts):
                quota_left = target_counts[label] - accepted_counts[label]
                batch_label_values.extend([label] * min(quota_left, current_size - len(batch_label_values)))
                if len(batch_label_values) >= current_size:
                    break
            batch_labels = torch.tensor(batch_label_values, dtype=torch.long, device=device)
            samples = ddim_sample(
                model,
                diffusion,
                batch_labels,
                device,
                args.ddim_steps,
                args.guidance_scale,
                args.precision,
            )
            sequences = decode_sequences(samples)
            for sequence, label in zip(sequences, batch_labels.detach().cpu().tolist()):
                attempts += 1
                sequence_key = canonical_key(sequence)
                if not args.allow_train_overlap and sequence_key in real_keys:
                    continue
                if sequence_key in accepted_keys:
                    continue
                accepted.append((sequence, int(label)))
                accepted_keys.add(sequence_key)
                accepted_counts[int(label)] += 1
                progress.update(1)
                if len(accepted) >= len(indices):
                    break
            if attempts >= max_attempts and len(accepted) < len(indices):
                progress.close()
                raise RuntimeError(
                    "DDIM 样本与真实 train pool 重叠过多，无法在限定尝试次数内生成目标数量；"
                    f"accepted={len(accepted)}, target={len(indices)}, attempts={attempts}"
                )
        progress.close()
        with shard_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sequence", "label"])
            writer.writerows(accepted)
        if shard_count > 1:
            print(f"DDIM synthetic shard complete: {shard_path}", flush=True)
            return
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            merged_path = final_path.with_name(final_path.name + ".tmp")
            with merged_path.open("w", encoding="utf-8", newline="") as output_handle:
                writer = csv.writer(output_handle)
                writer.writerow(["sequence", "label"])
                for shard_rank in range(world_size):
                    shard = shard_dir / f"synthetic_rank{shard_rank:03d}.csv"
                    with shard.open("r", encoding="utf-8", newline="") as input_handle:
                        reader = csv.reader(input_handle)
                        next(reader, None)
                        writer.writerows(reader)
            generated = pd.read_csv(merged_path)
            generated = validate_frame(generated, merged_path)
            if len(generated) != args.num_samples:
                raise RuntimeError(
                    f"合并后的 synthetic 数量错误: expected={args.num_samples}, got={len(generated)}"
                )
            test_frame, test_source_path = load_test_frame(raw_root)
            test_keys = set(test_frame["sequence"].map(canonical_key).tolist())
            test_overlap = int(
                generated["sequence"].map(canonical_key).isin(test_keys).sum()
            )
            if test_overlap:
                raise RuntimeError(
                    f"生成后审计发现 synthetic 与固定真实 test 存在 {test_overlap} 条 sequence/RC 重叠"
                )
            merged_path.replace(final_path)
            metadata = {
                "task": "revised NT H2AFZ",
                "source_train": str(source_path),
                "source_train_sha256": sha256_file(source_path),
                "source_test": str(test_source_path),
                "source_test_sha256": sha256_file(test_source_path),
                "source_rows_loaded": int(len(loaded_frame)),
                "sampling_target_rows": int(len(frame)),
                "synthetic_rows": int(len(generated)),
                "label_counts": {
                    str(label): int(count)
                    for label, count in generated["label"].value_counts().sort_index().items()
                },
                "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
                "checkpoint_metadata": checkpoint.get("metadata", {}),
                "fixed_label": args.fixed_label,
                "ddim_steps": int(args.ddim_steps),
                "guidance_scale": float(args.guidance_scale),
                "deterministic_eta": 0.0,
                "train_sequence_or_rc_overlap_rejected": not args.allow_train_overlap,
                "test_used_for_sampling_rejection": False,
                "post_generation_test_sequence_or_rc_overlap": test_overlap,
                "seed": int(args.seed),
                "world_size": int(world_size),
                "sha256": sha256_file(final_path),
            }
            write_json(output_dir / "synthetic_metadata.json", metadata)
            print(f"DDIM synthetic complete: {final_path}", flush=True)
    finally:
        cleanup_distributed()


def merge_sample_shards(args: argparse.Namespace) -> None:
    raw_root = Path(args.raw_root).expanduser().resolve()
    loaded_frame, source_path = load_train_frame(
        raw_root, args.max_train_rows, args.seed
    )
    test_frame, test_source_path = load_test_frame(raw_root)
    if args.fixed_label is not None and args.fixed_label not in (0, 1):
        raise ValueError("--fixed-label 只能是 0 或 1")
    if args.num_samples > len(loaded_frame):
        raise ValueError(
            f"num_samples={args.num_samples} 不能超过可用真实 train 行数 {len(loaded_frame)}"
        )
    frame = loaded_frame.iloc[: args.num_samples].reset_index(drop=True)
    output_dir = Path(args.output_dir).expanduser().resolve()
    shard_dir = output_dir / ".shards"
    shard_frames: List[pd.DataFrame] = []
    for shard_id in range(int(args.shard_count)):
        shard_path = shard_dir / f"synthetic_shard{shard_id:03d}.csv"
        if not shard_path.is_file():
            raise FileNotFoundError(f"缺少 DDIM sampling shard: {shard_path}")
        shard_frames.append(validate_frame(pd.read_csv(shard_path), shard_path))
    generated = pd.concat(shard_frames, ignore_index=True)
    if len(generated) != args.num_samples:
        raise RuntimeError(
            f"合并后的 synthetic 数量错误: expected={args.num_samples}, got={len(generated)}"
        )
    expected_counts = (
        {int(args.fixed_label): int(args.num_samples)}
        if args.fixed_label is not None
        else frame["label"].value_counts().sort_index().to_dict()
    )
    actual_counts = generated["label"].value_counts().sort_index().to_dict()
    if {int(key): int(value) for key, value in actual_counts.items()} != {
        int(key): int(value) for key, value in expected_counts.items()
    }:
        raise RuntimeError(
            f"synthetic label 数量不符合目标: expected={expected_counts}, got={actual_counts}"
        )
    real_keys = {
        canonical_key(sequence)
        for sequence in loaded_frame["sequence"].tolist()
        + test_frame["sequence"].tolist()
    }
    overlap = [sequence for sequence in generated["sequence"] if canonical_key(sequence) in real_keys]
    if overlap:
        raise RuntimeError(f"synthetic 与真实 train/test 存在 {len(overlap)} 条 sequence/RC 重叠")
    if args.fixed_label is not None:
        generated_keys = generated["sequence"].map(canonical_key)
        duplicate_count = int(generated_keys.duplicated().sum())
        if duplicate_count:
            raise RuntimeError(
                f"固定标签 synthetic shard 合并后存在 {duplicate_count} 条 sequence/RC 重复"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / "synthetic_train.csv"
    if final_path.exists() and not args.overwrite:
        raise FileExistsError(f"输出已存在，拒绝覆盖: {final_path}")
    temporary = final_path.with_name(final_path.name + ".tmp")
    generated.to_csv(temporary, index=False)
    temporary.replace(final_path)
    metadata = {
        "task": "revised NT H2AFZ",
        "source_train": str(source_path),
        "source_train_sha256": sha256_file(source_path),
        "source_test": str(test_source_path),
        "source_test_sha256": sha256_file(test_source_path),
        "source_rows_loaded": int(len(loaded_frame)),
        "sampling_target_rows": int(len(frame)),
        "synthetic_rows": int(len(generated)),
        "label_counts": {str(label): int(count) for label, count in actual_counts.items()},
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "fixed_label": args.fixed_label,
        "ddim_steps": int(args.ddim_steps),
        "guidance_scale": float(args.guidance_scale),
        "deterministic_eta": 0.0,
        "train_sequence_or_rc_overlap_rejected": True,
        "test_used_for_sampling_rejection": False,
        "post_generation_test_sequence_or_rc_overlap": 0,
        "sampling_mode": "independent_single_ppu_shards",
        "shard_count": int(args.shard_count),
        "seed": int(args.seed),
        "sha256": sha256_file(final_path),
    }
    write_json(output_dir / "synthetic_metadata.json", metadata)
    print(f"DDIM synthetic shards merged: {final_path}", flush=True)


def merge_label_samples(args: argparse.Namespace) -> None:
    """Merge independently generated label0/label1 files into one 1:1 set."""

    expected_per_label = int(args.expected_per_label)
    if expected_per_label < 1:
        raise ValueError("--expected-per-label 必须大于 0")
    input_paths = {
        0: Path(args.label0_file).expanduser().resolve(),
        1: Path(args.label1_file).expanduser().resolve(),
    }
    frames: Dict[int, pd.DataFrame] = {}
    input_metadata: Dict[str, Any] = {}
    key_sets: Dict[int, set[str]] = {}
    for label, path in input_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"找不到 label{label} synthetic: {path}")
        frame = validate_frame(pd.read_csv(path), path)
        actual_counts = {
            int(key): int(value)
            for key, value in frame["label"].value_counts().sort_index().to_dict().items()
        }
        expected_counts = {label: expected_per_label}
        if actual_counts != expected_counts:
            raise ValueError(
                f"label{label} synthetic 数量错误: expected={expected_counts}, "
                f"got={actual_counts}"
            )
        keys = frame["sequence"].map(canonical_key)
        duplicate_count = int(keys.duplicated().sum())
        if duplicate_count:
            raise ValueError(
                f"label{label} synthetic 存在 {duplicate_count} 条 sequence/RC 重复"
            )
        frames[label] = frame
        key_sets[label] = set(keys.tolist())
        metadata_path = path.parent / "synthetic_metadata.json"
        if metadata_path.is_file():
            input_metadata[f"label{label}"] = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
    cross_label_overlap = len(key_sets[0] & key_sets[1])
    if cross_label_overlap:
        raise ValueError(
            f"label0/label1 synthetic 存在 {cross_label_overlap} 个 sequence/RC 重叠"
        )

    raw_root = Path(args.raw_root).expanduser().resolve()
    real_train, train_path = load_train_frame(raw_root, None, args.seed)
    real_test, test_path = load_test_frame(raw_root)
    real_keys = {
        canonical_key(sequence)
        for sequence in real_train["sequence"].tolist()
        + real_test["sequence"].tolist()
    }
    for label in (0, 1):
        overlap = len(key_sets[label] & real_keys)
        if overlap:
            raise ValueError(
                f"label{label} synthetic 与真实 train/test 存在 {overlap} 个 sequence/RC 重叠"
            )

    combined = pd.concat([frames[0], frames[1]], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    expected_total = expected_per_label * 2
    if len(combined) != expected_total:
        raise RuntimeError(
            f"合并 synthetic 行数错误: expected={expected_total}, got={len(combined)}"
        )
    combined_counts = {
        int(key): int(value)
        for key, value in combined["label"].value_counts().sort_index().to_dict().items()
    }
    if combined_counts != {0: expected_per_label, 1: expected_per_label}:
        raise RuntimeError(f"合并 synthetic 不是 1:1: {combined_counts}")

    output_path = Path(args.output_file).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"输出已存在，拒绝覆盖: {output_path}")
    temporary = output_path.with_name(output_path.name + ".tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(output_path)
    write_json(
        output_path.parent / "synthetic_metadata.json",
        {
            "task": "revised NT H2AFZ",
            "generation_protocol": "two_label_specific_generators_from_fold_1_train",
            "generator_fold_number_one_based": 1,
            "reused_for_all_classifier_folds": True,
            "source_train": str(train_path),
            "source_train_sha256": sha256_file(train_path),
            "source_test": str(test_path),
            "source_test_sha256": sha256_file(test_path),
            "source_real_train_rows": int(len(real_train)),
            "source_real_test_rows": int(len(real_test)),
            "label_input_files": {
                str(label): str(path) for label, path in input_paths.items()
            },
            "label_input_sha256": {
                str(label): sha256_file(path) for label, path in input_paths.items()
            },
            "label_input_metadata": input_metadata,
            "synthetic_rows": int(len(combined)),
            "label_counts": {
                str(label): count for label, count in combined_counts.items()
            },
            "label_ratio": "1:1",
            "synthetic_internal_sequence_or_rc_overlap": 0,
            "synthetic_real_sequence_or_rc_overlap": 0,
            "seed": int(args.seed),
            "sha256": sha256_file(output_path),
        },
    )
    print(f"balanced label-specific synthetic complete: {output_path}", flush=True)


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dim", type=int, default=200)
    parser.add_argument("--dim-mults", default="1,2,4")
    parser.add_argument("--resnet-groups", type=int, default=4)
    parser.add_argument("--learned-sinusoidal-dim", type=int, default=18)
    parser.add_argument("--timesteps", type=int, default=50)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.2)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--num-workers", type=int, default=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="训练 conditional diffusion model")
    add_common_model_args(train_parser)
    train_parser.add_argument("--max-train-rows", type=int, default=None)
    train_parser.add_argument("--train-label", type=int, choices=(0, 1), default=None)
    train_parser.add_argument(
        "--generator-fold-id",
        type=int,
        default=None,
        help="只用指定的零基 fold real-train 训练生成器；Fold 1 传 0",
    )
    train_parser.add_argument("--generator-total-folds", type=int, default=4)
    train_parser.add_argument("--fold-seed", type=int, default=42)
    train_parser.add_argument("--batch-size", type=int, default=15)
    train_parser.add_argument("--global-batch-size", type=int, default=120)
    train_parser.add_argument("--grad-accumulation", type=int, default=8)
    train_parser.add_argument("--learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--adam-beta1", type=float, default=0.99)
    train_parser.add_argument("--adam-beta2", type=float, default=0.99)
    train_parser.add_argument("--weight-decay", type=float, default=0.0)
    train_parser.add_argument("--ema-beta", type=float, default=0.995)
    train_parser.add_argument("--ema-warmup-steps", type=int, default=500)
    train_parser.add_argument("--class-dropout", type=float, default=0.1)
    train_parser.add_argument("--validation-fraction", type=float, default=0.1)
    train_parser.add_argument("--min-epochs", type=int, default=2000)
    train_parser.add_argument("--max-epochs", type=int, default=5000)
    train_parser.add_argument("--patience", type=int, default=10)
    train_parser.add_argument("--validate-every", type=int, default=10)
    train_parser.add_argument("--max-steps", type=int, default=-1)
    train_parser.add_argument(
        "--skip-ddp-init-sync",
        action="store_true",
        help="跳过 DDP 初始 shape 验证和参数广播；仅用于已验证 PPU runtime 的兼容性",
    )
    sample_parser = subparsers.add_parser("sample", help="使用 DDIM 生成 synthetic DNA")
    sample_parser.add_argument("--raw-root", required=True)
    sample_parser.add_argument("--checkpoint", required=True)
    sample_parser.add_argument("--output-dir", required=True)
    sample_parser.add_argument("--num-samples", type=int, required=True)
    sample_parser.add_argument("--max-train-rows", type=int, default=None)
    sample_parser.add_argument("--ddim-steps", type=int, default=50)
    sample_parser.add_argument("--guidance-scale", type=float, default=1.0)
    sample_parser.add_argument("--sample-batch-size", type=int, default=8)
    sample_parser.add_argument("--max-attempt-multiplier", type=int, default=5)
    sample_parser.add_argument("--fixed-label", type=int, choices=(0, 1), default=None)
    sample_parser.add_argument("--shard-id", type=int, default=0)
    sample_parser.add_argument("--shard-count", type=int, default=1)
    sample_parser.add_argument("--allow-train-overlap", action="store_true")
    sample_parser.add_argument("--overwrite", action="store_true")
    sample_parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    sample_parser.add_argument("--seed", type=int, default=42)
    merge_parser = subparsers.add_parser("merge-sample-shards", help="合并独立 PPU 的 DDIM shards")
    merge_parser.add_argument("--raw-root", required=True)
    merge_parser.add_argument("--checkpoint", required=True)
    merge_parser.add_argument("--output-dir", required=True)
    merge_parser.add_argument("--num-samples", type=int, required=True)
    merge_parser.add_argument("--max-train-rows", type=int, default=None)
    merge_parser.add_argument("--ddim-steps", type=int, default=50)
    merge_parser.add_argument("--guidance-scale", type=float, default=1.0)
    merge_parser.add_argument("--shard-count", type=int, required=True)
    merge_parser.add_argument("--fixed-label", type=int, choices=(0, 1), default=None)
    merge_parser.add_argument("--overwrite", action="store_true")
    merge_parser.add_argument("--seed", type=int, default=42)
    label_merge_parser = subparsers.add_parser(
        "merge-label-samples",
        help="合并两个标签专属生成器的输出为严格 1:1 synthetic",
    )
    label_merge_parser.add_argument("--raw-root", required=True)
    label_merge_parser.add_argument("--label0-file", required=True)
    label_merge_parser.add_argument("--label1-file", required=True)
    label_merge_parser.add_argument("--output-file", required=True)
    label_merge_parser.add_argument("--expected-per-label", type=int, required=True)
    label_merge_parser.add_argument("--overwrite", action="store_true")
    label_merge_parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        if args.global_batch_size != args.batch_size * max(1, int(os.environ.get("WORLD_SIZE", "1"))):
            raise ValueError(
                "global batch size 不匹配：必须等于 batch_size * WORLD_SIZE（不含梯度累积）；"
                f"got global={args.global_batch_size}, batch={args.batch_size}, "
                f"world={os.environ.get('WORLD_SIZE', '1')}"
            )
        train_diffusion(args)
    elif args.command == "sample":
        sample_diffusion(args)
    elif args.command == "merge-sample-shards":
        merge_sample_shards(args)
    else:
        merge_label_samples(args)


if __name__ == "__main__":
    main()
