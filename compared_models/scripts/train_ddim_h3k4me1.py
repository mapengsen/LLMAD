#!/usr/bin/env python3
"""Train a paper-aligned conditional DNA diffusion model and sample with DDIM.

The implementation follows the public Non-B DNA generation notebook at the
model/protocol level: ACGT one-hot inputs mapped to ``[-1, 1]``, a conditional
ResNet/U-Net, linear beta diffusion, classifier-free label dropout, Huber noise
loss, EMA weights, and deterministic DDIM sampling.  It is intentionally a
stand-alone entry point so the repository's original data and benchmark code
remain untouched.

The script is designed for one process per GPU via ``torchrun``.  Only the
generated CSV, checkpoint, and manifest are written to ``--output-dir``; the
input parquet is read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm


LOGGER = logging.getLogger("ddim_h3k4me1")
DNA_ALPHABET = np.asarray(list("ACGT"))
DNA_TO_CODE = {letter: index for index, letter in enumerate(DNA_ALPHABET.tolist())}
NULL_CLASS = 2
NUM_CLASSES = 2
SEQUENCE_LENGTH = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train revised-NT H3K4me1 diffusion and generate DDIM DNA."
    )
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-batch-size", type=int, default=16)
    parser.add_argument("--sample-count", type=int, default=30_000)
    parser.add_argument("--sampling-steps", type=int, default=10)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--ema-beta", type=float, default=0.999)
    parser.add_argument("--ema-start-step", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-data-rows", type=int, default=-1)
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Training/sampling autocast mode; BF16 is used on the target PPU GPUs.",
    )
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP requires CUDA/PPU, but torch.cuda is unavailable.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    return rank, world_size, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def rank_zero(rank: int, message: str) -> None:
    if rank == 0:
        LOGGER.info(message)


def configure_logging(rank: int) -> None:
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s | rank={rank} | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int, rank: int) -> None:
    process_seed = int(seed) + int(rank)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_training_frame(path: Path, max_rows: int) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 diffusion 输入 parquet: {path}")
    frame = pd.read_parquet(path)
    required = {"sequence", "label"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"输入 parquet 缺少列: {missing}")
    frame = frame.loc[:, ["sequence", "label"]].copy()
    frame["sequence"] = frame["sequence"].astype(str).str.strip().str.upper()
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not labels.mod(1).eq(0).all():
        raise ValueError("H3K4me1 label 必须是整数 0/1。")
    frame["label"] = labels.astype(np.int64)
    if set(frame["label"].unique().tolist()) != {0, 1}:
        raise ValueError(f"H3K4me1 label 必须恰好为 0/1，实际为 {sorted(frame['label'].unique())}")
    if not frame["sequence"].str.len().eq(SEQUENCE_LENGTH).all():
        lengths = sorted(frame["sequence"].str.len().unique().tolist())
        raise ValueError(f"序列长度必须为 {SEQUENCE_LENGTH}，实际出现 {lengths}")
    invalid = ~frame["sequence"].str.fullmatch(r"[ACGT]+")
    if invalid.any():
        raise ValueError("输入 parquet 含 A/C/G/T 以外的字符。")
    if max_rows > 0 and max_rows < len(frame):
        # Keep both conditional classes in the deterministic smoke subset.
        selected_parts = []
        per_class = max(1, max_rows // NUM_CLASSES)
        for label in range(NUM_CLASSES):
            selected_parts.append(frame.loc[frame["label"].eq(label)].head(per_class))
        frame = pd.concat(selected_parts, ignore_index=True).head(max_rows)
    if len(frame) < NUM_CLASSES * 2:
        raise ValueError("diffusion 训练数据太少，至少需要两个类别各两个样本。")
    return frame.reset_index(drop=True)


def encode_sequences(sequences: Sequence[str]) -> np.ndarray:
    encoded = np.empty((len(sequences), SEQUENCE_LENGTH), dtype=np.uint8)
    for row, sequence in enumerate(tqdm(sequences, desc="编码 DNA", unit="seq", leave=False)):
        try:
            encoded[row] = [DNA_TO_CODE[letter] for letter in sequence]
        except KeyError as exc:
            raise ValueError(f"非法 DNA 字符: {exc.args[0]!r}") from exc
    return encoded


class DNASequenceDataset(Dataset):
    def __init__(self, codes: np.ndarray, labels: np.ndarray):
        if codes.ndim != 2 or codes.shape[1] != SEQUENCE_LENGTH:
            raise ValueError(f"codes 形状异常: {codes.shape}")
        if len(codes) != len(labels):
            raise ValueError("DNA 与 label 行数不一致。")
        self.codes = codes
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.codes[index]),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def choose_group_count(channels: int, maximum: int = 4) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        scale = math.log(10_000) / max(half - 1, 1)
        frequencies = torch.exp(torch.arange(half, device=time.device) * -scale)
        angles = time.float()[:, None] * frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if self.dimension % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class Block(nn.Module):
    def __init__(self, channels_in: int, channels_out: int):
        super().__init__()
        self.projection = nn.Conv2d(channels_in, channels_out, 3, padding=1)
        self.normalization = nn.GroupNorm(choose_group_count(channels_out), channels_out)
        self.activation = nn.SiLU()

    def forward(
        self, x: torch.Tensor, scale_shift: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        x = self.projection(x)
        x = self.normalization(x)
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.activation(x)


class ResnetBlock(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, time_dimension: int):
        super().__init__()
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_dimension, channels_out * 2))
        self.block1 = Block(channels_in, channels_out)
        self.block2 = Block(channels_out, channels_out)
        self.residual = (
            nn.Conv2d(channels_in, channels_out, 1)
            if channels_in != channels_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        projected = self.time_projection(time_embedding)
        projected = projected[:, :, None, None]
        scale_shift = projected.chunk(2, dim=1)
        hidden = self.block1(x, scale_shift)
        hidden = self.block2(hidden)
        return hidden + self.residual(x)


class Residual(nn.Module):
    def __init__(self, function: nn.Module):
        super().__init__()
        self.function = function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.function(x) + x


class PreNorm(nn.Module):
    def __init__(self, channels: int, function: nn.Module):
        super().__init__()
        self.normalization = nn.GroupNorm(1, channels)
        self.function = function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.function(self.normalization(x))


class LinearAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dimension_head: int = 32):
        super().__init__()
        hidden = heads * dimension_head
        self.heads = heads
        self.dimension_head = dimension_head
        self.to_qkv = nn.Conv2d(channels, hidden * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv2d(hidden, channels, 1), nn.GroupNorm(1, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        q, k, value = self.to_qkv(x).chunk(3, dim=1)
        q = q.reshape(batch, self.heads, self.dimension_head, height * width)
        k = k.reshape(batch, self.heads, self.dimension_head, height * width)
        value = value.reshape(batch, self.heads, self.dimension_head, height * width)
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        context = torch.einsum("bhdn,bhen->bhde", k, value)
        output = torch.einsum("bhde,bhdn->bhen", context, q)
        output = output.reshape(batch, self.heads * self.dimension_head, height, width)
        return self.to_out(output)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dimension_head: int = 32):
        super().__init__()
        hidden = heads * dimension_head
        self.heads = heads
        self.dimension_head = dimension_head
        self.scale = dimension_head**-0.5
        self.to_qkv = nn.Conv2d(channels, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        q, k, value = self.to_qkv(x).chunk(3, dim=1)
        q = q.reshape(batch, self.heads, self.dimension_head, height * width).transpose(-2, -1)
        k = k.reshape(batch, self.heads, self.dimension_head, height * width)
        value = value.reshape(batch, self.heads, self.dimension_head, height * width).transpose(-2, -1)
        attention = (q @ k) * self.scale
        attention = attention.softmax(dim=-1)
        output = attention @ value
        output = output.transpose(-2, -1).reshape(batch, self.heads * self.dimension_head, height, width)
        return self.to_out(output)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.operation = nn.Conv2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.operation(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.operation = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.operation(x)


class ConditionalUnet(nn.Module):
    """2-D U-Net whose four-pixel height represents A/C/G/T channels."""

    def __init__(
        self,
        base_dimension: int = 100,
        channel_multipliers: tuple[int, ...] = (1, 2, 4),
        input_channels: int = 1,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        time_dimension = base_dimension * 4
        self.time_embedding = nn.Sequential(
            SinusoidalPosEmb(base_dimension),
            nn.Linear(base_dimension, time_dimension),
            nn.GELU(),
            nn.Linear(time_dimension, time_dimension),
        )
        self.class_embedding = nn.Embedding(num_classes + 1, time_dimension)

        initial_dimension = base_dimension
        self.initial = nn.Conv2d(input_channels, initial_dimension, 7, padding=3)
        dimensions = [initial_dimension, *(base_dimension * m for m in channel_multipliers)]
        in_out = list(zip(dimensions[:-1], dimensions[1:]))
        self.downs = nn.ModuleList()
        for index, (channels_in, channels_out) in enumerate(in_out):
            self.downs.append(
                nn.ModuleList(
                    [
                        ResnetBlock(channels_in, channels_out, time_dimension),
                        ResnetBlock(channels_out, channels_out, time_dimension),
                        Residual(PreNorm(channels_out, LinearAttention(channels_out))),
                        Downsample(channels_out) if index < len(in_out) - 1 else nn.Identity(),
                    ]
                )
            )

        mid_dimension = dimensions[-1]
        self.mid_block1 = ResnetBlock(mid_dimension, mid_dimension, time_dimension)
        self.mid_attention = Residual(PreNorm(mid_dimension, Attention(mid_dimension)))
        self.mid_block2 = ResnetBlock(mid_dimension, mid_dimension, time_dimension)

        self.ups = nn.ModuleList()
        for index, (channels_in, channels_out) in enumerate(reversed(in_out)):
            self.ups.append(
                nn.ModuleList(
                    [
                        ResnetBlock(channels_out + channels_out, channels_in, time_dimension),
                        ResnetBlock(channels_in + channels_out, channels_in, time_dimension),
                        Residual(PreNorm(channels_in, LinearAttention(channels_in))),
                        Upsample(channels_in) if index < len(in_out) - 1 else nn.Identity(),
                    ]
                )
            )

        self.final_residual = ResnetBlock(initial_dimension * 2, initial_dimension, time_dimension)
        self.final = nn.Conv2d(initial_dimension, input_channels, 1)

    def forward(
        self, x: torch.Tensor, time: torch.Tensor, classes: torch.Tensor
    ) -> torch.Tensor:
        time_embedding = self.time_embedding(time) + self.class_embedding(classes)
        x = self.initial(x)
        residual = x.clone()
        skips: list[torch.Tensor] = []
        for block1, block2, attention, downsample in self.downs:
            x = block1(x, time_embedding)
            skips.append(x)
            x = block2(x, time_embedding)
            x = attention(x)
            skips.append(x)
            x = downsample(x)

        x = self.mid_block1(x, time_embedding)
        x = self.mid_attention(x)
        x = self.mid_block2(x, time_embedding)

        for block1, block2, attention, upsample in self.ups:
            x = torch.cat((x, skips.pop()), dim=1)
            x = block1(x, time_embedding)
            x = torch.cat((x, skips.pop()), dim=1)
            x = block2(x, time_embedding)
            x = attention(x)
            x = upsample(x)

        x = torch.cat((x, residual), dim=1)
        x = self.final_residual(x, time_embedding)
        return self.final(x)


class DiffusionSchedule:
    def __init__(self, timesteps: int, device: torch.device):
        if timesteps < 2:
            raise ValueError("timesteps 必须至少为 2。")
        self.timesteps = timesteps
        betas = torch.linspace(0.0001, 0.2, timesteps, device=device, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = alpha_bars

    def extract(self, values: torch.Tensor, time: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        return values.gather(0, time).reshape(time.shape[0], *((1,) * (len(shape) - 1)))

    def q_sample(
        self, x_start: torch.Tensor, time: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        sqrt_bar = self.extract(self.alpha_bars.sqrt(), time, x_start.shape)
        sqrt_one_minus_bar = self.extract((1.0 - self.alpha_bars).sqrt(), time, x_start.shape)
        return sqrt_bar * x_start + sqrt_one_minus_bar * noise


class EMA:
    def __init__(self, beta: float, start_step: int):
        if not 0.0 < beta < 1.0:
            raise ValueError("EMA beta 必须位于 (0, 1)。")
        self.beta = beta
        self.start_step = start_step
        self.step = 0

    @staticmethod
    def _copy(target: nn.Module, source: nn.Module) -> None:
        target.load_state_dict(source.state_dict())

    def update(self, target: nn.Module, source: nn.Module) -> None:
        if self.step < self.start_step:
            self._copy(target, source)
        else:
            with torch.no_grad():
                for target_parameter, source_parameter in zip(
                    target.parameters(), source.parameters()
                ):
                    target_parameter.data.mul_(self.beta).add_(source_parameter.data, alpha=1.0 - self.beta)
                for target_buffer, source_buffer in zip(target.buffers(), source.buffers()):
                    target_buffer.copy_(source_buffer)
        self.step += 1


def one_hot_minus_one(codes: torch.Tensor, device: torch.device) -> torch.Tensor:
    one_hot = F.one_hot(codes.to(device=device, dtype=torch.long), num_classes=4)
    one_hot = one_hot.permute(0, 2, 1).unsqueeze(1).float()
    return one_hot.mul(2.0).sub(1.0)


def training_loss(
    model: nn.Module,
    schedule: DiffusionSchedule,
    codes: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    condition_dropout: float = 0.1,
) -> torch.Tensor:
    x_start = one_hot_minus_one(codes, device)
    labels = labels.to(device=device, dtype=torch.long)
    time = torch.randint(0, schedule.timesteps, (len(codes),), device=device)
    noise = torch.randn_like(x_start)
    noised = schedule.q_sample(x_start, time, noise)
    drop = torch.rand(len(codes), device=device) < condition_dropout
    model_labels = torch.where(drop, torch.full_like(labels, NULL_CLASS), labels)
    predicted_noise = model(noised, time, model_labels)
    return F.smooth_l1_loss(predicted_noise, noise)


def autocast_context(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision == "bf16"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def reduce_mean(value: torch.Tensor, world_size: int) -> float:
    if world_size > 1:
        reduced = value.detach().clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        reduced.div_(world_size)
        return float(reduced.item())
    return float(value.detach().item())


def train_diffusion(
    model: nn.Module,
    ema_model: nn.Module,
    dataset: DNASequenceDataset,
    schedule: DiffusionSchedule,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: torch.device,
) -> int:
    if world_size > 1:
        sampler: Iterable[int] = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=False
        )
    else:
        sampler = torch.utils.data.RandomSampler(dataset)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.99, 0.99))
    ema = EMA(args.ema_beta, args.ema_start_step)
    global_step = 0
    for epoch in range(args.epochs):
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)
        model.train()
        progress = tqdm(
            loader,
            desc=f"Diffusion epoch {epoch + 1}/{args.epochs}",
            unit="batch",
            disable=rank != 0,
        )
        running_loss = 0.0
        batches = 0
        for codes, labels in progress:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.precision):
                loss = training_loss(model, schedule, codes, labels, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.2)
            optimizer.step()
            ema.update(ema_model, model.module if isinstance(model, DDP) else model)
            global_step += 1
            running_loss += reduce_mean(loss, world_size)
            batches += 1
            if rank == 0:
                progress.set_postfix(loss=f"{running_loss / batches:.5f}", step=global_step)
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        if rank == 0:
            LOGGER.info("epoch=%d mean_huber=%.6f steps=%d", epoch + 1, running_loss / max(batches, 1), global_step)
        if args.max_steps > 0 and global_step >= args.max_steps:
            break
    return global_step


def canonical_key(sequence: str) -> str:
    complement = str.maketrans("ACGT", "TGCA")
    reverse_complement = sequence.translate(complement)[::-1]
    return min(sequence, reverse_complement)


def generated_sequences_from_tensor(samples: torch.Tensor) -> list[str]:
    indices = samples[:, 0].argmax(dim=1).detach().cpu().numpy()
    return ["".join(DNA_ALPHABET[row].tolist()) for row in indices]


@torch.no_grad()
def ddim_sample_batch(
    model: nn.Module,
    schedule: DiffusionSchedule,
    labels: torch.Tensor,
    sampling_steps: int,
    guidance_scale: float,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    if sampling_steps < 2 or sampling_steps > schedule.timesteps:
        raise ValueError("sampling_steps 必须位于 [2, timesteps]。")
    batch_size = len(labels)
    x = torch.randn((batch_size, 1, 4, SEQUENCE_LENGTH), device=device)
    times = torch.linspace(schedule.timesteps - 1, 0, sampling_steps, device=device).round().long()
    model.eval()
    for index, time_value in enumerate(times):
        time = torch.full((batch_size,), int(time_value.item()), device=device, dtype=torch.long)
        null_labels = torch.full_like(labels, NULL_CLASS)
        with autocast_context(device, precision):
            conditional_noise = model(x, time, labels)
            unconditional_noise = model(x, time, null_labels)
        predicted_noise = unconditional_noise + guidance_scale * (conditional_noise - unconditional_noise)
        alpha_bar = schedule.alpha_bars[time_value].to(dtype=x.dtype)
        if index + 1 < len(times):
            previous_time = times[index + 1]
            previous_alpha_bar = schedule.alpha_bars[previous_time].to(dtype=x.dtype)
        else:
            previous_alpha_bar = torch.ones((), device=device, dtype=x.dtype)
        alpha_bar = alpha_bar.clamp(min=1e-8, max=1.0)
        previous_alpha_bar = previous_alpha_bar.clamp(min=1e-8, max=1.0)
        predicted_start = (x - (1.0 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()
        predicted_start = predicted_start.clamp(-1.0, 1.0)
        # eta=0 is the deterministic DDIM path used for the formal run.
        direction_scale = (1.0 - previous_alpha_bar).clamp(min=0.0).sqrt()
        x = previous_alpha_bar.sqrt() * predicted_start + direction_scale * predicted_noise
        if index + 1 == len(times):
            x = predicted_start
    return x


def write_rank_candidates(path: Path, rows: Sequence[tuple[str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "label"])
        writer.writerows(rows)


def generate_candidate_rows(
    model: nn.Module,
    schedule: DiffusionSchedule,
    labels: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for start in tqdm(
        range(0, len(labels), args.sample_batch_size),
        desc="DDIM sampling",
        unit="batch",
        leave=False,
    ):
        label_batch = torch.as_tensor(labels[start : start + args.sample_batch_size], device=device, dtype=torch.long)
        samples = ddim_sample_batch(
            model=model,
            schedule=schedule,
            labels=label_batch,
            sampling_steps=args.sampling_steps,
            guidance_scale=args.guidance_scale,
            device=device,
            precision=args.precision,
        )
        rows.extend((sequence, int(label)) for sequence, label in zip(generated_sequences_from_tensor(samples), label_batch.tolist()))
    return rows


def sample_exact_dataset(
    ema_model: nn.Module,
    schedule: DiffusionSchedule,
    real_sequences: Sequence[str],
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: torch.device,
    output_dir: Path,
) -> list[tuple[str, int]] | None:
    if args.sample_count <= 0 or args.sample_count % 2:
        raise ValueError("sample_count 必须是正偶数，以保证 synthetic 二分类等量。")
    sampling_dir = output_dir / "sampling_tmp"
    if rank == 0:
        sampling_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    target_per_class = args.sample_count // NUM_CLASSES
    real_keys = {canonical_key(sequence) for sequence in real_sequences} if rank == 0 else set()
    selected: dict[int, list[str]] = {0: [], 1: []}
    seen = set(real_keys)
    rng = np.random.default_rng(args.seed + 20_000)
    max_rounds = 30
    for round_index in range(max_rounds):
        if rank == 0:
            remaining = [target_per_class - len(selected[label]) for label in range(NUM_CLASSES)]
            if max(remaining) == 0:
                state = torch.tensor([0, 0, 1], device=device, dtype=torch.int64)
            else:
                # Oversample to compensate for duplicates and reverse complements.
                per_class = [max(128, int(math.ceil(max(value, 1) * 1.5))) for value in remaining]
                state = torch.tensor([per_class[0], per_class[1], 0], device=device, dtype=torch.int64)
        else:
            state = torch.zeros(3, device=device, dtype=torch.int64)
        if world_size > 1:
            dist.broadcast(state, src=0)
        if int(state[2].item()) == 1:
            break
        candidate_count = int(state[0].item() + state[1].item())
        # Every process reconstructs the same deterministic label ordering from
        # the broadcast counts, so rank-strided partitions are identical.
        per_class = [int(state[0].item()), int(state[1].item())]
        candidate_labels = np.concatenate(
            [np.full(per_class[label], label, dtype=np.int64) for label in range(NUM_CLASSES)]
        )
        round_rng = np.random.default_rng(args.seed + 10_000 + round_index)
        round_rng.shuffle(candidate_labels)
        if len(candidate_labels) != candidate_count:
            raise RuntimeError("内部 DDIM candidate label 数量错误。")
        local_labels = candidate_labels[rank::world_size]
        local_rows = generate_candidate_rows(ema_model, schedule, local_labels, args, device)
        round_path = sampling_dir / f"round_{round_index:03d}_rank_{rank:03d}.csv"
        write_rank_candidates(round_path, local_rows)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            for process_rank in range(world_size):
                path = sampling_dir / f"round_{round_index:03d}_rank_{process_rank:03d}.csv"
                with path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for row in reader:
                        label = int(row["label"])
                        sequence = row["sequence"]
                        key = canonical_key(sequence)
                        if len(selected[label]) >= target_per_class or key in seen:
                            continue
                        seen.add(key)
                        selected[label].append(sequence)
                path.unlink()
            remaining = [target_per_class - len(selected[label]) for label in range(NUM_CLASSES)]
            if round_index + 1 >= max_rounds and max(remaining) > 0:
                state = torch.tensor([remaining[0], remaining[1], 2], device=device, dtype=torch.int64)
            else:
                state = torch.tensor([remaining[0], remaining[1], int(max(remaining) == 0)], device=device, dtype=torch.int64)
        else:
            state = torch.zeros(3, device=device, dtype=torch.int64)
        if world_size > 1:
            dist.broadcast(state, src=0)
        if int(state[2].item()) == 2:
            raise RuntimeError(
                "DDIM 在 30 轮候选采样后仍未得到足量的 unique synthetic DNA；"
                f"剩余类别计数={state[:2].tolist()}。"
            )
        if int(state[2].item()) == 1:
            break

    if rank != 0:
        return None
    rows = [(sequence, label) for label in range(NUM_CLASSES) for sequence in selected[label]]
    rng.shuffle(rows)
    if len(rows) != args.sample_count:
        raise RuntimeError(f"DDIM 输出数量错误: expected={args.sample_count}, actual={len(rows)}")
    if len({canonical_key(sequence) for sequence, _ in rows}) != len(rows):
        raise RuntimeError("DDIM 输出含重复或反向互补重复序列。")
    return rows


def save_csv(path: Path, rows: Sequence[tuple[str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "label"])
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.epochs = min(args.epochs, 1)
        args.max_steps = 2 if args.max_steps < 0 else min(args.max_steps, 2)
        args.max_data_rows = 256 if args.max_data_rows < 0 else min(args.max_data_rows, 256)
        args.sample_count = min(args.sample_count, 64)
        args.sampling_steps = min(args.sampling_steps, 10)
    if args.batch_size <= 0 or args.sample_batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch-size、sample-batch-size 必须为正，num-workers 不能为负。")
    if args.epochs <= 0 or args.timesteps < 2 or args.sampling_steps < 2:
        raise ValueError("epochs、timesteps、sampling-steps 参数不合法。")

    rank, world_size, _, device = setup_distributed()
    configure_logging(rank)
    set_seed(args.seed, rank)
    output_dir = args.output_dir.expanduser().resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    try:
        frame = load_training_frame(args.input_parquet, args.max_data_rows)
        codes = encode_sequences(frame["sequence"].tolist())
        labels = frame["label"].to_numpy(dtype=np.int64)
        dataset = DNASequenceDataset(codes, labels)
        model = ConditionalUnet().to(device)
        ema_model = ConditionalUnet().to(device)
        ema_model.load_state_dict(model.state_dict())
        ema_model.eval()
        for parameter in ema_model.parameters():
            parameter.requires_grad_(False)
        if world_size > 1:
            model = DDP(model, device_ids=[device.index], output_device=device.index, broadcast_buffers=True)
        schedule = DiffusionSchedule(args.timesteps, device)
        rank_zero(rank, f"input_rows={len(frame)}, labels={frame['label'].value_counts().sort_index().to_dict()}, device={device}, world_size={world_size}")
        steps = train_diffusion(model, ema_model, dataset, schedule, args, rank, world_size, device)
        if world_size > 1:
            dist.barrier()
        rows = sample_exact_dataset(
            ema_model=ema_model,
            schedule=schedule,
            real_sequences=frame["sequence"].tolist(),
            args=args,
            rank=rank,
            world_size=world_size,
            device=device,
            output_dir=output_dir,
        )
        if rank == 0 and rows is not None:
            task_dir = output_dir / "H3K4me1"
            task_dir.mkdir(parents=True, exist_ok=True)
            synthetic_path = task_dir / "synthetic_train.csv"
            save_csv(synthetic_path, rows)
            checkpoint_path = task_dir / "diffusion_ema.pt"
            torch.save(
                {
                    "model": ema_model.state_dict(),
                    "timesteps": args.timesteps,
                    "sequence_length": SEQUENCE_LENGTH,
                    "num_classes": NUM_CLASSES,
                    "global_step": steps,
                },
                checkpoint_path,
            )
            manifest = {
                "experiment": "revised NT H3K4me1 conditional diffusion + DDIM",
                "input_parquet": str(args.input_parquet.expanduser().resolve()),
                "input_sha256": sha256_file(args.input_parquet.expanduser().resolve()),
                "input_rows": int(len(frame)),
                "input_label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()},
                "synthetic_csv": str(synthetic_path),
                "synthetic_rows": int(len(rows)),
                "synthetic_label_counts": {str(label): sum(row_label == label for _, row_label in rows) for label in range(NUM_CLASSES)},
                "training": {
                    "epochs": int(args.epochs),
                    "max_steps": int(args.max_steps),
                    "timesteps": int(args.timesteps),
                    "batch_size_per_process": int(args.batch_size),
                    "learning_rate": float(args.learning_rate),
                    "optimizer": "Adam(betas=(0.99,0.99))",
                    "loss": "smooth_l1_huber_noise_prediction",
                    "condition_dropout": 0.1,
                    "gradient_clip_norm": 0.2,
                    "ema_beta": float(args.ema_beta),
                    "ema_start_step": int(args.ema_start_step),
                    "precision": args.precision,
                    "world_size": int(world_size),
                },
                "sampling": {
                    "method": "DDIM",
                    "steps": int(args.sampling_steps),
                    "eta": 0.0,
                    "guidance_scale": float(args.guidance_scale),
                    "one_hot_alphabet": "ACGT",
                    "one_hot_mapping": "0/1 -> -1/+1",
                    "decode": "argmax over ACGT channels",
                    "excluded_real_or_reverse_complement_duplicates": True,
                },
                "smoke_test": bool(args.smoke_test),
                "checkpoint": str(checkpoint_path),
            }
            (task_dir / "diffusion_manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            LOGGER.info("saved synthetic=%s rows=%d", synthetic_path, len(rows))
        if world_size > 1:
            dist.barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGGER.exception("Diffusion/DDIM 运行失败。")
        raise
