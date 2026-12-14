#!/usr/bin/env python3
"""Train one Fold-1 label-specific H3K4me1 diffusion/DDIM generator.

This entry point reuses the paper-aligned DNA representation, U-Net/ResNet,
Huber objective, EMA implementation, and deterministic DDIM sampler from
``train_ddim_h3k4me1.py``.  Each job sees one label from Fold 1's real training
partition and can run on one device or with DDP.  Running one job for label 0
and one for label 1 therefore creates two independent generators.

The official test set and Fold 1 validation rows are never used to optimize a
generator or steer sampling.  Sampling rejects only Fold 1 training sequences;
the merge stage later performs a read-only overlap audit against all real data.
Epoch checkpoints make a long PPU run resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from sklearn.model_selection import KFold
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_ddim_h3k4me1 as base  # noqa: E402


LOGGER = logging.getLogger("ddim_h3k4me1_label_generator")
EXPECTED_REAL_TRAIN_ROWS = 30_000
EXPECTED_REAL_TEST_ROWS = 3_000
EXPECTED_NUM_FOLDS = 4
EXPECTED_FOLD_TRAIN_ROWS = 22_500
EXPECTED_FOLD_VALIDATION_ROWS = 7_500
EXPECTED_SYNTHETIC_ROWS_PER_LABEL = 15_000


def unwrap_parallel_model(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, (DDP, torch.nn.DataParallel)):
        return model.module
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", type=int, choices=(0, 1), required=True)
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--num-folds", type=int, default=4)
    parser.add_argument("--fold-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-batch-size", type=int, default=16)
    parser.add_argument("--sample-count", type=int, default=15_000)
    parser.add_argument("--sampling-steps", type=int, default=10)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--ema-beta", type=float, default=0.999)
    parser.add_argument("--ema-start-step", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-every-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-data-rows", type=int, default=-1)
    parser.add_argument("--max-test-rows", type=int, default=-1)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def configure_logging(rank: int) -> None:
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s | rank={rank} | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_protocol_data(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    max_train_rows = args.max_data_rows if args.smoke_test else -1
    max_test_rows = args.max_test_rows if args.smoke_test else -1
    real_pool = base.load_training_frame(args.input_parquet, max_train_rows)
    fixed_test = base.load_training_frame(args.test_parquet, max_test_rows)
    if not args.smoke_test:
        if len(real_pool) != EXPECTED_REAL_TRAIN_ROWS:
            raise ValueError(
                f"正式 real train 必须为 {EXPECTED_REAL_TRAIN_ROWS} 行，实际 {len(real_pool)}。"
            )
        if len(fixed_test) != EXPECTED_REAL_TEST_ROWS:
            raise ValueError(
                f"正式 real test 必须为 {EXPECTED_REAL_TEST_ROWS} 行，实际 {len(fixed_test)}。"
            )
    if args.num_folds != EXPECTED_NUM_FOLDS:
        raise ValueError("本实验固定为 4-fold。")
    if not 0 <= args.fold_id < args.num_folds:
        raise ValueError("fold-id 必须位于 [0, num-folds)。")
    splitter = KFold(
        n_splits=args.num_folds, shuffle=True, random_state=args.fold_seed
    )
    train_indices, validation_indices = list(
        splitter.split(np.arange(len(real_pool)))
    )[args.fold_id]
    if not args.smoke_test and (
        len(train_indices) != EXPECTED_FOLD_TRAIN_ROWS
        or len(validation_indices) != EXPECTED_FOLD_VALIDATION_ROWS
    ):
        raise RuntimeError("Fold 1 的 real train/validation 行数不是 22500/7500。")
    fold_train = real_pool.iloc[train_indices].reset_index(drop=True)
    label_train = fold_train.loc[fold_train["label"].eq(args.label)].reset_index(
        drop=True
    )
    if len(label_train) < 2:
        raise ValueError(f"Fold 1 label {args.label} 的训练样本不足。")
    return real_pool, fixed_test, label_train, train_indices, validation_indices


def checkpoint_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "input_parquet": str(args.input_parquet.expanduser().resolve()),
        "test_parquet": str(args.test_parquet.expanduser().resolve()),
        "input_sha256": str(getattr(args, "input_sha256", "")),
        "test_sha256": str(getattr(args, "test_sha256", "")),
        "fold_training_indices_sha256": str(
            getattr(args, "fold_training_indices_sha256", "")
        ),
        "label": int(args.label),
        "fold_id": int(args.fold_id),
        "num_folds": int(args.num_folds),
        "fold_seed": int(args.fold_seed),
        "epochs": int(args.epochs),
        "timesteps": int(args.timesteps),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "ema_beta": float(args.ema_beta),
        "ema_start_step": int(args.ema_start_step),
        "precision": str(args.precision),
        "seed": int(args.seed),
    }


def atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_training_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: base.EMA,
    sampler_generator: torch.Generator,
    completed_epochs: int,
    global_step: int,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    model_to_save = unwrap_parallel_model(model)
    payload: dict[str, Any] = {
        "config": checkpoint_config(args),
        "model": model_to_save.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "ema_step": int(ema.step),
        "completed_epochs": int(completed_epochs),
        "global_step": int(global_step),
        "sampler_generator_state": sampler_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
    }
    if torch.cuda.is_available():
        try:
            payload["device_rng_state"] = torch.cuda.get_rng_state(device)
        except RuntimeError:
            LOGGER.warning("当前 PPU 无法导出设备 RNG 状态；其余 checkpoint 仍可恢复。")
    atomic_torch_save(payload, path)


def restore_training_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: base.EMA,
    sampler_generator: torch.Generator,
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("config") != checkpoint_config(args):
        raise RuntimeError(f"checkpoint 配置与当前参数不一致：{path}")
    model.load_state_dict(checkpoint["model"])
    ema_model.load_state_dict(checkpoint["ema_model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    ema.step = int(checkpoint["ema_step"])
    sampler_generator.set_state(checkpoint["sampler_generator_state"].cpu())
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    np.random.set_state(checkpoint["numpy_rng_state"])
    completed_epochs = int(checkpoint["completed_epochs"])
    global_step = int(checkpoint["global_step"])
    if torch.cuda.is_available():
        if world_size > 1:
            # A single-device checkpoint has only one accelerator RNG stream.
            # Give every resumed DDP rank a deterministic, distinct stream.
            torch.cuda.manual_seed(args.seed + args.label * 1_000 + global_step + rank)
        elif "device_rng_state" in checkpoint:
            torch.cuda.set_rng_state(checkpoint["device_rng_state"], device=device)
        elif "device_rng_states" in checkpoint and checkpoint["device_rng_states"]:
            # Backward compatibility with checkpoints written by the original
            # single-device implementation.
            torch.cuda.set_rng_state(checkpoint["device_rng_states"][0], device=device)
    return completed_epochs, global_step


def train_label_diffusion(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    dataset: base.DNASequenceDataset,
    schedule: base.DiffusionSchedule,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_path: Path,
    rank: int,
    world_size: int,
) -> tuple[int, int]:
    sampler_generator = torch.Generator(device="cpu")
    sampler_generator.manual_seed(args.seed + args.label * 1_000)
    if args.batch_size % world_size:
        raise ValueError(
            f"全局 batch-size={args.batch_size} 不能被 world-size={world_size} 整除。"
        )
    per_process_batch_size = args.batch_size // world_size
    if world_size > 1:
        sampler: RandomSampler | DistributedSampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed + args.label * 1_000,
            drop_last=False,
        )
    else:
        sampler = RandomSampler(dataset, generator=sampler_generator)
    loader = DataLoader(
        dataset,
        batch_size=per_process_batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, betas=(0.99, 0.99)
    )
    ema = base.EMA(args.ema_beta, args.ema_start_step)
    start_epoch = 0
    global_step = 0
    if args.resume and checkpoint_path.is_file():
        model_to_restore = unwrap_parallel_model(model)
        start_epoch, global_step = restore_training_checkpoint(
            checkpoint_path,
            model=model_to_restore,
            ema_model=ema_model,
            optimizer=optimizer,
            ema=ema,
            sampler_generator=sampler_generator,
            args=args,
            device=device,
            rank=rank,
            world_size=world_size,
        )
        if rank == 0:
            LOGGER.info(
                "从 checkpoint 恢复：label=%d completed_epochs=%d global_step=%d",
                args.label,
                start_epoch,
                global_step,
            )

    for epoch in range(start_epoch, args.epochs):
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)
        model.train()
        progress = tqdm(
            loader,
            desc=f"label{args.label} diffusion epoch {epoch + 1}/{args.epochs}",
            unit="batch",
            disable=rank != 0,
        )
        running_loss = 0.0
        batches = 0
        for codes, labels in progress:
            optimizer.zero_grad(set_to_none=True)
            with base.autocast_context(device, args.precision):
                loss = base.training_loss(model, schedule, codes, labels, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.2)
            optimizer.step()
            model_for_ema = unwrap_parallel_model(model)
            ema.update(ema_model, model_for_ema)
            global_step += 1
            running_loss += float(loss.detach().item())
            batches += 1
            if rank == 0:
                progress.set_postfix(
                    loss=f"{running_loss / batches:.5f}", step=global_step
                )
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        completed_epochs = epoch + 1
        epoch_stats = torch.tensor(
            [running_loss, float(batches)], device=device, dtype=torch.float32
        )
        if world_size > 1:
            dist.all_reduce(epoch_stats, op=dist.ReduceOp.SUM)
        mean_loss = float(epoch_stats[0].item() / max(epoch_stats[1].item(), 1.0))
        if rank == 0:
            LOGGER.info(
                "label=%d epoch=%d mean_huber=%.6f steps=%d world_size=%d",
                args.label,
                completed_epochs,
                mean_loss,
                global_step,
                world_size,
            )
        if (
            completed_epochs % args.checkpoint_every_epochs == 0
            or completed_epochs == args.epochs
            or (args.max_steps > 0 and global_step >= args.max_steps)
        ):
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                save_training_checkpoint(
                    checkpoint_path,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    ema=ema,
                    sampler_generator=sampler_generator,
                    completed_epochs=completed_epochs,
                    global_step=global_step,
                    args=args,
                    device=device,
                )
            if world_size > 1:
                dist.barrier()
        if args.max_steps > 0 and global_step >= args.max_steps:
            return completed_epochs, global_step
    return args.epochs, global_step


def sample_single_label(
    ema_model: torch.nn.Module,
    schedule: base.DiffusionSchedule,
    forbidden_sequences: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    rank: int,
    world_size: int,
) -> list[tuple[str, int]] | None:
    target = int(args.sample_count)
    if target <= 0:
        raise ValueError("sample-count 必须为正数。")
    sampling_dir = output_dir / "sampling_tmp"
    if rank == 0:
        sampling_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    seen = (
        {
            base.canonical_key(sequence)
            for sequence in tqdm(
                forbidden_sequences,
                desc=f"label{args.label} 构建真实序列 deny-list",
                unit="seq",
                leave=False,
            )
        }
        if rank == 0
        else set()
    )
    selected: list[str] = []
    base.set_seed(args.seed + args.label * 1_000 + 20_000, rank)
    for round_index in range(30):
        if rank == 0:
            remaining = target - len(selected)
            candidate_count = (
                0 if remaining <= 0 else max(128, int(math.ceil(remaining * 1.5)))
            )
            state = torch.tensor(
                [candidate_count, int(remaining <= 0)],
                device=device,
                dtype=torch.int64,
            )
        else:
            state = torch.zeros(2, device=device, dtype=torch.int64)
        if world_size > 1:
            dist.broadcast(state, src=0)
        if int(state[1].item()) == 1:
            break
        candidate_count = int(state[0].item())
        candidate_labels = np.full(candidate_count, args.label, dtype=np.int64)[
            rank::world_size
        ]
        candidates = base.generate_candidate_rows(
            ema_model, schedule, candidate_labels, args, device
        )
        round_path = sampling_dir / (
            f"label{args.label}_round_{round_index:03d}_rank_{rank:03d}.csv"
        )
        base.write_rank_candidates(round_path, candidates)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            for process_rank in range(world_size):
                process_path = sampling_dir / (
                    f"label{args.label}_round_{round_index:03d}_rank_{process_rank:03d}.csv"
                )
                candidate_frame = pd.read_csv(process_path)
                for sequence, label in candidate_frame[["sequence", "label"]].itertuples(
                    index=False, name=None
                ):
                    if int(label) != args.label:
                        raise RuntimeError("单标签 DDIM 返回了错误标签。")
                    key = base.canonical_key(str(sequence))
                    if key in seen:
                        continue
                    seen.add(key)
                    selected.append(str(sequence))
                    if len(selected) == target:
                        break
                process_path.unlink()
                if len(selected) == target:
                    # Remaining rank files are still removed before the next barrier.
                    for later_rank in range(process_rank + 1, world_size):
                        later_path = sampling_dir / (
                            f"label{args.label}_round_{round_index:03d}_rank_{later_rank:03d}.csv"
                        )
                        later_path.unlink()
                    break
            remaining = target - len(selected)
            status = 1 if remaining == 0 else (2 if round_index == 29 else 0)
            state = torch.tensor([remaining, status], device=device, dtype=torch.int64)
        else:
            state = torch.zeros(2, device=device, dtype=torch.int64)
        if world_size > 1:
            dist.broadcast(state, src=0)
        if int(state[1].item()) == 2:
            raise RuntimeError(
                f"label {args.label} 在 30 轮后仍缺少 {int(state[0].item())} 条 unique DNA。"
            )
        if int(state[1].item()) == 1:
            break
        if world_size > 1:
            dist.barrier()
    if rank != 0:
        return None
    if len(selected) != target:
        raise RuntimeError(
            f"label {args.label} 在 30 轮后仅获得 {len(selected)}/{target} 条 unique DNA。"
        )
    return [(sequence, args.label) for sequence in selected]


def validate_args(args: argparse.Namespace) -> None:
    if args.smoke_test:
        args.epochs = min(args.epochs, 1)
        args.max_steps = 2 if args.max_steps < 0 else min(args.max_steps, 2)
        args.max_data_rows = (
            256 if args.max_data_rows < 0 else min(args.max_data_rows, 256)
        )
        args.max_test_rows = (
            128 if args.max_test_rows < 0 else min(args.max_test_rows, 128)
        )
        args.sample_count = min(args.sample_count, 8)
        args.sampling_steps = min(args.sampling_steps, 4)
        args.sample_batch_size = min(args.sample_batch_size, 4)
    if args.batch_size <= 0 or args.sample_batch_size <= 0:
        raise ValueError("batch-size 与 sample-batch-size 必须为正。")
    if args.num_workers < 0 or args.checkpoint_every_epochs <= 0:
        raise ValueError("num-workers/checkpoint-every-epochs 参数不合法。")
    if args.epochs <= 0 or args.timesteps < 2:
        raise ValueError("epochs/timesteps 参数不合法。")
    if not 2 <= args.sampling_steps <= args.timesteps:
        raise ValueError("sampling-steps 必须位于 [2, timesteps]。")
    if not args.smoke_test and args.sample_count != EXPECTED_SYNTHETIC_ROWS_PER_LABEL:
        raise ValueError("正式运行每个标签固定生成 15,000 条。")


def main() -> None:
    args = parse_args()
    validate_args(args)
    rank, world_size, _, device = base.setup_distributed()
    configure_logging(rank)
    generator_seed = args.seed + args.label * 1_000
    base.set_seed(generator_seed, rank)
    output_dir = args.output_dir.expanduser().resolve()
    try:
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()
        success_path = output_dir / "SUCCESS"
        manifest_path = output_dir / "generation_manifest.json"
        synthetic_path = output_dir / "synthetic_train.csv"
        reuse_complete = False
        if rank == 0 and success_path.is_file() and manifest_path.is_file() and synthetic_path.is_file():
            existing = pd.read_csv(synthetic_path)
            reuse_complete = bool(
                len(existing) == args.sample_count
                and existing["label"].astype(int).eq(args.label).all()
            )
        reuse_state = torch.tensor(
            [int(reuse_complete)], device=device, dtype=torch.int64
        )
        if world_size > 1:
            dist.broadcast(reuse_state, src=0)
        if int(reuse_state.item()) == 1:
            if rank == 0:
                LOGGER.info("label %d 已完成，复用 %s", args.label, output_dir)
            return

        (
            real_pool,
            fixed_test,
            label_train,
            train_indices,
            validation_indices,
        ) = load_protocol_data(args)
        args.input_sha256 = base.sha256_file(args.input_parquet.expanduser().resolve())
        args.test_sha256 = base.sha256_file(args.test_parquet.expanduser().resolve())
        args.fold_training_indices_sha256 = json_sha256(
            train_indices.astype(int).tolist()
        )
        codes = base.encode_sequences(label_train["sequence"].tolist())
        labels = label_train["label"].to_numpy(dtype=np.int64)
        dataset = base.DNASequenceDataset(codes, labels)
        visible_device_count = torch.cuda.device_count() if device.type == "cuda" else 1
        core_model = base.ConditionalUnet().to(device)
        model: torch.nn.Module = core_model
        if world_size > 1:
            model = DDP(
                core_model,
                device_ids=[device.index],
                output_device=device.index,
                broadcast_buffers=True,
            )
        elif visible_device_count > 1:
            model = torch.nn.DataParallel(
                core_model,
                device_ids=list(range(visible_device_count)),
                output_device=0,
            )
        ema_model = base.ConditionalUnet().to(device)
        model_for_ema = unwrap_parallel_model(model)
        ema_model.load_state_dict(model_for_ema.state_dict())
        ema_model.eval()
        for parameter in ema_model.parameters():
            parameter.requires_grad_(False)
        schedule = base.DiffusionSchedule(args.timesteps, device)
        checkpoint_path = output_dir / "checkpoint_last.pt"
        if rank == 0:
            LOGGER.info(
                "label=%d fold=1 label_train_rows=%d fold_train_rows=%d "
                "fold_validation_rows=%d fixed_test_rows=%d device=%s "
                "world_size=%d data_parallel_devices=%d global_batch_size=%d "
                "per_process_batch_size=%d",
                args.label,
                len(label_train),
                len(train_indices),
                len(validation_indices),
                len(fixed_test),
                device,
                world_size,
                visible_device_count if world_size == 1 else 1,
                args.batch_size,
                args.batch_size // world_size,
            )
        completed_epochs, global_step = train_label_diffusion(
            model,
            ema_model,
            dataset,
            schedule,
            args,
            device,
            checkpoint_path,
            rank,
            world_size,
        )
        sampling_model: torch.nn.Module = ema_model
        if world_size == 1 and visible_device_count > 1:
            sampling_model = torch.nn.DataParallel(
                ema_model,
                device_ids=list(range(visible_device_count)),
                output_device=0,
            )
        rows = sample_single_label(
            sampling_model,
            schedule,
            real_pool.iloc[train_indices]["sequence"].tolist(),
            args,
            device,
            output_dir,
            rank,
            world_size,
        )
        if rank == 0:
            if rows is None:
                raise RuntimeError("rank 0 未收到 DDIM synthetic 结果。")
            base.save_csv(synthetic_path, rows)
            final_model_path = output_dir / "diffusion_ema.pt"
            atomic_torch_save(
                {
                    "model": ema_model.state_dict(),
                    "timesteps": int(args.timesteps),
                    "sequence_length": base.SEQUENCE_LENGTH,
                    "num_classes": base.NUM_CLASSES,
                    "generator_label": int(args.label),
                    "completed_epochs": int(completed_epochs),
                    "global_step": int(global_step),
                },
                final_model_path,
            )
            manifest = {
                "status": "complete",
                "experiment": "revised NT H3K4me1 Fold-1 label-specific diffusion + DDIM",
                "generator_label": int(args.label),
                "generator_seed": int(generator_seed),
                "generator_training_fold_zero_based": int(args.fold_id),
                "generator_training_fold_one_based": int(args.fold_id + 1),
                "num_folds": int(args.num_folds),
                "fold_seed": int(args.fold_seed),
                "raw_train": str(args.input_parquet.expanduser().resolve()),
                "raw_test": str(args.test_parquet.expanduser().resolve()),
                "raw_train_sha256": args.input_sha256,
                "raw_test_sha256": args.test_sha256,
                "real_training_pool_rows": int(len(real_pool)),
                "fixed_test_rows": int(len(fixed_test)),
                "fold_training_rows": int(len(train_indices)),
                "fold_validation_rows_excluded": int(len(validation_indices)),
                "fold_training_indices_sha256": args.fold_training_indices_sha256,
                "fold_validation_indices_sha256": json_sha256(
                    validation_indices.astype(int).tolist()
                ),
                "label_training_rows": int(len(label_train)),
                "synthetic_csv": str(synthetic_path),
                "synthetic_rows": int(len(rows)),
                "synthetic_label_counts": {str(args.label): int(len(rows))},
                "model": str(final_model_path),
                "model_sha256": base.sha256_file(final_model_path),
                "checkpoint": str(checkpoint_path),
                "training": {
                    "epochs": int(completed_epochs),
                    "global_step": int(global_step),
                    "timesteps": int(args.timesteps),
                    "batch_size": int(args.batch_size),
                    "batch_size_scope": "global",
                    "batch_size_per_process": int(args.batch_size // world_size),
                    "world_size": int(world_size),
                    "data_parallel_devices": int(
                        visible_device_count if world_size == 1 else 1
                    ),
                    "learning_rate": float(args.learning_rate),
                    "optimizer": "Adam(betas=(0.99,0.99))",
                    "loss": "smooth_l1_huber_noise_prediction",
                    "condition_dropout": 0.1,
                    "gradient_clip_norm": 0.2,
                    "ema_beta": float(args.ema_beta),
                    "ema_start_step": int(args.ema_start_step),
                    "precision": str(args.precision),
                },
                "sampling": {
                    "method": "DDIM",
                    "steps": int(args.sampling_steps),
                    "eta": 0.0,
                    "guidance_scale": float(args.guidance_scale),
                    "world_size": int(world_size),
                    "data_parallel_devices": int(
                        visible_device_count if world_size == 1 else 1
                    ),
                    "one_hot_mapping": "ACGT one-hot 0/1 -> -1/+1",
                    "unique_and_reverse_complement_unique": True,
                    "excluded_fold_one_real_training_rows": True,
                    "validation_and_fixed_test_did_not_steer_sampling": True,
                },
                "smoke_test": bool(args.smoke_test),
            }
            temporary_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
            temporary_manifest.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_manifest, manifest_path)
            success_path.write_text("completed\n", encoding="utf-8")
            LOGGER.info(
                "label %d DDIM 完成：train=%d synthetic=%d world_size=%d",
                args.label,
                len(label_train),
                len(rows),
                world_size,
            )
        if world_size > 1:
            dist.barrier()
    finally:
        base.cleanup_distributed()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGGER.exception("单标签 Diffusion/DDIM 运行失败。")
        raise
