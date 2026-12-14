#!/usr/bin/env python3
"""Fold-isolated VQ-VAE augmentation followed by DNABERT-2 NT CV.

The script deliberately keeps VQ-VAE fitting and sequence generation inside one
fold worker.  The VQ-VAE dataset is the training partition produced by the
same four-fold split that is later consumed by the existing DNABERT-2 KFold
engine.  The engine is called once per worker with exactly one selected fold,
so the held-out partition is never augmented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DATA = (
    REPO_ROOT
    / "data"
    / "processed_benchmark"
    / "NT_revised_only_dnabert2"
    / "enhancers"
)
DEFAULT_RAW_DATA = REPO_ROOT / "data" / "NT" / "enhancers"
DEFAULT_MODEL = REPO_ROOT / "compared_models" / "models" / "DNABERT_2" / "weights" / "DNABERT-2-117M"
DEFAULT_ENGINE = REPO_ROOT / "compared_models" / "models" / "DNABERT_2" / "finetune" / "train_ddim_nt_kfold.py"
DEFAULT_SYNTHETIC_ROOT = REPO_ROOT / "data" / "VQ_VAE_synthetic"
DEFAULT_COMBINED_ROOT = REPO_ROOT / "data" / "VQ_VAE_NT_real_plus_synthetic_kfold_dnabert2"
DEFAULT_DOWNSTREAM_ROOT = REPO_ROOT / "analysis_results" / "vqvae_dnabert2_revised_nt_enhancers_cv4_seed42_lr1e-4_bs64"

BASE_ORDER = "ACGT"
BASE_TO_INDEX = {base: index for index, base in enumerate(BASE_ORDER)}
DNA_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write deterministic, human-readable JSON after creating its parent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_path, path)


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    """Hash a JSON-compatible object with stable serialization."""
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def set_all_seeds(seed: int) -> None:
    """Set all available RNGs used by data preparation and VQ-VAE."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonical_sequence_key(sequence: str) -> str:
    """Treat a sequence and its reverse complement as the same DNA example."""
    normalized = sequence.strip().upper()
    reverse_complement = normalized.translate(DNA_COMPLEMENT)[::-1]
    return min(normalized, reverse_complement)


def normalize_frame(frame: pd.DataFrame, path: Path, expected_length: Optional[int] = None) -> pd.DataFrame:
    """Validate and normalize a revised-NT two-column CSV."""
    required = {"sequence", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺少列：{sorted(missing)}")
    normalized = frame.loc[:, ["sequence", "label"]].copy()
    normalized["sequence"] = normalized["sequence"].astype(str).str.strip().str.upper()
    if normalized["sequence"].isna().any() or (normalized["sequence"] == "").any():
        raise ValueError(f"{path} 含空序列。")
    lengths = normalized["sequence"].str.len()
    if lengths.nunique() != 1:
        raise ValueError(f"{path} 序列长度不一致：{lengths.value_counts().to_dict()}")
    sequence_length = int(lengths.iloc[0])
    if expected_length is not None and sequence_length != expected_length:
        raise ValueError(
            f"{path} 序列长度为 {sequence_length}，预期 {expected_length}。"
        )
    invalid_bases = sorted(
        {
            base
            for sequence in normalized["sequence"]
            for base in set(sequence)
            if base not in BASE_TO_INDEX
        }
    )
    if invalid_bases:
        raise ValueError(f"{path} 含非 A/C/G/T 碱基：{invalid_bases}")
    numeric_labels = pd.to_numeric(normalized["label"], errors="raise")
    if numeric_labels.isna().any() or not np.all(np.equal(numeric_labels, numeric_labels.astype(int))):
        raise ValueError(f"{path} 的 label 必须是整数。")
    normalized["label"] = numeric_labels.astype(int)
    if sorted(normalized["label"].unique().tolist()) != [0, 1]:
        raise ValueError(
            f"{path} 的 label 必须同时包含 0 和 1，实际为 "
            f"{sorted(normalized['label'].unique().tolist())}。"
        )
    return normalized.reset_index(drop=True)


def load_revised_nt_data(processed_dir: Path, raw_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load the project's verified processed revised-NT CSVs.

    The PPU image intentionally does not depend on pyarrow.  The processed
    CSVs are the project's DNABERT-2 revised-NT conversion; raw parquet paths
    are checked and recorded for provenance but are not re-parsed in the
    training container.
    """
    processed_dir = processed_dir.expanduser().resolve()
    raw_dir = raw_dir.expanduser().resolve()
    paths = {name: processed_dir / f"{name}.csv" for name in ("train", "dev", "test")}
    if any(not path.is_file() for path in paths.values()):
        missing = [str(path) for path in paths.values() if not path.is_file()]
        raise FileNotFoundError(f"缺少 revised NT processed CSV：{missing}")
    raw_paths = {name: raw_dir / f"{name}.parquet" for name in ("train", "test")}
    raw_presence = {name: path.is_file() for name, path in raw_paths.items()}

    train = pd.read_csv(paths["train"])
    dev = pd.read_csv(paths["dev"])
    test = pd.read_csv(paths["test"])
    train = normalize_frame(train, paths["train"])
    expected_length = int(train["sequence"].str.len().iloc[0])
    dev = normalize_frame(dev, paths["dev"], expected_length)
    test = normalize_frame(test, paths["test"], expected_length)

    provenance = {
        "processed_dir": str(processed_dir),
        "processed_files": {
            name: {
                "path": str(path),
                "rows": int(len(train if name == "train" else dev if name == "dev" else test)),
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
        },
        "raw_dir": str(raw_dir),
        "raw_files": {
            name: {
                "path": str(path),
                "exists": raw_presence[name],
                "sha256": sha256_file(path) if raw_presence[name] else None,
            }
            for name, path in raw_paths.items()
        },
        "sequence_length": expected_length,
        "pool_definition": "processed train.csv followed by processed dev.csv",
    }
    return train, dev, test, provenance


def one_hot_encode_sequences(sequences: Sequence[str]) -> Tensor:
    """Convert strings to float32 tensors with the requested shape (N, L, 4)."""
    if not sequences:
        raise ValueError("不能对空序列集合进行 one-hot 编码。")
    length = len(sequences[0])
    indices = np.empty((len(sequences), length), dtype=np.int64)
    for row_index, sequence in enumerate(sequences):
        if len(sequence) != length:
            raise ValueError("one-hot 输入序列长度不一致。")
        indices[row_index] = [BASE_TO_INDEX[base] for base in sequence]
    encoded = np.zeros((len(sequences), length, 4), dtype=np.float32)
    row_indices = np.arange(len(sequences))[:, None]
    position_indices = np.arange(length)[None, :]
    encoded[row_indices, position_indices, indices] = 1.0
    return torch.from_numpy(encoded)


class OneHotSequenceDataset(Dataset[Tensor]):
    """In-memory one-hot dataset; each item is one (L, 4) tensor."""

    def __init__(self, frame: pd.DataFrame):
        self.sequences = frame["sequence"].tolist()
        self.one_hot = one_hot_encode_sequences(self.sequences)

    def __len__(self) -> int:
        return int(self.one_hot.shape[0])

    def __getitem__(self, index: int) -> Tensor:
        return self.one_hot[index]


class ResidualBlock(nn.Module):
    """The two-convolution residual block used by the VQ-VAE stack."""

    def __init__(self, channels: int, residual_hidden: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, residual_hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(residual_hidden, channels, kernel_size=1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + self.block(inputs)


class ResidualStack(nn.Module):
    """A fixed stack of two residual blocks."""

    def __init__(self, channels: int, residual_hidden: int, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.Sequential(
            *(ResidualBlock(channels, residual_hidden) for _ in range(num_blocks))
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return F.relu(self.blocks(inputs))


class VectorQuantizerEMA(nn.Module):
    """EMA-updated VQ codebook with straight-through quantization."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float,
        decay: float,
        epsilon: float = 1e-5,
    ):
        super().__init__()
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay 必须位于 (0, 1)。")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon
        self.register_buffer("embedding", torch.randn(num_embeddings, embedding_dim))
        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_weight", self.embedding.clone())

    def forward(self, inputs: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        # Inputs arrive as (B, embedding_dim, latent_length).
        if inputs.ndim != 3 or inputs.shape[1] != self.embedding_dim:
            raise ValueError(
                "VectorQuantizerEMA 输入应为 "
                f"(B,{self.embedding_dim},T)，实际为 {tuple(inputs.shape)}"
            )
        input_shape = inputs.shape
        channels_last = inputs.permute(0, 2, 1).contiguous()
        flat_inputs = channels_last.reshape(-1, self.embedding_dim)

        # Do not materialize either (B*T, 512) one-hot encodings or the full
        # distance matrix on PPU.  The argmin is non-differentiable, so it is
        # safe to compute it in small chunks and then gather the embeddings.
        with torch.no_grad():
            embedding_norm = self.embedding.pow(2).sum(dim=1)
            encoding_chunks = []
            for flat_chunk in flat_inputs.detach().split(4096, dim=0):
                distances = (
                    flat_chunk.pow(2).sum(dim=1, keepdim=True)
                    + embedding_norm
                    - 2.0 * flat_chunk @ self.embedding.t()
                )
                encoding_chunks.append(torch.argmin(distances, dim=1))
            encoding_indices = torch.cat(encoding_chunks, dim=0)
        quantized_flat = F.embedding(encoding_indices, self.embedding)

        if self.training:
            with torch.no_grad():
                cluster_size = torch.bincount(
                    encoding_indices, minlength=self.num_embeddings
                ).to(flat_inputs.dtype)
                embedding_sum = torch.zeros_like(self.ema_weight)
                embedding_sum.index_add_(0, encoding_indices, flat_inputs.detach())
                self.ema_cluster_size.mul_(self.decay).add_(
                    cluster_size, alpha=1.0 - self.decay
                )
                self.ema_weight.mul_(self.decay).add_(
                    embedding_sum, alpha=1.0 - self.decay
                )
                total_count = self.ema_cluster_size.sum()
                smoothed_cluster_size = (
                    (self.ema_cluster_size + self.epsilon)
                    / (total_count + self.num_embeddings * self.epsilon)
                    * total_count
                )
                self.embedding.copy_(self.ema_weight / smoothed_cluster_size.unsqueeze(1))

        quantized_flat = flat_inputs + (quantized_flat - flat_inputs).detach()
        quantized = quantized_flat.view_as(channels_last).permute(0, 2, 1).contiguous()
        commitment_loss = self.commitment_cost * F.mse_loss(
            quantized.detach(), inputs
        )
        cluster_size = torch.bincount(
            encoding_indices, minlength=self.num_embeddings
        ).to(flat_inputs.dtype)
        avg_probs = cluster_size / encoding_indices.numel()
        perplexity = torch.exp(
            -(avg_probs * (avg_probs + 1e-10).log()).sum()
        )
        return quantized, commitment_loss, perplexity, encoding_indices


class VQVAE(nn.Module):
    """1-D DNA VQ-VAE: two stride-2/k4 convolutions plus two residual blocks."""

    def __init__(
        self,
        hidden: int = 256,
        embedding_dim: int = 64,
        num_embeddings: int = 512,
        commitment_cost: float = 0.25,
        decay: float = 0.999,
        residual_hidden: int = 64,
    ):
        super().__init__()
        if hidden % 2:
            raise ValueError("hidden 必须可以被 2 整除。")
        half_hidden = hidden // 2
        self.config = {
            "input_shape": ["L", 4],
            "architecture": "1D convolutional DNA VQ-VAE",
            "encoder_stride": 2,
            "encoder_kernel_size": 4,
            "decoder_stride": 2,
            "decoder_kernel_size": 4,
            "num_stride2_layers": 2,
            "num_residual_blocks": 2,
            "hidden": hidden,
            "residual_hidden": residual_hidden,
            "embedding_dim": embedding_dim,
            "num_embeddings": num_embeddings,
            "commitment_cost": commitment_cost,
            "ema_decay": decay,
        }
        self.encoder = nn.Sequential(
            nn.Conv1d(4, half_hidden, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(half_hidden, hidden, kernel_size=4, stride=2, padding=1),
            ResidualStack(hidden, residual_hidden, num_blocks=2),
            nn.Conv1d(hidden, embedding_dim, kernel_size=1),
        )
        self.quantizer = VectorQuantizerEMA(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            commitment_cost=commitment_cost,
            decay=decay,
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(embedding_dim, hidden, kernel_size=3, padding=1),
            ResidualStack(hidden, residual_hidden, num_blocks=2),
            nn.ConvTranspose1d(hidden, half_hidden, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(half_hidden, 4, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, inputs: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        # Public data shape is (B, L, 4); Conv1d uses (B, 4, L).
        if inputs.ndim != 3 or inputs.shape[-1] != 4:
            raise ValueError(f"VQ-VAE 输入必须是 (B, L, 4)，实际为 {tuple(inputs.shape)}")
        channels_first = inputs.permute(0, 2, 1).contiguous()
        latent = self.encoder(channels_first)
        quantized, vq_loss, perplexity, indices = self.quantizer(latent)
        reconstruction = self.decoder(quantized)
        if reconstruction.shape[-1] != channels_first.shape[-1]:
            raise RuntimeError(
                "VQ-VAE 解码长度改变："
                f"{channels_first.shape[-1]} -> {reconstruction.shape[-1]}"
            )
        return reconstruction, vq_loss, perplexity, indices

    @torch.no_grad()
    def initialize_codebook(
        self,
        dataset: OneHotSequenceDataset,
        batch_size: int,
        device: torch.device,
        seed: int,
        max_latent_vectors: int = 16384,
    ) -> None:
        """Initialize EMA centroids from random encoder latents of this fold only.

        A randomly initialized convolutional encoder starts with a much smaller
        latent scale than a unit-scale random codebook.  Sampling initial
        centroids from the fold's own latent distribution prevents every token
        from selecting one code before EMA updates begin.  This is initialization
        only; subsequent codebook updates still use VectorQuantizerEMA with the
        requested decay of 0.999.
        """
        loader = DataLoader(
            dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed),
        )
        was_training = self.training
        self.eval()
        latent_vectors: List[Tensor] = []
        collected = 0
        for batch in loader:
            channels_first = batch.to(device, non_blocking=True).permute(0, 2, 1).contiguous()
            latent = self.encoder(channels_first).permute(0, 2, 1).reshape(-1, self.quantizer.embedding_dim)
            latent_vectors.append(latent.cpu())
            collected += int(latent.shape[0])
            if collected >= max_latent_vectors:
                break
        if not latent_vectors:
            raise RuntimeError("无法从当前 fold training 数据初始化 VQ codebook。")
        candidates = torch.cat(latent_vectors, dim=0)
        if len(candidates) < self.quantizer.num_embeddings:
            repeats = math.ceil(self.quantizer.num_embeddings / len(candidates))
            candidates = candidates.repeat((repeats, 1))
        generator = torch.Generator().manual_seed(seed)
        selected = candidates[
            torch.randperm(len(candidates), generator=generator)[: self.quantizer.num_embeddings]
        ].to(device)
        self.quantizer.embedding.copy_(selected)
        self.quantizer.ema_weight.copy_(selected)
        self.quantizer.ema_cluster_size.fill_(1.0)
        if was_training:
            self.train()

    def reconstruction_logits(self, inputs: Tensor) -> Tensor:
        """Decode quantized inputs without updating the EMA codebook."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            reconstruction, _, _, _ = self(inputs)
        if was_training:
            self.train()
        return reconstruction


def build_vq_protocol(args: argparse.Namespace, fold_id: int, train_indices: np.ndarray, provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Build the exact fingerprint used to guard fold-local resume."""
    return {
        "task_name": args.task_name,
        "protocol": (
            "VQ-VAE reconstruction augmentation + DNABERT-2 revised NT "
            f"{args.task_name}"
        ),
        "fold_id_zero_based": fold_id,
        "fold_number_one_based": fold_id + 1,
        "num_folds": args.num_folds,
        "seed": args.seed,
        "vq_seed": args.seed + fold_id,
        "data_provenance": provenance,
        "fold_train_rows": int(len(train_indices)),
        "fold_train_indices_sha256": sha256_json(train_indices.tolist()),
        "vqvae": {
            "input_shape": ["L", 4],
            "hidden": 256,
            "num_stride2_conv_layers": 2,
            "kernel_size": 4,
            "stride": 2,
            "num_residual_blocks": 2,
            "residual_hidden": 64,
            "embedding_dim": 64,
            "num_embeddings": 512,
            "commitment_cost": 0.25,
            "ema_decay": 0.999,
            "epochs": args.vq_epochs,
            "batch_size": args.vq_batch_size,
            "optimizer": "AdamW",
            "learning_rate": 0.01,
            "betas": [0.9, 0.99],
            "weight_decay": 0.01,
            "generation": "argmax reconstruction; collision-only temperature sampling and mutation fallback",
            "generation_temperature": args.generation_temperature,
        },
        "dnabert2": {
            "model": str(Path(args.model_name_or_path).expanduser().resolve()),
            "full_parameter_finetuning": True,
            "learning_rate": 1e-4,
            "per_device_train_batch_size": 64,
            "per_device_eval_batch_size": 64,
            "total_folds": args.num_folds,
            "fixed_test": True,
            "baseline": False,
        },
    }


def protocols_compatible_for_resume(
    saved_protocol: Any, current_protocol: Dict[str, Any]
) -> bool:
    """Allow only a VQ batch-size change when recovering an interrupted fold."""
    if not isinstance(saved_protocol, dict):
        return False
    saved_copy = json.loads(json.dumps(saved_protocol))
    current_copy = json.loads(json.dumps(current_protocol))
    saved_copy.get("vqvae", {}).pop("batch_size", None)
    current_copy.get("vqvae", {}).pop("batch_size", None)
    return saved_copy == current_copy


def make_model() -> VQVAE:
    """Construct the fixed requested VQ-VAE architecture."""
    return VQVAE(
        hidden=256,
        embedding_dim=64,
        num_embeddings=512,
        commitment_cost=0.25,
        decay=0.999,
        residual_hidden=64,
    )


def train_vqvae(
    dataset: OneHotSequenceDataset,
    fold_dir: Path,
    protocol: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    resume: bool,
) -> VQVAE:
    """Train or resume one fold's VQ-VAE using training data only."""
    checkpoint_path = fold_dir / "vqvae_final.pt"
    history_path = fold_dir / "vqvae_training_history.json"
    fingerprint = sha256_json(protocol)
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
        betas=(0.9, 0.99),
        eps=0.01,
        weight_decay=0.01,
    )
    history: List[Dict[str, float]] = []
    start_epoch = 0
    if resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if checkpoint.get("protocol_fingerprint") != fingerprint:
            if not protocols_compatible_for_resume(checkpoint.get("protocol"), protocol):
                raise RuntimeError(
                    f"{checkpoint_path} 的协议指纹与当前 fold 不一致，拒绝复用。"
                )
            print(
                f"{checkpoint_path}: 仅因 VQ-VAE batch-size 调整而允许安全续跑。"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if history_path.is_file():
            with history_path.open("r", encoding="utf-8") as handle:
                history_payload = json.load(handle)
            history = history_payload.get("epochs", [])
            if not isinstance(history, list):
                raise RuntimeError(f"{history_path} 的 epochs 记录不是列表。")
        print(f"fold {protocol['fold_number_one_based']}: 复用 VQ-VAE checkpoint，已完成 {start_epoch} 个 epoch。")
        if start_epoch >= args.vq_epochs:
            return model
    elif checkpoint_path.exists() and not resume:
        raise FileExistsError(
            f"发现已有 VQ-VAE 输出 {checkpoint_path}；如需续跑请加 --resume。"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.vq_batch_size,
        shuffle=True,
        num_workers=args.vq_num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(protocol["vq_seed"]),
    )
    if start_epoch == 0:
        model.initialize_codebook(
            dataset,
            batch_size=args.vq_batch_size,
            device=device,
            seed=protocol["vq_seed"],
        )
        print(
            f"fold {protocol['fold_number_one_based']}: 已用当前 fold training latent 初始化 512 个 EMA code。"
        )
    epoch_bar = tqdm(
        range(start_epoch, args.vq_epochs),
        desc=f"VQ-VAE fold {protocol['fold_number_one_based']}/{args.num_folds}",
        unit="epoch",
    )
    for epoch in epoch_bar:
        model.train()
        sums = {"loss": 0.0, "reconstruction_loss": 0.0, "vq_loss": 0.0, "perplexity": 0.0}
        seen = 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, vq_loss, perplexity, _ = model(batch)
            reconstruction_loss = F.mse_loss(
                reconstruction, batch.permute(0, 2, 1).contiguous()
            )
            loss = reconstruction_loss + vq_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"VQ-VAE fold {protocol['fold_number_one_based']} epoch {epoch + 1} 出现非有限 loss。"
                )
            loss.backward()
            # The reference notebook clips VQ-VAE gradients at 0.2.  This is
            # especially important here because the requested LR is 0.01.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.2)
            optimizer.step()
            batch_size = int(batch.shape[0])
            seen += batch_size
            sums["loss"] += float(loss.detach().cpu()) * batch_size
            sums["reconstruction_loss"] += float(reconstruction_loss.detach().cpu()) * batch_size
            sums["vq_loss"] += float(vq_loss.detach().cpu()) * batch_size
            sums["perplexity"] += float(perplexity.detach().cpu()) * batch_size
        metrics = {name: value / seen for name, value in sums.items()}
        metrics["epoch"] = epoch + 1
        history.append(metrics)
        epoch_bar.set_postfix(
            loss=f"{metrics['loss']:.5f}",
            recon=f"{metrics['reconstruction_loss']:.5f}",
            ppl=f"{metrics['perplexity']:.1f}",
        )
        write_json(history_path, {"protocol_fingerprint": fingerprint, "epochs": history})
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "protocol": protocol,
                "protocol_fingerprint": fingerprint,
                "last_metrics": metrics,
            },
            checkpoint_path,
        )
    return model


def mutate_until_unique(
    source: str,
    protected_keys: set[str],
    used_keys: set[str],
    rng: np.random.Generator,
) -> str:
    """Make a deterministic minimal mutation when the decoder collides."""
    source_chars = list(source)
    for number_of_mutations in range(1, 5):
        for _ in range(2000):
            candidate_chars = source_chars.copy()
            positions = rng.choice(len(candidate_chars), size=number_of_mutations, replace=False)
            for position in np.atleast_1d(positions):
                alternatives = [base for base in BASE_ORDER if base != candidate_chars[int(position)]]
                candidate_chars[int(position)] = alternatives[int(rng.integers(0, len(alternatives)))]
            candidate = "".join(candidate_chars)
            key = canonical_sequence_key(candidate)
            if key not in protected_keys and key not in used_keys:
                return candidate
    raise RuntimeError("无法为碰撞的 VQ-VAE 输出生成唯一序列。")


def decode_indices(indices: Tensor) -> str:
    """Decode a length-L integer tensor into an A/C/G/T string."""
    return "".join(BASE_ORDER[int(index)] for index in indices.tolist())


def generate_synthetic_sequences(
    model: VQVAE,
    train_frame: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    target_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate synthetic reconstructions from current-fold training rows.

    Only ``train_frame`` is available to this function.  Held-out and fixed
    test frames are checked later by ``build_combined_fold_data`` and are never
    used to select, sample, mutate, or reject a candidate here.  By default one
    row is generated per input row.  ``target_rows`` supports a deterministic
    balanced target while all input rows remain protected from collisions.
    """
    if target_rows is None:
        target_rows = len(train_frame)
    if target_rows < 1:
        raise ValueError("target_rows 必须为正整数。")
    selection_rng = np.random.default_rng(seed + 1_000_003)
    if target_rows < len(train_frame):
        selected_source_rows = selection_rng.choice(
            len(train_frame), size=target_rows, replace=False
        )
    elif target_rows == len(train_frame):
        selected_source_rows = np.arange(len(train_frame), dtype=np.int64)
    else:
        repetitions, remainder = divmod(target_rows, len(train_frame))
        selected_source_rows = np.tile(
            np.arange(len(train_frame), dtype=np.int64), repetitions
        )
        if remainder:
            selected_source_rows = np.concatenate(
                [
                    selected_source_rows,
                    selection_rng.choice(
                        len(train_frame), size=remainder, replace=False
                    ),
                ]
            )
        selection_rng.shuffle(selected_source_rows)
    source_frame = train_frame.iloc[selected_source_rows].reset_index(drop=True)
    dataset = OneHotSequenceDataset(source_frame)
    loader = DataLoader(
        dataset,
        batch_size=min(args.generation_batch_size, len(dataset)),
        shuffle=False,
        num_workers=args.vq_num_workers,
        pin_memory=device.type == "cuda",
    )
    protected_keys = {
        canonical_sequence_key(sequence) for sequence in train_frame["sequence"]
    }
    used_keys: set[str] = set()
    generated: List[str] = []
    labels = source_frame["label"].astype(int).tolist()
    source_rows: List[int] = []
    counts = {"argmax": 0, "temperature_sample": 0, "mutation_fallback": 0}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    numpy_rng = np.random.default_rng(seed)
    model.eval()
    row_offset = 0
    with torch.no_grad():
        for batch in tqdm(
            loader,
            desc=f"生成 synthetic {args.task_name}",
            unit="batch",
        ):
            reconstruction = model.reconstruction_logits(batch.to(device, non_blocking=True))
            primary_indices = reconstruction.argmax(dim=1).cpu()
            chosen_by_local_index: Dict[int, Tuple[str, str]] = {}
            pending_indices: List[int] = []

            # Resolve argmax candidates first.  Most batches can therefore skip
            # the more expensive temperature sampling entirely.
            for local_index in range(int(batch.shape[0])):
                candidate = decode_indices(primary_indices[local_index])
                key = canonical_sequence_key(candidate)
                if key not in protected_keys and key not in used_keys:
                    chosen_by_local_index[local_index] = (candidate, "argmax")
                    used_keys.add(key)
                else:
                    pending_indices.append(local_index)

            # Sample all unresolved rows in parallel, one round at a time,
            # instead of launching up to max_sampling_attempts * batch_size
            # separate multinomial calls on the CPU.
            if pending_indices and args.max_sampling_attempts > 0:
                probabilities = torch.softmax(
                    reconstruction.float() / args.generation_temperature,
                    dim=1,
                ).permute(0, 2, 1).cpu()
                for _ in range(args.max_sampling_attempts):
                    if not pending_indices:
                        break
                    pending_tensor = torch.tensor(pending_indices, dtype=torch.long)
                    pending_probabilities = probabilities.index_select(0, pending_tensor)
                    sampled_indices = torch.multinomial(
                        pending_probabilities.reshape(-1, 4),
                        num_samples=1,
                        generator=generator,
                    ).reshape(len(pending_indices), -1)
                    next_pending: List[int] = []
                    for row_index, local_index in enumerate(pending_indices):
                        candidate = decode_indices(sampled_indices[row_index])
                        key = canonical_sequence_key(candidate)
                        if key not in protected_keys and key not in used_keys:
                            chosen_by_local_index[local_index] = (
                                candidate,
                                "temperature_sample",
                            )
                            used_keys.add(key)
                        else:
                            next_pending.append(local_index)
                    pending_indices = next_pending

            # The mutation fallback is deliberately kept as the final guard so
            # every source row still receives exactly one unique synthetic row.
            for local_index in pending_indices:
                source = source_frame.iloc[row_offset + local_index]["sequence"]
                chosen = mutate_until_unique(source, protected_keys, used_keys, numpy_rng)
                chosen_by_local_index[local_index] = (chosen, "mutation_fallback")
                used_keys.add(canonical_sequence_key(chosen))

            for local_index in range(int(batch.shape[0])):
                chosen, chosen_method = chosen_by_local_index[local_index]
                generated.append(chosen)
                source_rows.append(
                    int(selected_source_rows[row_offset + local_index])
                )
                counts[chosen_method] += 1
            row_offset += int(batch.shape[0])
    synthetic = pd.DataFrame({"sequence": generated, "label": labels})
    if len(synthetic) != target_rows:
        raise RuntimeError(
            f"synthetic {args.task_name} 数量没有达到目标 {target_rows}。"
        )
    if len(used_keys) != len(synthetic):
        raise RuntimeError(
            f"synthetic {args.task_name} 存在序列或反向互补重复。"
        )
    overlap = protected_keys & used_keys
    if overlap:
        raise RuntimeError(
            f"synthetic {args.task_name} 与真实数据发生 {len(overlap)} 个重叠。"
        )
    summary = {
        "requested_rows": int(target_rows),
        "generated_rows": int(len(synthetic)),
        "ratio_to_current_fold_real_train": float(
            target_rows / len(train_frame)
        ),
        "label_counts": {str(key): int(value) for key, value in synthetic["label"].value_counts().sort_index().items()},
        "generation_counts": counts,
        "protected_current_fold_training_canonical_keys": int(len(protected_keys)),
        "synthetic_unique_canonical_keys": int(len(used_keys)),
        "source_row_indices": {
            "count": len(source_rows),
            "sha256": sha256_json(source_rows),
            "selection": (
                "all rows once"
                if target_rows == len(train_frame)
                else "deterministic no-replacement subset"
                if target_rows < len(train_frame)
                else "all rows plus deterministic balanced reuse"
            ),
        },
        "heldout_and_fixed_test_excluded_from_vqvae_and_generation": True,
        "heldout_and_fixed_test_checked_only_by_post_generation_audit": True,
    }
    return synthetic, summary


def frame_stats(frame: pd.DataFrame) -> Dict[str, Any]:
    """Summarize row count, labels and sequence lengths for audit metadata."""
    lengths = frame["sequence"].str.len()
    return {
        "file_rows": int(len(frame)),
        "labels": {str(key): int(value) for key, value in frame["label"].value_counts().sort_index().items()},
        "min_sequence_length": int(lengths.min()),
        "max_sequence_length": int(lengths.max()),
    }


def overlap_count(first: Iterable[str], second: Iterable[str]) -> int:
    """Count canonical sequence/reverse-complement overlap."""
    return len(
        {canonical_sequence_key(sequence) for sequence in first}
        & {canonical_sequence_key(sequence) for sequence in second}
    )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write the exact two-column CSV consumed by the DNABERT-2 engine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    frame.loc[:, ["sequence", "label"]].to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def build_combined_fold_data(
    fold_number: int,
    train_frame: pd.DataFrame,
    dev_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    pool_frame: pd.DataFrame,
    synthetic_frame: pd.DataFrame,
    provenance: Dict[str, Any],
    protocol: Dict[str, Any],
    combined_root: Path,
    synthetic_path: Path,
) -> Path:
    """Create one engine-compatible real+synthetic fold data directory."""
    fold_dir = combined_root / f"fold_{fold_number}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    write_csv(train_frame, fold_dir / "train.csv")
    write_csv(dev_frame, fold_dir / "dev.csv")
    write_csv(test_frame, fold_dir / "test.csv")
    write_csv(pool_frame, fold_dir / "real_kfold_pool.csv")
    write_csv(synthetic_frame, fold_dir / "synthetic_train.csv")
    combined = pd.concat([pool_frame, synthetic_frame], ignore_index=True)
    write_csv(combined, fold_dir / "combined_train.csv")

    integrity = {
        "kfold_pool_only_real_nt": True,
        "synthetic_only_in_fold_train": True,
        "validation_and_test_only_real_nt": True,
        "synthetic_balanced_binary_labels": (
            sorted(synthetic_frame["label"].unique().tolist()) == [0, 1]
        ),
        "sequence_or_reverse_complement_overlap_counts": {
            "train_real__dev_real": overlap_count(train_frame["sequence"], dev_frame["sequence"]),
            "train_real__test_real": overlap_count(train_frame["sequence"], test_frame["sequence"]),
            "dev_real__test_real": overlap_count(dev_frame["sequence"], test_frame["sequence"]),
            "pool_real__synthetic_train": overlap_count(pool_frame["sequence"], synthetic_frame["sequence"]),
            "test_real__synthetic_train": overlap_count(test_frame["sequence"], synthetic_frame["sequence"]),
            "synthetic_internal": len(synthetic_frame) - len({canonical_sequence_key(value) for value in synthetic_frame["sequence"]}),
        },
    }
    if any(value != 0 for key, value in integrity["sequence_or_reverse_complement_overlap_counts"].items() if key != "synthetic_internal"):
        raise RuntimeError("combined fold 数据发现真实/合成序列重叠。")
    if integrity["sequence_or_reverse_complement_overlap_counts"]["synthetic_internal"] != 0:
        raise RuntimeError("combined fold 数据发现 synthetic 内部重复。")

    summary = {
        "format": "DNABERT-2 revised-NT 4-fold with fold-local VQ-VAE augmentation",
        "task_name": protocol["task_name"],
        "columns": ["sequence", "label"],
        "fold_number_one_based": fold_number,
        "sources": {
            "revised_nt_processed_train": provenance["processed_files"]["train"]["path"],
            "revised_nt_processed_dev": provenance["processed_files"]["dev"]["path"],
            "revised_nt_processed_test": provenance["processed_files"]["test"]["path"],
            "revised_nt_raw_train": provenance["raw_files"]["train"]["path"],
            "revised_nt_raw_test": provenance["raw_files"]["test"]["path"],
            "synthetic": str(synthetic_path),
        },
        "source_sha256": {
            name: provenance["processed_files"][name]["sha256"]
            for name in ("train", "dev", "test")
        },
        "split_policy": {
            "real_train_pool": "real_kfold_pool.csv = processed revised-NT train.csv followed by dev.csv",
            "fold_rule": "ordinary shuffled 4-fold KFold over real_kfold_pool",
            "augmentation_rule": "this fold's synthetic_train.csv is appended only to this fold's training subset",
            "fixed_test": "test.csv remains official revised-NT only",
            "heldout_fold": "the held-out real KFold partition remains unchanged and is validation-only",
            "combined_train_role": "audit artifact containing the complete real train pool plus this fold's synthetic rows; not used directly for fold construction",
            "split_seed": protocol["seed"],
        },
        "training_profile": protocol["dnabert2"],
        "vqvae_protocol": protocol["vqvae"],
        "splits": {
            "real_kfold_pool": {"file": "real_kfold_pool.csv", **frame_stats(pool_frame)},
            "train_real": {"file": "train.csv", **frame_stats(train_frame)},
            "dev_real": {"file": "dev.csv", **frame_stats(dev_frame)},
            "test_real": {"file": "test.csv", **frame_stats(test_frame)},
            "synthetic_train": {"file": "synthetic_train.csv", **frame_stats(synthetic_frame)},
            "combined_train": {"file": "combined_train.csv", **frame_stats(combined)},
        },
        "integrity": integrity,
        "sha256": {
            name: sha256_file(fold_dir / name)
            for name in (
                "train.csv",
                "dev.csv",
                "test.csv",
                "real_kfold_pool.csv",
                "synthetic_train.csv",
                "combined_train.csv",
            )
        },
        "protocol_fingerprint": sha256_json(protocol),
    }
    write_json(fold_dir / "conversion_summary.json", summary)
    write_json(
        fold_dir / "fold_protocol.json",
        {
            "protocol": protocol,
            "fold_train_rows": int(len(train_frame)),
            "heldout_rows": int(len(pool_frame) - len(train_frame)),
            "heldout_is_unchanged_real_nt": True,
            "synthetic_file": str(fold_dir / "synthetic_train.csv"),
        },
    )
    return fold_dir


def invoke_dnabert2(
    args: argparse.Namespace,
    fold_number: int,
    combined_dir: Path,
    output_root: Path,
    resume: bool,
) -> Path:
    """Run the existing DNABERT-2 engine for one selected fold."""
    run_root = output_root / f"fold_{fold_number}_run"
    result_path = run_root / f"fold_{fold_number}" / "fold_result.json"
    if resume and result_path.is_file():
        print(f"fold {fold_number}: 复用已完成 DNABERT-2 结果 {result_path}")
        return result_path
    if result_path.exists() and not resume:
        raise FileExistsError(
            f"发现已有 DNABERT-2 输出 {result_path}；如需续跑请加 --resume。"
        )
    engine = Path(args.dnabert_engine).expanduser().resolve()
    if not engine.is_file():
        raise FileNotFoundError(f"缺少 DNABERT-2 4-fold 入口：{engine}")
    model_path = Path(args.model_name_or_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"缺少 DNABERT-2 模型权重：{model_path}")
    run_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).expanduser().resolve() / f"fold_{fold_number}"
    command = [
        sys.executable,
        "-u",
        str(engine),
        "--model_name_or_path",
        str(model_path),
        "--use_lora",
        "False",
        "--data_path",
        str(combined_dir),
        "--synthetic_train_file",
        "synthetic_train.csv",
        "--output_dir",
        str(run_root),
        "--cache_dir",
        str(cache_dir),
        "--run_name",
        f"vqvae_dnabert2_{args.task_name}_fold_{fold_number}",
        "--kmer",
        "-1",
        "--model_max_length",
        "512",
        "--learning_rate",
        "1e-4",
        "--per_device_train_batch_size",
        "64",
        "--per_device_eval_batch_size",
        "64",
        "--total_folds",
        str(args.num_folds),
        "--selected_fold_count",
        "1",
        "--selected_fold_ids",
        str(fold_number - 1),
        "--fold_seed",
        str(args.seed),
        "--seed",
        str(args.seed),
        "--data_seed",
        str(args.seed),
        "--max_fold_restarts",
        "8",
        "--early_stop_hard_collapsed_attempt",
        "True",
        "--bf16",
        "True",
        "--fp16",
        "False",
        "--tf32",
        "False",
        "--save_model",
        "True",
        "--report_to",
        "none",
    ]
    if resume:
        command.extend(["--resume_kfold", "True", "--strict_resume_compatibility", "True"])
    print("启动 DNABERT-2：" + " ".join(command))
    environment = os.environ.copy()
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    environment["HF_DATASETS_OFFLINE"] = "1"
    subprocess.run(command, cwd=str(engine.parent), env=environment, check=True)
    if not result_path.is_file():
        raise RuntimeError(f"DNABERT-2 进程结束但没有生成 {result_path}")
    return result_path


def prepare_and_run_fold(args: argparse.Namespace) -> Path:
    """Execute training task -> VQ-VAE -> synthetic -> DNABERT-2."""
    if not 0 <= args.fold_id < args.num_folds:
        raise ValueError(f"fold-id 必须位于 [0, {args.num_folds - 1}]。")
    processed_dir = Path(args.processed_data_dir)
    raw_dir = Path(args.raw_data_dir)
    train, dev, test, provenance = load_revised_nt_data(processed_dir, raw_dir)
    pool = pd.concat([train, dev], ignore_index=True)
    kfold = KFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
    splits = list(kfold.split(np.arange(len(pool))))
    fold_train_indices, heldout_indices = splits[args.fold_id]
    fold_train = pool.iloc[fold_train_indices].reset_index(drop=True)
    heldout = pool.iloc[heldout_indices].reset_index(drop=True)
    if len(fold_train) + len(heldout) != len(pool):
        raise RuntimeError("fold train/held-out 行数不守恒。")

    protocol = build_vq_protocol(args, args.fold_id, fold_train_indices, provenance)
    fingerprint = sha256_json(protocol)
    synthetic_fold_dir = Path(args.synthetic_root).expanduser().resolve() / f"fold_{args.fold_id + 1}"
    synthetic_fold_dir.mkdir(parents=True, exist_ok=True)
    vq_metadata_path = synthetic_fold_dir / "vqvae_metadata.json"
    if args.resume and vq_metadata_path.is_file():
        with vq_metadata_path.open("r", encoding="utf-8") as handle:
            existing_metadata = json.load(handle)
        if (
            existing_metadata.get("protocol_fingerprint") != fingerprint
            and not protocols_compatible_for_resume(existing_metadata.get("protocol"), protocol)
        ):
            raise RuntimeError(f"fold {args.fold_id + 1} VQ-VAE metadata 指纹不匹配。")

    set_all_seeds(args.seed + args.fold_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"fold {args.fold_id + 1}/{args.num_folds}: real train={len(fold_train)}, "
        f"held-out={len(heldout)}, fixed test={len(test)}, device={device}"
    )
    print(
        f"VQ-VAE 训练数据范围：当前 fold training {args.task_name}；"
        f"held-out {args.task_name} 未加载进 VQ-VAE。"
    )
    train_dataset = OneHotSequenceDataset(fold_train)
    checkpoint_path = synthetic_fold_dir / "vqvae_final.pt"
    model = train_vqvae(
        train_dataset,
        synthetic_fold_dir,
        protocol,
        args,
        device,
        resume=args.resume,
    )

    synthetic_csv = synthetic_fold_dir / "synthetic_train.csv"
    generation_summary_path = synthetic_fold_dir / "generation_summary.json"
    if args.resume and synthetic_csv.is_file() and generation_summary_path.is_file():
        synthetic = normalize_frame(pd.read_csv(synthetic_csv), synthetic_csv, len(test["sequence"].iloc[0]))
        with generation_summary_path.open("r", encoding="utf-8") as handle:
            generation_summary = json.load(handle)
        if len(synthetic) != len(fold_train):
            raise RuntimeError(f"已有 synthetic rows 与当前 fold 不一致：{synthetic_csv}")
        print(
            f"fold {args.fold_id + 1}: 复用已有 synthetic {args.task_name} "
            f"{synthetic_csv}"
        )
    else:
        synthetic, generation_summary = generate_synthetic_sequences(
            model,
            fold_train,
            args,
            device,
            seed=args.seed + args.fold_id,
        )
        write_csv(synthetic, synthetic_csv)
        write_json(generation_summary_path, generation_summary)
    vq_metadata = {
        "protocol": protocol,
        "protocol_fingerprint": fingerprint,
        "fold_train_rows": int(len(fold_train)),
        "heldout_rows": int(len(heldout)),
        "heldout_indices_sha256": sha256_json(heldout_indices.tolist()),
        "heldout_and_fixed_test_excluded_from_vqvae_and_generation": True,
        "heldout_and_fixed_test_checked_only_by_post_generation_audit": True,
        "vqvae_checkpoint": str(checkpoint_path),
        "synthetic_train_file": str(synthetic_csv),
        "generation": generation_summary,
    }
    write_json(vq_metadata_path, vq_metadata)
    write_json(
        synthetic_fold_dir / "fold_split_indices.json",
        {
            "fold_id_zero_based": args.fold_id,
            "train_indices": fold_train_indices.tolist(),
            "heldout_indices": heldout_indices.tolist(),
            "train_indices_sha256": sha256_json(fold_train_indices.tolist()),
            "heldout_indices_sha256": sha256_json(heldout_indices.tolist()),
        },
    )
    combined_dir = build_combined_fold_data(
        args.fold_id + 1,
        train,
        dev,
        test,
        pool,
        synthetic,
        provenance,
        protocol,
        Path(args.combined_root).expanduser().resolve(),
        synthetic_csv,
    )
    write_json(
        combined_dir / "pipeline_metadata.json",
        {
            "protocol": protocol,
            "protocol_fingerprint": fingerprint,
            "vqvae_metadata": str(vq_metadata_path),
            "synthetic_train_file": str(combined_dir / "synthetic_train.csv"),
            "heldout_rows": int(len(heldout)),
            "heldout_is_original_real_nt": True,
            "downstream_engine": str(Path(args.dnabert_engine).expanduser().resolve()),
        },
    )
    result_path = invoke_dnabert2(
        args,
        args.fold_id + 1,
        combined_dir,
        Path(args.downstream_output_root).expanduser().resolve(),
        resume=args.resume,
    )
    print(f"fold {args.fold_id + 1}: 完成，DNABERT-2 结果 {result_path}")
    return result_path


def aggregate_results(args: argparse.Namespace) -> Path:
    """Aggregate the four fixed-test fold MCC values and write the final report."""
    output_root = Path(args.downstream_output_root).expanduser().resolve()
    fold_records: List[Dict[str, Any]] = []
    mcc_values: List[float] = []
    for fold_number in tqdm(range(1, args.num_folds + 1), desc="汇总 4-fold MCC", unit="fold"):
        result_path = output_root / f"fold_{fold_number}_run" / f"fold_{fold_number}" / "fold_result.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"缺少 fold {fold_number} 结果：{result_path}")
        with result_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        test_metrics = result.get("test_metrics", {})
        mcc = test_metrics.get("test_mcc")
        if mcc is None:
            mcc = test_metrics.get("mcc")
        if mcc is None:
            raise KeyError(f"fold {fold_number} 的 fold_result.json 没有 test MCC。")
        mcc = float(mcc)
        mcc_values.append(mcc)
        fold_records.append(
            {
                "fold_number_one_based": fold_number,
                "test_mcc": mcc,
                "fold_result": str(result_path),
            }
        )
    if len(mcc_values) != args.num_folds:
        raise RuntimeError("4-fold MCC 数量不正确。")
    mean = float(np.mean(mcc_values))
    sample_std = float(np.std(np.asarray(mcc_values), ddof=1))
    standard_error = sample_std / math.sqrt(len(mcc_values))
    summary = {
        "protocol": (
            "VQ-VAE augmentation + DNABERT-2 revised NT "
            f"{args.task_name} 4-fold"
        ),
        "model": str(Path(args.model_name_or_path).expanduser().resolve()),
        "folds": fold_records,
        "test_mcc_values": mcc_values,
        "test_mcc_mean": mean,
        "test_mcc_sample_standard_deviation": sample_std,
        "test_mcc_standard_error": standard_error,
        "standard_error_definition": "sample standard deviation / sqrt(4)",
        "synthetic_root": str(Path(args.synthetic_root).expanduser().resolve()),
        "combined_data_root": str(Path(args.combined_root).expanduser().resolve()),
        "downstream_output_root": str(output_root),
        "vqvae_train_only_current_fold": True,
        "heldout_fold_is_original_real_nt": True,
        "synthetic_rows_per_fold": "equal to that fold's real training rows",
        "baseline_run": False,
    }
    combined_root = Path(args.combined_root).expanduser().resolve()
    summary_path = combined_root / "cross_validation_summary.json"
    write_json(summary_path, summary)
    write_json(output_root / "cross_validation_summary.json", summary)
    print("每个 fold 测试 MCC：")
    for record in fold_records:
        print(f"  fold {record['fold_number_one_based']}: {record['test_mcc']:.8f}")
    print(f"4-fold MCC mean: {mean:.8f}")
    print(f"4-fold MCC SE: {standard_error:.8f}")
    print(f"summary: {summary_path}")
    return summary_path


def run_smoke(args: argparse.Namespace) -> None:
    """Exercise architecture and one short train/generation pass without DNABERT-2."""
    train, dev, test, provenance = load_revised_nt_data(
        Path(args.processed_data_dir), Path(args.raw_data_dir)
    )
    pool = pd.concat([train, dev], ignore_index=True)
    kfold = KFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
    indices, _ = next(kfold.split(np.arange(len(pool))))
    samples = min(args.smoke_samples, len(indices))
    fold_train = pool.iloc[indices[:samples]].reset_index(drop=True)
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.vq_epochs = min(args.vq_epochs, 2)
    smoke_args.vq_batch_size = min(args.vq_batch_size, 16)
    protocol = build_vq_protocol(smoke_args, 0, indices[:samples], provenance)
    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train_vqvae(
        OneHotSequenceDataset(fold_train),
        Path(args.smoke_output_dir),
        protocol,
        smoke_args,
        device,
        resume=False,
    )
    synthetic, generation = generate_synthetic_sequences(
        model, fold_train, smoke_args, device, args.seed
    )
    if len(synthetic) != samples:
        raise RuntimeError("smoke synthetic 行数错误。")
    print(
        f"smoke 通过：输入 (B, L, 4)，samples={samples}，"
        f"synthetic={len(synthetic)}，generation={generation['generation_counts']}"
    )


def str_to_bool(value: str) -> bool:
    """Parse explicit boolean command-line values."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值：{value}")


def parse_args() -> argparse.Namespace:
    """Parse fold, aggregation and smoke-test options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fold", "aggregate", "smoke"), required=True)
    parser.add_argument("--fold-id", type=int, default=-1, help="zero-based fold ID")
    parser.add_argument(
        "--task-name",
        default="enhancers",
        help="revised NT 任务名，仅用于审计元数据和运行标识。",
    )
    parser.add_argument("--num-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--processed-data-dir", default=str(DEFAULT_PROCESSED_DATA))
    parser.add_argument("--raw-data-dir", default=str(DEFAULT_RAW_DATA))
    parser.add_argument("--synthetic-root", default=str(DEFAULT_SYNTHETIC_ROOT))
    parser.add_argument("--combined-root", default=str(DEFAULT_COMBINED_ROOT))
    parser.add_argument("--downstream-output-root", default=str(DEFAULT_DOWNSTREAM_ROOT))
    parser.add_argument("--model-name-or-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--dnabert-engine", default=str(DEFAULT_ENGINE))
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / ".cache" / "vqvae_dnabert2"))
    parser.add_argument("--vq-epochs", type=int, default=200)
    parser.add_argument("--vq-batch-size", type=int, default=128)
    parser.add_argument("--vq-num-workers", type=int, default=0)
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=1024,
        help="synthetic 解码 batch；仅影响生成，不改变 VQ-VAE 训练 batch。",
    )
    parser.add_argument("--generation-temperature", type=float, default=0.8)
    parser.add_argument("--max-sampling-attempts", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=64)
    parser.add_argument("--smoke-output-dir", default=str(REPO_ROOT / ".runtime" / "vqvae_smoke"))
    return parser.parse_args()


def main() -> None:
    """Dispatch one fold, aggregate all folds, or run the local smoke test."""
    args = parse_args()
    if args.num_folds != 4:
        raise ValueError("本实验固定使用 4-fold cross-validation。")
    if args.vq_epochs < 1 or args.vq_batch_size < 1 or args.generation_batch_size < 1:
        raise ValueError(
            "vq-epochs、vq-batch-size 和 generation-batch-size 必须为正整数。"
        )
    if args.generation_temperature <= 0.0:
        raise ValueError("generation-temperature 必须大于 0。")
    if args.max_sampling_attempts < 0:
        raise ValueError("max-sampling-attempts 不能为负数。")
    if args.mode == "fold":
        prepare_and_run_fold(args)
    elif args.mode == "aggregate":
        aggregate_results(args)
    else:
        run_smoke(args)


if __name__ == "__main__":
    main()
