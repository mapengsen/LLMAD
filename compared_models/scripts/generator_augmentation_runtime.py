"""Generator training and sampling workflow for run_{method}.bash.

The original VQ-VAE, DDIM and WGAN-GP implementations remain the model backends.
This module owns task selection, exact generation budgets and generator folds.
"""
from __future__ import annotations

import fcntl
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from run_generator_augmentation import DATASETS, ROOT, label_counts, plan

sys.path.insert(0, str(ROOT))
from experiments import run_vqvae_dnabert2_enhancers as vq


def backend(name, relative_path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_data(args):
    data_dir = args.data_root / args.dataset
    frames, hashes = {}, {}
    for split in ("train", "dev", "test"):
        path = data_dir / f"{split}.csv"
        frames[split] = vq.normalize_frame(pd.read_csv(path), path, expected_length=DATASETS[args.dataset][0])
        hashes[split] = digest(path)
    pool = pd.concat([frames["train"], frames["dev"]], ignore_index=True)
    if len(pool) < 8 or set(pool.label) != {0, 1}:
        raise ValueError("四折训练池至少需要 8 条数据，且包含 0/1 两类")
    splits = list(KFold(n_splits=4, shuffle=True, random_state=args.seed).split(pool))
    for train_indices, valid_indices in splits:
        if set(pool.iloc[train_indices].label) != {0, 1} or set(pool.iloc[valid_indices].label) != {0, 1}:
            raise ValueError("某折训练集/验证集缺少一个标签，无法计算二分类 AUROC")
    if set(frames["test"].label) != {0, 1}:
        raise ValueError("测试集需要同时包含 0/1 标签")
    return pool, frames["test"], splits, hashes


def ensure_manifest(args, hashes):
    config = plan(args)
    for key in ("stage", "folds", "runtime", "device", "gpu_id", "ppu_image", "dry_run", "output_root"):
        config.pop(key, None)
    # Bind generator inputs and settings, independently of downstream models.
    config.pop("input_files")
    config.pop("data_root")
    config["input_sha256"] = hashes
    config["workflow_version"] = 1
    # Normalize integer JSON keys before comparing an existing manifest.
    config = json.loads(json.dumps(config))
    path = args.output_root / "run_config.json"
    if path.exists():
        previous = json.loads(path.read_text())
        downstream_keys = {"model_path", "learning_rate", "downstream_epochs", "downstream_batch_size",
                           "evoaug_max_augs", "evoaug_finetune_epochs"}
        generator_previous = {key: value for key, value in previous.items() if key not in downstream_keys}
        if config != generator_previous:
            changed = [key for key in config if config[key] != generator_previous.get(key)]
            raise ValueError(f"输出目录已有不同配置（{', '.join(changed)}）；请指定新的 --output-root")
        # Preserve the original VQ-VAE checkpoint's full protocol fingerprint.
        return previous
    else:
        if any(item.name != ".run.lock" for item in args.output_root.iterdir()):
            raise ValueError("输出目录非空且没有 run_config.json；请指定新的 --output-root")
        write_json(path, config)
    return config


def checked_synthetic(path, args):
    frame = vq.normalize_frame(pd.read_csv(path), path, expected_length=DATASETS[args.dataset][0])
    expected = label_counts(args.num_synthetic)
    actual = {label: int(frame.label.eq(label).sum()) for label in (0, 1)}
    if len(frame) != args.num_synthetic or actual != expected:
        raise ValueError(f"{path} 数量/标签不符：实际 {actual}，要求 {expected}")
    keys = {vq.canonical_sequence_key(seq) for seq in frame.sequence}
    if len(keys) != len(frame):
        raise ValueError(f"{path} 含重复序列或反向互补重复")
    return frame


def train_sampler(args, frame, label, directory, fold, config):
    """Train/reuse one label-specific generator and return a count-aware sampler."""
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    seed = args.seed + fold * 100 + label
    vq.set_all_seeds(seed)
    if args.method == "vqvae":
        params = SimpleNamespace(vq_epochs=args.generator_epochs, vq_batch_size=args.generator_batch_size,
                                 vq_num_workers=0, num_folds=4, task_name=args.dataset,
                                 generation_batch_size=args.generation_batch_size,
                                 generation_temperature=0.8, max_sampling_attempts=8)
        protocol = {"fold_number_one_based": fold, "vq_seed": seed, "label": label, "run_config": config}
        model = vq.train_vqvae(vq.OneHotSequenceDataset(frame), directory, protocol, params, device, resume=True)

        def sample(count, sample_seed):
            generated, metadata = vq.generate_synthetic_sequences(model, frame, params, device, sample_seed, target_rows=count)
            return generated.sequence.tolist(), metadata
        return sample
    if args.method == "ddim":
        ddim = backend("unified_ddim", "compared_models/compared_dataAug/run_ddim_dnabert2_promoter_all.py")
        checkpoint = directory / "diffusion_ema_checkpoint.pt"
        if checkpoint.exists():
            model, _ = ddim.load_diffusion_checkpoint(checkpoint, args.ddim_dim, device)
        else:
            model, metadata = ddim.train_diffusion_model(
                ddim.one_hot_encode(frame.sequence.tolist()), frame.label.to_numpy(),
                dimension=args.ddim_dim, timesteps=args.ddim_timesteps, epochs=args.generator_epochs,
                batch_size=args.generator_batch_size, gradient_accumulation=args.ddim_grad_accumulation,
                learning_rate=1e-4, ema_decay=0.999, seed=seed, smoke=False, device=device)
            model_config = ddim.diffusion_model_config(args.ddim_dim, DATASETS[args.dataset][0], args.ddim_timesteps,
                                                      1e-4, 0.999, args.ddim_grad_accumulation, False)
            ddim.save_diffusion_checkpoint(directory, model, metadata, model_config)

        def sample(count, sample_seed):
            sequences, _, metadata = ddim.sample_synthetic_sequences(
                model, frame, None, DATASETS[args.dataset][0], args.ddim_timesteps, args.ddim_sampling_steps,
                args.generation_batch_size, count, True, sample_seed, False)
            return sequences, metadata
        return sample
    wgan = backend("unified_wgan", "compared_models/scripts/wgan_gp_nt_enhancers.py")
    checkpoint = directory / f"wgan_label{label}.pt"
    if not checkpoint.exists():
        metadata = wgan.train_one_label(
            sequences=frame.sequence.tolist(), label=label, output_dir=directory, device=device,
            epochs=args.generator_epochs, batch_size=args.generator_batch_size,
            latent_dim=128, hidden_channels=32, residual_blocks=5, learning_rate=0.01,
            beta1=0.9, beta2=0.99, adam_eps=0.01, gradient_penalty_weight=10,
            critic_steps=5, gradient_clip_norm=0.1, seed=seed, save_every=1, resume=True)
        write_json(directory / "training.json", metadata)

    def sample(count, sample_seed):
        sequences = wgan.generate_sequences(checkpoint, count, args.generation_batch_size, device, sample_seed,
                                            sampling_mode="categorical", expected_label=label,
                                            expected_sequence_length=DATASETS[args.dataset][0])
        return sequences, {"requested": count, "sampling_mode": "categorical"}
    return sample


def generate(args, train, directory, fold, config):
    path = directory / "synthetic_train.csv"
    if path.exists():
        frame = checked_synthetic(path, args)
        audit = json.loads((directory / "generation.json").read_text())
        if audit["synthetic_sha256"] != digest(path):
            raise ValueError(f"合成文件已被修改：{path}")
        return frame
    directory.mkdir(parents=True, exist_ok=True)
    # Never use validation/test sequences to steer generation or its stopping rule.
    forbidden = {vq.canonical_sequence_key(seq) for seq in train.sequence}
    rows, sampling_log = [], {}
    for label, target in label_counts(args.num_synthetic).items():
        if target == 0:
            continue
        frame = train.loc[train.label.eq(label)].reset_index(drop=True)
        sampler = train_sampler(args, frame, label, directory / f"label_{label}", fold, config)
        accepted = 0
        sampling_log[str(label)] = []
        for attempt in range(20):
            sequences, metadata = sampler(target - accepted, args.seed + fold * 100 + label + attempt * 1000)
            sampling_log[str(label)].append(metadata)
            for sequence in sequences:
                key = vq.canonical_sequence_key(sequence)
                if key in forbidden:
                    continue
                forbidden.add(key)
                rows.append((sequence, label))
                accepted += 1
                if accepted == target:
                    break
            if accepted == target:
                break
        del sampler
        clean_memory()
        if accepted != target:
            raise RuntimeError(f"label={label} 去重后只有 {accepted}/{target} 条；终止，避免用错误数量训练")
    synthetic = pd.DataFrame(rows, columns=["sequence", "label"]).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    temporary = path.with_suffix(".tmp.csv")
    synthetic.to_csv(temporary, index=False)
    checked_synthetic(temporary, args)
    write_json(directory / "generation.json", {
        "generator_fold": fold, "generator_train_rows": len(train), "synthetic_rows": len(synthetic),
        "label_counts": label_counts(args.num_synthetic), "synthetic_sha256": digest(temporary), "sampling": sampling_log,
    })
    temporary.replace(path)
    return synthetic


def run(args):
    if args.stage != "generate":
        raise ValueError("生成入口只负责训练生成器和生成数据；微调请使用 train_downstream/")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/PPU 不可用；CPU 检查可显式使用 --device cpu")
    pool, _, splits, hashes = load_data(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"此输出目录已有正在执行的进程：{args.output_root}") from error
        config = ensure_manifest(args, hashes)
        write_json(args.output_root / "fold_indices.json", {
            str(index): {"train": train.tolist(), "validation": valid.tolist()}
            for index, (train, valid) in enumerate(splits, 1)
        })
        generator_folds = [1] if args.generator_scope == "fold1-shared" else args.folds
        for fold in generator_folds:
            train = pool.iloc[splits[fold - 1][0]].reset_index(drop=True)
            generate(args, train, args.output_root / f"synthetic/fold_{fold}", fold, config)
    print(f"生成完成：{args.output_root}；可将此目录传给下游入口的 --generator-output。", flush=True)
