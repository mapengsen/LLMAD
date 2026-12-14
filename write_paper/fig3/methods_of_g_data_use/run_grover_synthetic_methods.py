#!/usr/bin/env python3
"""Run one GROVER synthetic-data-use experiment.

One invocation owns one method/task/fold and one visible CUDA device.  The
queue launcher in this directory starts these invocations independently so a
completed fold immediately frees its GPU for the next queued fold.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = ROOT / "data/processed_benchmark/NT_revised_only_dnabert2"
DEFAULT_SYNTHETIC_ROOT = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（2000）"
DEFAULT_TEACHER_ROOT = ROOT / "write_paper/fig3/methods_of_g_data_use/grover_teacher"
DEFAULT_MODEL_PATH = ROOT / "compared_models/models/GROVER/model"
TASK_CONFIG = {
    "enhancers": {"length": 400, "lr": 5e-5, "batch": 32},
    "promoter_all": {"length": 300, "lr": 1e-5, "batch": 128},
    "H2AFZ": {"length": 1000, "lr": 1e-5, "batch": 64},
    "H3K4me1": {"length": 1000, "lr": 5e-5, "batch": 128},
    "splice_sites_donors": {"length": 600, "lr": 5e-5, "batch": 16},
}
TASKS = tuple(TASK_CONFIG)
METHODS = (
    "weighted_joint",
    "synthetic_to_real",
    "real_to_synthetic_to_real",
    "confidence_filter",
    "confidence_weight",
    "representation_pretrain",
    "curriculum_mixing",
)
CURRICULUM = ((8, 1), (6, 1), (4, 1), (2, 1), (1, 1), (1, 2), (1, 4), (1, 6), (1, 8))
SELECTED_FOLDS = (1, 2, 5, 7, 10)


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--fold", required=True, type=int, choices=SELECTED_FOLDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    parser.add_argument("--teacher-root", type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--max-epochs", type=positive, default=1000)
    parser.add_argument("--patience", type=positive, default=5)
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    parser.add_argument("--synthetic-weight", type=float, choices=(0.2, 0.5), default=0.2)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-batches", type=int, default=0,
                        help="debug only; 0 means all batches")
    parser.add_argument("--smoke", action="store_true",
                        help="one epoch/tiny batch run for validation, not a formal result")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 - 10000:
        parser.error("seed 必须位于 [0, 2**32 - 10000)")
    if not 0 <= args.gpu_id:
        parser.error("gpu-id 必须非负")
    if not 0 < args.confidence_threshold <= 1:
        parser.error("confidence-threshold 必须位于 (0,1]")
    if args.method != "weighted_joint" and args.synthetic_weight != 0.2:
        # The value is irrelevant for other methods; make the manifest stable.
        args.synthetic_weight = 0.2
    for name in ("data_root", "synthetic_root", "teacher_root", "model_path", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
    except ImportError:
        pass


def read_frame(path: Path, expected_length: int) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"sequence": str})
    if not {"sequence", "label"}.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{path} 必须包含非空 sequence,label")
    frame = frame[["sequence", "label"]].copy()
    frame["sequence"] = frame["sequence"].astype(str).str.strip().str.upper()
    if not frame["sequence"].str.fullmatch(f"[ACGT]{{{expected_length}}}").all():
        raise ValueError(f"{path} 存在长度不是 {expected_length} 的 DNA 序列")
    frame["label"] = pd.to_numeric(frame["label"], errors="raise")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{path} label 不是 0/1")
    frame["label"] = frame["label"].astype(int)
    return frame.reset_index(drop=True)


def fold_indices(size: int, num_folds: int, seed: int):
    shuffled = np.random.RandomState(seed).permutation(size)
    sizes = np.full(num_folds, size // num_folds, dtype=int)
    sizes[: size % num_folds] += 1
    result = []
    cursor = 0
    all_indices = np.arange(size)
    for fold_size in sizes:
        valid = np.sort(shuffled[cursor: cursor + fold_size])
        train = np.setdiff1d(all_indices, valid)
        result.append((train, valid))
        cursor += fold_size
    return result


def load_inputs(args):
    length = TASK_CONFIG[args.task]["length"]
    task_dir = args.data_root / args.task
    train_part = read_frame(task_dir / "train.csv", length)
    dev_part = read_frame(task_dir / "dev.csv", length)
    test = read_frame(task_dir / "test.csv", length)
    pool = pd.concat([train_part, dev_part], ignore_index=True)
    folds = fold_indices(len(pool), 10, args.seed)
    train_idx, valid_idx = folds[args.fold - 1]
    real_train = pool.iloc[train_idx].reset_index(drop=True)
    valid = pool.iloc[valid_idx].reset_index(drop=True)
    synthetic_path = args.synthetic_root / args.task / "synthetic_train.csv"
    synthetic = read_frame(synthetic_path, length)
    if len(synthetic) != 2000 or set(synthetic["label"]) != {0, 1}:
        raise ValueError(f"合成数据数量或标签异常：{synthetic_path}")
    return real_train, valid, test, synthetic, synthetic_path


def stratified_split(frame: pd.DataFrame, seed: int, valid_fraction: float = 0.10):
    train_parts, valid_parts = [], []
    rng = np.random.RandomState(seed)
    for label in (0, 1):
        indices = np.flatnonzero(frame["label"].to_numpy() == label)
        indices = rng.permutation(indices)
        n_valid = max(1, int(round(len(indices) * valid_fraction)))
        valid_parts.append(frame.iloc[indices[:n_valid]])
        train_parts.append(frame.iloc[indices[n_valid:]])
    train = pd.concat(train_parts, ignore_index=True).sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    valid = pd.concat(valid_parts, ignore_index=True).sample(frac=1, random_state=seed + 2).reset_index(drop=True)
    return train, valid


def teacher_model_path(args):
    task_root = args.teacher_root / "grover" / args.task
    candidates = sorted(task_root.glob("fold_*/fold_*/training/model"))
    if len(candidates) != 1:
        raise ValueError(f"每个任务需要唯一的固定教师模型：{task_root}, 找到 {candidates}")
    return candidates[0]


def teacher_cache_path(args):
    # output_dir = <queue-root>/<method>/<task>/fold_<k>
    return args.output_dir.parents[2] / "teacher_predictions_2000" / args.task / "teacher_scores.csv"


def predict_teacher(args, synthetic: pd.DataFrame, cache_path: Path):
    """Run the supplied fixed teacher once per task and cache scores for all 2000 rows."""
    import torch
    import transformers
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_suffix(".lock")
    with lock_path.open("a") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        model_path = teacher_model_path(args)
        metadata_path = cache_path.with_suffix(".json")
        signature = {
            "model": str(model_path),
            "model_sha256": sha256(model_path / "model.safetensors"),
            "model_config_sha256": sha256(model_path / "config.json"),
            "tokenizer_sha256": sha256(model_path / "tokenizer.json"),
            "synthetic_sha256": hashlib.sha256(synthetic.to_csv(index=False).encode()).hexdigest(),
            "rows": len(synthetic),
            "precision": "fp32", "max_length": 512,
        }
        if cache_path.exists() and metadata_path.exists():
            scores = pd.read_csv(cache_path, dtype={"sequence": str})
            metadata = json.loads(metadata_path.read_text())
            if (metadata.get("signature") == signature and metadata.get("scores_sha256") == sha256(cache_path)
                    and len(scores) == len(synthetic) and set(scores["sequence"]) == set(synthetic["sequence"])):
                return scores
        print(json.dumps({"event": "teacher_predict_start", "task": args.task,
                          "model": str(model_path), "rows": len(synthetic)}), flush=True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=True,
            use_fast=True, model_max_length=512, padding_side="right")
        config = transformers.AutoConfig.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=True, num_labels=2)
        config.pad_token_id = tokenizer.pad_token_id
        teacher = transformers.AutoModelForSequenceClassification.from_pretrained(
            str(model_path), config=config, local_files_only=True,
            trust_remote_code=True, attn_implementation="eager")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        teacher.to(device).eval()
        batch_size = min(32, TASK_CONFIG[args.task]["batch"])
        probabilities = []
        for start in range(0, len(synthetic), batch_size):
            sequences = synthetic["sequence"].iloc[start:start + batch_size].tolist()
            tokens = tokenizer(sequences, padding=True, truncation=True, max_length=512, return_tensors="pt")
            tokens = {name: value.to(device) for name, value in tokens.items()
                      if name in {"input_ids", "attention_mask"}}
            with torch.no_grad():
                output = teacher(**tokens)
            probabilities.append(torch.softmax(output.logits.float(), dim=-1).cpu().numpy())
        probabilities = np.concatenate(probabilities)
        labels = synthetic["label"].to_numpy(dtype=int)
        scores = pd.DataFrame({
            "sequence": synthetic["sequence"].tolist(),
            "label": labels,
            "prob_0": probabilities[:, 0],
            "prob_1": probabilities[:, 1],
            "prob_assigned_label": probabilities[np.arange(len(labels)), labels],
            "teacher_predicted_label": probabilities.argmax(axis=1),
        })
        temporary = cache_path.with_suffix(".csv.tmp")
        scores.to_csv(temporary, index=False)
        temporary.replace(cache_path)
        write_json(metadata_path, {"signature": signature, "scores_sha256": sha256(cache_path),
                                   "device": str(device), "created_at": time.time()})
        print(json.dumps({"event": "teacher_predict_complete", "task": args.task,
                          "rows": len(scores), "cache": str(cache_path)}), flush=True)
        del teacher, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return scores


def load_teacher(args, synthetic: pd.DataFrame):
    import torch
    model_path = teacher_model_path(args)
    cache_path = teacher_cache_path(args)
    # Whether a cache already exists must not alter the student's dropout RNG.
    with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
        scores = predict_teacher(args, synthetic, cache_path)
    required = {"sequence", "label", "prob_assigned_label", "teacher_predicted_label"}
    if not required.issubset(scores.columns):
        raise ValueError(f"教师预测文件缺少列：{cache_path}")
    scores = scores[["sequence", "label", "prob_assigned_label", "teacher_predicted_label"]].copy()
    scores["sequence"] = scores["sequence"].astype(str).str.strip().str.upper()
    scores["label"] = pd.to_numeric(scores["label"], errors="raise").astype(int)
    scores["teacher_predicted_label"] = pd.to_numeric(scores["teacher_predicted_label"], errors="raise").astype(int)
    scores["prob_assigned_label"] = pd.to_numeric(scores["prob_assigned_label"], errors="raise").astype(float)
    if not scores["prob_assigned_label"].between(0, 1).all():
        raise ValueError(f"教师预测包含无效概率：{cache_path}")
    if scores["sequence"].duplicated().any():
        raise ValueError(f"教师预测文件 sequence 重复：{cache_path}")
    joined = synthetic.merge(scores, on="sequence", how="left", suffixes=("", "_teacher"))
    if joined["prob_assigned_label"].isna().any():
        raise ValueError(f"教师模型预测没有覆盖全部 synthetic：{cache_path}")
    if not (joined["label"] == joined["label_teacher"]).all():
        raise ValueError(f"教师预测 label 与 synthetic label 不一致：{cache_path}")
    return joined, model_path, cache_path


class SequenceDataset:
    def __init__(self, frame: pd.DataFrame, weights=None):
        self.sequences = frame["sequence"].tolist()
        self.labels = frame["label"].to_numpy(dtype=np.int64)
        if weights is None:
            self.weights = np.ones(len(frame), dtype=np.float32)
        else:
            self.weights = np.asarray(weights, dtype=np.float32)
        if len(self.sequences) != len(self.weights):
            raise ValueError("dataset weight length mismatch")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return {"sequence": self.sequences[index], "label": int(self.labels[index]),
                "weight": float(self.weights[index])}


class Collator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows):
        import torch
        tokens = self.tokenizer(
            [row["sequence"] for row in rows],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "labels": torch.tensor([row["label"] for row in rows], dtype=torch.long),
            "weights": torch.tensor([row["weight"] for row in rows], dtype=torch.float),
        }


def make_loader(frame, weights, tokenizer, max_length, batch_size, shuffle, seed, args):
    import torch
    dataset = SequenceDataset(frame, weights)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        collate_fn=Collator(tokenizer, max_length),
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
    )


def load_model_and_tokenizer(args):
    import torch
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.model_path), local_files_only=True, trust_remote_code=True,
        use_fast=True, model_max_length=512, padding_side="right")
    config = transformers.AutoConfig.from_pretrained(
        str(args.model_path), local_files_only=True, trust_remote_code=True, num_labels=2)
    config.pad_token_id = tokenizer.pad_token_id
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(args.model_path), config=config, local_files_only=True,
        trust_remote_code=True, attn_implementation="eager")
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    # Keep the prescribed logical batch of 128 at 1000 bp on one L20.
    # Recompute activations in backward; batch size and update count do not change.
    if args.task == "H3K4me1":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return model, tokenizer


def device_of(model):
    return next(model.parameters()).device


def autocast_context(args):
    import torch
    if args.precision == "bf16" and torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def clone_state_cpu(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def state_to_model(model, state):
    model.load_state_dict(state, strict=True)


def safe_metric(value):
    value = float(value)
    if not math.isfinite(value):
        raise FloatingPointError(f"Non-finite metric: {value}")
    return value


def metrics_from_arrays(labels, probabilities, loss):
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predicted = probabilities.argmax(axis=1)
    result = {
        "loss": safe_metric(loss),
        "accuracy": safe_metric(accuracy_score(labels, predicted)),
        "f1": safe_metric(f1_score(labels, predicted, average="macro", zero_division=0)),
        "mcc": safe_metric(matthews_corrcoef(labels, predicted)),
        "auprc": safe_metric(average_precision_score(labels, probabilities[:, 1])),
    }
    result["auroc"] = safe_metric(roc_auc_score(labels, probabilities[:, 1])) if len(np.unique(labels)) == 2 else 0.0
    return result


def evaluate(model, loader, args, prediction_path=None):
    import torch
    import torch.nn.functional as F
    model.eval()
    labels_all, probs_all = [], []
    weighted_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device_of(model))
            with autocast_context(args):
                output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                losses = F.cross_entropy(output.logits, batch["labels"], reduction="none")
            n = int(batch["labels"].shape[0])
            weighted_loss += float(losses.detach().float().sum())
            count += n
            labels_all.append(batch["labels"].detach().cpu().numpy())
            probs_all.append(torch.softmax(output.logits.float(), dim=-1).detach().cpu().numpy())
    labels, probabilities = np.concatenate(labels_all), np.concatenate(probs_all)
    if prediction_path is not None:
        np.savez_compressed(prediction_path, labels=labels, probabilities=probabilities)
    return metrics_from_arrays(labels, probabilities, weighted_loss / max(count, 1))


def train_batches(model, loader, optimizer, args):
    import torch
    import torch.nn.functional as F
    model.train()
    if getattr(model, "_frozen_encoder", False):
        model.base_model.eval()
    total_loss = 0.0
    total_count = 0
    steps = 0
    for batch_index, batch in enumerate(loader):
        if args.max_train_batches and batch_index >= args.max_train_batches:
            break
        batch = move_batch(batch, device_of(model))
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(args):
            output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            losses = F.cross_entropy(output.logits, batch["labels"], reduction="none")
            loss = (losses * batch["weights"]).sum() / batch["weights"].sum().clamp_min(1e-6)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss: {float(loss.detach())}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        steps += 1
        n = int(batch["labels"].shape[0])
        total_loss += float(loss.detach().float()) * n
        total_count += n
    return {"loss": total_loss / max(total_count, 1), "examples": total_count, "optimizer_steps": steps}


def make_optimizer(model, learning_rate):
    import torch
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("没有可训练参数")
    return torch.optim.AdamW(parameters, lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.1)


def stage_train(model, tokenizer, train_frame, train_weights, valid_frame, args, stage_dir,
                epochs, selection_name, early_stop=True, stage_seed=42):
    import torch
    stage_dir.mkdir(parents=True, exist_ok=True)
    batch_size = TASK_CONFIG[args.task]["batch"]
    max_length = 512
    valid_loader = make_loader(valid_frame, np.ones(len(valid_frame), dtype=np.float32), tokenizer,
                               max_length, batch_size, False, stage_seed, args)
    optimizer = make_optimizer(model, TASK_CONFIG[args.task]["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1, factor=0.5)
    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        train_loader = make_loader(train_frame, train_weights, tokenizer, max_length, batch_size,
                                   True, stage_seed + epoch, args)
        train_info = train_batches(model, train_loader, optimizer, args)
        validation = evaluate(model, valid_loader, args)
        scheduler.step(validation["mcc"])
        improved = validation["mcc"] > best_score + 1e-12
        if improved:
            best_score = validation["mcc"]
            best_epoch = epoch
            best_state = clone_state_cpu(model)
            bad_epochs = 0
        else:
            bad_epochs += 1
        record = {
            "epoch": epoch,
            "train": train_info,
            "validation": validation,
            "improved": improved,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        write_json(stage_dir / "history.json", history)
        print(json.dumps({"event": "epoch", "stage": stage_dir.name, **record}, ensure_ascii=False), flush=True)
        if early_stop and bad_epochs >= args.patience:
            break
    if best_state is None:
        raise RuntimeError(f"stage {stage_dir} 没有产生 checkpoint")
    state_to_model(model, best_state)
    write_json(stage_dir / "history.json", history)
    torch.save(best_state, stage_dir / "best_state.pt")
    result = {
        "stage": stage_dir.name,
        "selection": selection_name,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation": max(history, key=lambda item: item["validation"]["mcc"])["validation"],
        "train_rows": len(train_frame),
        "train_weight_mean": float(np.mean(train_weights)),
        "optimizer_steps": sum(item["train"]["optimizer_steps"] for item in history),
    }
    write_json(stage_dir / "stage_result.json", result)
    return best_state, result


def reset_classifier(model, seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hidden = int(model.config.hidden_size)
    model.classifier = nn.Linear(hidden, int(model.config.num_labels)).to(device_of(model))
    model._init_weights(model.classifier)


def freeze_encoder(model):
    encoder = getattr(model, getattr(model, "base_model_prefix", "bert"), None)
    if encoder is None:
        encoder = model.base_model
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)
    model._frozen_encoder = True
    encoder.eval()
    return encoder


def save_final_model(model, tokenizer, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir), safe_serialization=False)
    tokenizer.save_pretrained(str(output_dir))


def run_curriculum(model, tokenizer, real_train, synthetic, valid, args, run_dir):
    import torch
    batch_size = TASK_CONFIG[args.task]["batch"]
    max_length = 512
    valid_loader = make_loader(valid, np.ones(len(valid), dtype=np.float32), tokenizer,
                               max_length, batch_size, False, args.seed + args.fold, args)
    optimizer = make_optimizer(model, TASK_CONFIG[args.task]["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1, factor=0.5)
    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    history = []
    epoch_size = len(real_train)
    curriculum_dir = run_dir / "curriculum"
    curriculum_dir.mkdir(parents=True, exist_ok=True)
    total_epochs = 27
    for epoch in range(1, total_epochs + 1):
        ratio = CURRICULUM[(epoch - 1) // 3]
        a, b = ratio
        n_synthetic = int(round(epoch_size * a / (a + b)))
        n_real = epoch_size - n_synthetic
        if args.smoke:
            # Smaller smoke data still follows the exact source ratio.
            smoke_size = min(epoch_size, 90)
            n_synthetic = int(round(smoke_size * a / (a + b)))
            n_real = smoke_size - n_synthetic
        synthetic_part = synthetic.sample(n=n_synthetic, replace=True,
                                          random_state=args.seed + args.fold * 1000 + epoch)
        real_part = real_train.sample(n=n_real, replace=False,
                                      random_state=args.seed + args.fold * 1000 + 100 + epoch)
        train_frame = pd.concat([synthetic_part, real_part], ignore_index=True)
        train_frame = train_frame.sample(frac=1, random_state=args.seed + epoch).reset_index(drop=True)
        train_info = train_batches(
            model,
            make_loader(train_frame, np.ones(len(train_frame), dtype=np.float32), tokenizer,
                        max_length, batch_size, False, args.seed + epoch, args),
            optimizer,
            args,
        )
        validation = evaluate(model, valid_loader, args)
        scheduler.step(validation["mcc"])
        improved = validation["mcc"] > best_score + 1e-12
        if improved:
            best_score = validation["mcc"]
            best_epoch = epoch
            best_state = clone_state_cpu(model)
        record = {"epoch": epoch, "ratio": f"{a}:{b}", "synthetic_rows": n_synthetic,
                  "real_rows": n_real, "train": train_info, "validation": validation,
                  "synthetic_equivalent_epochs": n_synthetic / len(synthetic),
                  "real_equivalent_epochs": n_real / len(real_train),
                  "improved": improved, "learning_rate": float(optimizer.param_groups[0]["lr"])}
        history.append(record)
        write_json(curriculum_dir / "history.json", history)
        print(json.dumps({"event": "curriculum_epoch", **record}, ensure_ascii=False), flush=True)
        if args.smoke and epoch >= 1:
            break
    if best_state is None:
        raise RuntimeError("Curriculum 没有产生 checkpoint")
    state_to_model(model, best_state)
    write_json(curriculum_dir / "history.json", history)
    torch.save(best_state, curriculum_dir / "best_state.pt")
    result = {"stage": "curriculum", "epochs_completed": len(history), "best_epoch": best_epoch,
              "best_validation": max(history, key=lambda x: x["validation"]["mcc"])["validation"],
              "epoch_size": epoch_size, "schedule": [f"{a}:{b}" for a, b in CURRICULUM]}
    result["optimizer_steps"] = sum(item["train"]["optimizer_steps"] for item in history)
    write_json(curriculum_dir / "stage_result.json", result)
    return result


def evaluate_and_save(model, tokenizer, test, args, run_dir):
    batch_size = TASK_CONFIG[args.task]["batch"]
    loader = make_loader(test, np.ones(len(test), dtype=np.float32), tokenizer, 512,
                         batch_size, False, args.seed + 999, args)
    return evaluate(model, loader, args, prediction_path=run_dir / "test_predictions.npz")


def build_method_data(args, real_train, synthetic):
    """Return (train_frame, train_weights, teacher_audit) for one-stage methods."""
    teacher_audit = None
    if args.method == "weighted_joint":
        train = pd.concat([real_train, synthetic], ignore_index=True)
        weights = np.concatenate([
            np.ones(len(real_train), dtype=np.float32),
            np.full(len(synthetic), args.synthetic_weight, dtype=np.float32),
        ])
    elif args.method == "confidence_filter":
        joined, teacher_path, teacher_scores_path = load_teacher(args, synthetic)
        keep = (joined["prob_assigned_label"] >= args.confidence_threshold) & \
               (joined["teacher_predicted_label"] == joined["label"])
        selected = joined.loc[keep, ["sequence", "label"]].reset_index(drop=True)
        if len(selected) == 0 or set(selected["label"]) != {0, 1}:
            raise RuntimeError(f"Confidence Filtering 后样本不足：{len(selected)}")
        train = pd.concat([real_train, selected], ignore_index=True)
        weights = np.ones(len(train), dtype=np.float32)
        teacher_audit = {"teacher_model_path": str(teacher_path), "teacher_scores_path": str(teacher_scores_path),
                         "threshold": args.confidence_threshold,
                         "kept_rows": len(selected), "kept_label_counts": selected["label"].value_counts().sort_index().to_dict()}
    elif args.method == "confidence_weight":
        joined, teacher_path, teacher_scores_path = load_teacher(args, synthetic)
        confidence = np.clip(joined["prob_assigned_label"].to_numpy(dtype=np.float32), 1e-3, 1.0)
        confidence *= len(confidence) / float(confidence.sum())
        selected = joined[["sequence", "label"]].reset_index(drop=True)
        train = pd.concat([real_train, selected], ignore_index=True)
        weights = np.concatenate([np.ones(len(real_train), dtype=np.float32), confidence])
        teacher_audit = {"teacher_model_path": str(teacher_path), "teacher_scores_path": str(teacher_scores_path),
                         "weight_formula": "clip(prob_assigned_label,1e-3,1), mean-normalized",
                         "weight_min": float(confidence.min()), "weight_max": float(confidence.max()),
                         "weight_mean": float(confidence.mean())}
    else:
        raise ValueError(f"not a one-stage method: {args.method}")
    return train.reset_index(drop=True), weights, teacher_audit


def run_one(args):
    import torch
    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("正式训练需要 CUDA；CPU 只用于 smoke 测试")
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前 GPU 不支持 BF16")
    set_seed(args.seed + args.fold)
    if args.smoke:
        args.max_train_batches = args.max_train_batches or 2
    real_train, valid, test, synthetic, synthetic_path = load_inputs(args)
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    complete = run_dir / "run_result.json"
    if complete.exists():
        print(f"skip completed {run_dir}", flush=True)
        return
    model, tokenizer = load_model_and_tokenizer(args)
    audit = {
        "method": args.method, "task": args.task, "fold": args.fold, "seed": args.seed,
        "real_train_rows": len(real_train), "valid_rows": len(valid), "test_rows": len(test),
        "synthetic_rows": len(synthetic), "synthetic_path": str(synthetic_path),
        "synthetic_sha256": sha256(synthetic_path), "model_path": str(args.model_path),
        "model_config_sha256": sha256(args.model_path / "config.json"),
        "learning_rate": TASK_CONFIG[args.task]["lr"], "batch_size": TASK_CONFIG[args.task]["batch"],
        "raw_sequence_length": TASK_CONFIG[args.task]["length"], "tokenizer_max_length": 512,
        "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "training_seed": args.seed + args.fold,
        "runner_sha256": sha256(Path(__file__)),
        "model_weights_sha256": sha256(args.model_path / "pytorch_model.bin"),
        "real_input_sha256": {split: sha256(args.data_root / args.task / f"{split}.csv")
                              for split in ("train", "dev", "test")},
        "gradient_checkpointing": bool(model.is_gradient_checkpointing),
        "smoke": args.smoke,
    }
    write_json(run_dir / "run_config.json", {**audit, **{key: value for key, value in vars(args).items() if key not in {"output_dir"}}})
    np.savez_compressed(run_dir / "fold_indices.npz",
                        real_train=np.arange(len(real_train), dtype=np.int64),
                        real_validation=np.arange(len(valid), dtype=np.int64))
    stage_results = []
    teacher_audit = None
    max_epochs = 1 if args.smoke else args.max_epochs
    patience = 1 if args.smoke else args.patience
    args.patience = patience
    if args.method in {"weighted_joint", "confidence_filter", "confidence_weight"}:
        train, weights, teacher_audit = build_method_data(args, real_train, synthetic)
        if args.smoke:
            args.max_train_batches = args.max_train_batches or 2
        _, result = stage_train(model, tokenizer, train, weights, valid, args, run_dir / "training",
                                max_epochs, "real_dev_mcc", True, args.seed + args.fold)
        stage_results.append(result)
    elif args.method == "synthetic_to_real":
        syn_train, syn_valid = stratified_split(synthetic, args.seed + args.fold)
        ones_syn = np.ones(len(syn_train), dtype=np.float32)
        state, result = stage_train(model, tokenizer, syn_train, ones_syn, syn_valid, args,
                                    run_dir / "stage1_synthetic", max_epochs, "synthetic_dev_mcc", True,
                                    args.seed + args.fold)
        stage_results.append(result)
        state_to_model(model, state)
        ones_real = np.ones(len(real_train), dtype=np.float32)
        _, result = stage_train(model, tokenizer, real_train, ones_real, valid, args,
                                run_dir / "stage2_real", max_epochs, "real_dev_mcc", True,
                                args.seed + args.fold + 100)
        stage_results.append(result)
    elif args.method == "real_to_synthetic_to_real":
        ones_real = np.ones(len(real_train), dtype=np.float32)
        state, result = stage_train(model, tokenizer, real_train, ones_real, valid, args,
                                    run_dir / "stage1_real", max_epochs, "real_dev_mcc", True,
                                    args.seed + args.fold)
        stage_results.append(result)
        state_to_model(model, state)
        syn_train, syn_valid = stratified_split(synthetic, args.seed + args.fold + 200)
        ones_syn = np.ones(len(syn_train), dtype=np.float32)
        state, result = stage_train(model, tokenizer, syn_train, ones_syn, syn_valid, args,
                                    run_dir / "stage2_synthetic", max_epochs, "synthetic_dev_mcc", True,
                                    args.seed + args.fold + 200)
        stage_results.append(result)
        state_to_model(model, state)
        _, result = stage_train(model, tokenizer, real_train, ones_real, valid, args,
                                run_dir / "stage3_real", max_epochs, "real_dev_mcc", True,
                                args.seed + args.fold + 300)
        stage_results.append(result)
    elif args.method == "representation_pretrain":
        syn_train, syn_valid = stratified_split(synthetic, args.seed + args.fold)
        ones_syn = np.ones(len(syn_train), dtype=np.float32)
        state, result = stage_train(model, tokenizer, syn_train, ones_syn, syn_valid, args,
                                    run_dir / "stage1_synthetic_encoder", max_epochs, "synthetic_dev_mcc", True,
                                    args.seed + args.fold)
        stage_results.append(result)
        state_to_model(model, state)
        reset_classifier(model, args.seed + args.fold + 400)
        freeze_encoder(model)
        audit["representation_trainable_parameters"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        _, result = stage_train(model, tokenizer, real_train, np.ones(len(real_train), dtype=np.float32), valid, args,
                                run_dir / "stage2_real_head", max_epochs, "real_dev_mcc", True,
                                args.seed + args.fold + 400)
        stage_results.append(result)
    elif args.method == "curriculum_mixing":
        result = run_curriculum(model, tokenizer, real_train, synthetic, valid, args, run_dir)
        stage_results.append(result)
    else:
        raise ValueError(args.method)
    final_model_dir = run_dir / "final_model"
    save_final_model(model, tokenizer, final_model_dir)
    test_metrics = evaluate_and_save(model, tokenizer, test, args, run_dir)
    result = {
        **audit,
        "stage_results": stage_results,
        "teacher_audit": teacher_audit,
        "test": test_metrics,
        "completed_at": time.time(),
    }
    write_json(complete, result)
    write_json(run_dir / "stage_history.json", stage_results)
    print(json.dumps({"event": "run_complete", "method": args.method, "task": args.task,
                      "fold": args.fold, "test": test_metrics}, ensure_ascii=False), flush=True)


def main():
    args = parse_args()
    # The queue sets CUDA_VISIBLE_DEVICES itself.  For a direct invocation,
    # make --gpu-id select the requested physical device before importing
    # torch/cuda.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    run_one(args)


if __name__ == "__main__":
    main()
