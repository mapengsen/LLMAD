from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALPHAGENOME_API_ROOT = PROJECT_ROOT / "compared_models" / "models" / "alphagenome"
ALPHAGENOME_RESEARCH_ROOT = (
    PROJECT_ROOT / "compared_models" / "models" / "alphagenome_research"
)
for source_root in (ALPHAGENOME_API_ROOT / "src", ALPHAGENOME_RESEARCH_ROOT / "src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

import haiku as hk
import jax
import jax.numpy as jnp
import jmp
import optax
import orbax.checkpoint as ocp

from alphagenome_research.model import model as alphagenome_model


EXPECTED_CHECKPOINT_PARAMETER_COUNT = 450_452_613
EXPECTED_TRAINABLE_PARAMETER_COUNT = 403_922_057
EXPECTED_REMOVED_HEAD_MODULES = 32
SUPPORTED_TASKS = (
    "enhancers",
    "promoter_all",
    "H2AFZ",
    "H3K4me1",
    "splice_sites_donors",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "AlphaGenome 在 revised NT 二分类任务上的单机多 PPU、全主干参数、"
            "普通行级 K-fold 微调。"
        )
    )
    parser.add_argument("--task-name", choices=SUPPORTED_TASKS, default="enhancers")
    parser.add_argument(
        "--train-parquet",
        default=str(PROJECT_ROOT / "data" / "NT" / "enhancers" / "train.parquet"),
    )
    parser.add_argument(
        "--test-parquet",
        default=str(PROJECT_ROOT / "data" / "NT" / "enhancers" / "test.parquet"),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            ALPHAGENOME_RESEARCH_ROOT / "weights" / "alphagenome-all-folds"
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-folds", type=int, default=4)
    parser.add_argument("--fold-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=10_000)
    parser.add_argument("--per-device-batch-size", type=int, default=16)
    parser.add_argument("--eval-per-device-batch-size", type=int, default=16)
    parser.add_argument("--num-devices", type=int, default=4)
    parser.add_argument(
        "--device-platform",
        choices=("gpu", "cpu"),
        default="gpu",
        help="正式训练必须为 gpu；cpu 仅用于多设备 plan-only 预检。",
    )
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--scheduler-patience", type=int, default=1)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=0,
        help="0 表示跑完每个 epoch；仅冒烟测试时设为正整数。",
    )
    parser.add_argument(
        "--compilation-cache-dir",
        default=str(PROJECT_ROOT / ".cache" / "jax_alphagenome_ppu_kfold"),
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="完成环境、数据、fold 和 checkpoint 检查后打印配置，不训练也不写结果。",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.num_devices not in (4, 8):
        raise ValueError("本入口支持四卡或八卡训练，--num-devices 必须为 4 或 8")
    if args.device_platform != "gpu" and not args.plan_only:
        raise ValueError("--device-platform=cpu 只允许与 --plan-only 一起使用")
    if args.num_folds < 2:
        raise ValueError("--num-folds 必须至少为 2")
    if args.seed < 0 or args.fold_seed < 0:
        raise ValueError("--seed 和 --fold-seed 必须是非负整数")
    if args.max_epochs <= 0:
        raise ValueError("--max-epochs 必须大于 0")
    if args.per_device_batch_size <= 0 or args.eval_per_device_batch_size <= 0:
        raise ValueError("train/eval per-device batch size 必须大于 0")
    if args.sequence_length < 2048 or args.sequence_length % 2048 != 0:
        raise ValueError("AlphaGenome --sequence-length 必须是不小于 2048 的 2048 倍数")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate 必须大于 0")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay 不能小于 0")
    if not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1:
        raise ValueError("Adam beta 必须位于 [0, 1)")
    if args.adam_epsilon <= 0:
        raise ValueError("--adam-epsilon 必须大于 0")
    if args.gradient_clip <= 0:
        raise ValueError("--gradient-clip 必须大于 0")
    if args.scheduler_patience < 0:
        raise ValueError("--scheduler-patience 不能小于 0")
    if not 0 < args.scheduler_factor < 1:
        raise ValueError("--scheduler-factor 必须位于 (0, 1)")
    if args.early_stopping_patience <= 0:
        raise ValueError("--early-stopping-patience 必须大于 0")
    if args.early_stopping_threshold < 0:
        raise ValueError("--early-stopping-threshold 不能小于 0")
    if args.log_every <= 0:
        raise ValueError("--log-every 必须大于 0")
    if args.max_steps_per_epoch < 0:
        raise ValueError("--max-steps-per-epoch 不能小于 0")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_nt_split(path: Path, sequence_length: int) -> tuple[list[str], np.ndarray]:
    dataframe = pd.read_parquet(path)
    required_columns = {"sequence", "label"}
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"{path} 缺少列: {missing_columns}")
    if dataframe[list(required_columns)].isna().any().any():
        raise ValueError(f"{path} 含 sequence/label 空值")

    sequences = dataframe["sequence"].astype(str).str.upper().tolist()
    labels = dataframe["label"].to_numpy(dtype=np.int32, copy=True)
    if not sequences:
        raise ValueError(f"{path} 为空")
    label_values = sorted(np.unique(labels).tolist())
    if label_values != [0, 1]:
        raise ValueError(f"{path} 要求二分类标签 [0, 1]，收到 {label_values}")

    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int32)
    if int(lengths.min()) <= 0:
        raise ValueError(f"{path} 含空序列")
    if int(lengths.max()) > sequence_length:
        raise ValueError(
            f"{path} 最长序列 {int(lengths.max())} 超过 model length {sequence_length}"
        )
    for row_index, sequence in enumerate(sequences):
        try:
            sequence.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError(f"{path} 第 {row_index} 行不是 ASCII DNA 序列") from exc
    return sequences, labels


def split_summary(sequences: list[str], labels: np.ndarray) -> dict[str, Any]:
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int32)
    unique_labels, counts = np.unique(labels, return_counts=True)
    return {
        "samples": len(sequences),
        "label_counts": {
            str(int(label)): int(count)
            for label, count in zip(unique_labels, counts, strict=True)
        },
        "minimum_sequence_length": int(lengths.min()),
        "maximum_sequence_length": int(lengths.max()),
    }


def build_row_kfold_indices(
    num_samples: int, num_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Matches sklearn KFold(n_splits, shuffle=True, random_state=seed)."""
    indices = np.arange(num_samples, dtype=np.int64)
    np.random.RandomState(seed).shuffle(indices)
    fold_sizes = np.full(num_folds, num_samples // num_folds, dtype=np.int64)
    fold_sizes[: num_samples % num_folds] += 1

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + int(fold_size)
        # BaseCrossValidator materializes each shuffled fold through a boolean
        # mask, so both returned index arrays are in original row order.
        validation_mask = np.zeros(num_samples, dtype=bool)
        validation_mask[indices[start:stop]] = True
        validation_indices = np.flatnonzero(validation_mask).astype(
            np.int64, copy=False
        )
        training_indices = np.flatnonzero(~validation_mask).astype(
            np.int64, copy=False
        )
        folds.append((training_indices, validation_indices))
        current = stop
    return folds


def indices_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()


def fold_plan(
    folds: list[tuple[np.ndarray, np.ndarray]],
    train_global_batch_size: int,
    eval_global_batch_size: int,
) -> list[dict[str, Any]]:
    result = []
    for fold_id, (training_indices, validation_indices) in enumerate(folds):
        result.append(
            {
                "fold_id_zero_based": fold_id,
                "fold_number_one_based": fold_id + 1,
                "training_samples": int(training_indices.size),
                "validation_samples": int(validation_indices.size),
                "training_steps_per_full_epoch": math.ceil(
                    training_indices.size / train_global_batch_size
                ),
                "validation_steps": math.ceil(
                    validation_indices.size / eval_global_batch_size
                ),
                "training_indices_sha256": indices_sha256(training_indices),
                "validation_indices_sha256": indices_sha256(validation_indices),
            }
        )
    return result


_BASE_LOOKUP = np.full(256, -1, dtype=np.int16)
for _base_index, _base in enumerate(b"ACGT"):
    _BASE_LOOKUP[_base] = _base_index
for _base_index, _base in enumerate(b"acgt"):
    _BASE_LOOKUP[_base] = _base_index


def one_hot_encode_batch(
    sequences: list[str], sequence_length: int
) -> tuple[np.ndarray, np.ndarray]:
    encoded = np.zeros((len(sequences), sequence_length, 4), dtype=np.float32)
    base_mask = np.zeros((len(sequences), sequence_length), dtype=np.float32)
    for batch_index, sequence in enumerate(sequences):
        byte_values = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
        base_indices = _BASE_LOOKUP[byte_values]
        valid_positions = np.flatnonzero(base_indices >= 0)
        encoded[batch_index, valid_positions, base_indices[valid_positions]] = 1.0
        base_mask[batch_index, : len(sequence)] = 1.0
    return encoded, base_mask


def build_forward() -> hk.TransformedWithState:
    mixed_precision_policy = jmp.get_policy(
        "params=float32,compute=bfloat16,output=bfloat16"
    )

    @hk.transform_with_state
    def forward(dna_sequence: jax.Array, base_mask: jax.Array) -> jax.Array:
        organism_index = jnp.zeros((dna_sequence.shape[0],), dtype=jnp.int32)
        with hk.mixed_precision.push_policy(
            alphagenome_model.AlphaGenome, mixed_precision_policy
        ):
            _, embeddings = alphagenome_model.AlphaGenome(
                {},
                freeze_trunk_embeddings=False,
                num_organisms=2,
            )(dna_sequence, organism_index)
        embeddings_1bp = embeddings.embeddings_1bp.astype(jnp.float32)
        expanded_mask = base_mask.astype(jnp.float32)[..., None]
        pooled_embeddings = jnp.sum(embeddings_1bp * expanded_mask, axis=1)
        pooled_embeddings /= jnp.maximum(jnp.sum(expanded_mask, axis=1), 1.0)
        return hk.Linear(2, name="nt_classifier")(pooled_embeddings)

    return forward


def initialize_classifier_params(seed: int) -> hk.Params:
    @hk.without_apply_rng
    @hk.transform
    def classifier_only(inputs: jax.Array) -> jax.Array:
        return hk.Linear(2, name="nt_classifier")(inputs)

    cpu_devices = jax.devices("cpu")
    if cpu_devices:
        with jax.default_device(cpu_devices[0]):
            return classifier_only.init(
                jax.random.PRNGKey(seed),
                jnp.zeros((1, 1536), dtype=jnp.float32),
            )
    return classifier_only.init(
        jax.random.PRNGKey(seed), jnp.zeros((1, 1536), dtype=jnp.float32)
    )


def restore_trainable_tree(
    checkpoint_path: Path, seed: int
) -> tuple[hk.Params, hk.State, dict[str, int]]:
    restored_params, restored_state = ocp.StandardCheckpointer().restore(
        str(checkpoint_path), target=None, strict=False
    )
    trainable_params = {
        module_name: module_params
        for module_name, module_params in restored_params.items()
        if not module_name.startswith("alphagenome/head/")
    }
    trainable_state = {
        module_name: module_state
        for module_name, module_state in restored_state.items()
        if not module_name.startswith("alphagenome/head/")
    }
    removed_head_modules = len(restored_params) - len(trainable_params)
    classifier_params = initialize_classifier_params(seed)
    trainable_params = hk.data_structures.merge(trainable_params, classifier_params)
    checkpoint_parameter_count = sum(
        int(parameter.size)
        for parameter in jax.tree_util.tree_leaves(restored_params)
    )
    trainable_parameter_count = sum(
        int(parameter.size)
        for parameter in jax.tree_util.tree_leaves(trainable_params)
    )
    metadata = {
        "checkpoint_parameter_count": checkpoint_parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "removed_pretrained_head_modules": removed_head_modules,
    }
    expected = {
        "checkpoint_parameter_count": EXPECTED_CHECKPOINT_PARAMETER_COUNT,
        "trainable_parameter_count": EXPECTED_TRAINABLE_PARAMETER_COUNT,
        "removed_pretrained_head_modules": EXPECTED_REMOVED_HEAD_MODULES,
    }
    if metadata != expected:
        raise RuntimeError(
            "AlphaGenome checkpoint/trainable tree 与锁定版本不一致："
            f"expected={expected}, actual={metadata}"
        )
    return trainable_params, trainable_state, metadata


def build_weight_decay_mask(params: hk.Params) -> hk.Params:
    return hk.data_structures.map(
        lambda _module_name, _parameter_name, value: value.ndim > 1,
        params,
    )


def build_optimizer(
    args: argparse.Namespace, params: hk.Params
) -> optax.GradientTransformation:
    # AdamW is decomposed so the epoch-level ReduceLROnPlateau LR can be passed
    # dynamically without resetting Adam moments. One-dimensional bias/norm
    # parameters are excluded from decoupled weight decay, as in common AdamW
    # parameter grouping.
    return optax.chain(
        optax.clip_by_global_norm(float(args.gradient_clip)),
        optax.scale_by_adam(
            b1=float(args.adam_beta1),
            b2=float(args.adam_beta2),
            eps=float(args.adam_epsilon),
        ),
        optax.add_decayed_weights(
            float(args.weight_decay), mask=build_weight_decay_mask(params)
        ),
    )


def synchronize_state(state: hk.State) -> hk.State:
    def synchronize_leaf(value: jax.Array) -> jax.Array:
        if jnp.issubdtype(value.dtype, jnp.inexact):
            return jax.lax.pmean(value, "data")
        return jax.lax.pmax(value, "data")

    return jax.tree_util.tree_map(synchronize_leaf, state)


def build_parallel_train_step(
    forward: hk.TransformedWithState,
    optimizer: optax.GradientTransformation,
):
    def train_step(
        params: hk.Params,
        state: hk.State,
        optimizer_state: optax.OptState,
        dna_sequence: jax.Array,
        base_mask: jax.Array,
        labels: jax.Array,
        sample_mask: jax.Array,
        learning_rate: jax.Array,
    ):
        def local_objective(current_params: hk.Params, current_state: hk.State):
            logits, next_state = forward.apply(
                current_params,
                current_state,
                None,
                dna_sequence,
                base_mask,
            )
            logits = logits.astype(jnp.float32)
            per_sample_loss = optax.softmax_cross_entropy_with_integer_labels(
                logits, labels
            )
            local_loss_sum = jnp.sum(per_sample_loss * sample_mask)
            global_sample_count = jax.lax.psum(jnp.sum(sample_mask), "data")
            objective = local_loss_sum / jnp.maximum(global_sample_count, 1.0)
            return objective, (next_state, logits, local_loss_sum)

        (
            local_mean_contribution,
            (next_state, logits, local_loss_sum),
        ), gradients = jax.value_and_grad(local_objective, has_aux=True)(params, state)
        gradients = jax.lax.psum(gradients, "data")
        loss = jax.lax.psum(local_mean_contribution, "data")
        correct = jnp.sum((jnp.argmax(logits, axis=-1) == labels) * sample_mask)
        correct = jax.lax.psum(correct, "data")
        sample_count = jax.lax.psum(jnp.sum(sample_mask), "data")
        gradient_norm = optax.global_norm(gradients)
        raw_updates, next_optimizer_state = optimizer.update(
            gradients, optimizer_state, params
        )
        updates = jax.tree_util.tree_map(
            lambda update: -learning_rate * update, raw_updates
        )
        update_norm = optax.global_norm(updates)
        next_params = optax.apply_updates(params, updates)
        next_state = synchronize_state(next_state)
        metrics = {
            "loss": loss,
            "accuracy": correct / jnp.maximum(sample_count, 1.0),
            "gradient_norm": gradient_norm,
            "update_norm": update_norm,
            "sample_count": sample_count,
            "loss_sum": jax.lax.psum(local_loss_sum, "data"),
        }
        return next_params, next_state, next_optimizer_state, metrics

    return jax.pmap(
        train_step,
        axis_name="data",
        in_axes=(0, 0, 0, 0, 0, 0, 0, None),
        donate_argnums=(0, 1, 2),
    )


def build_parallel_eval_step(forward: hk.TransformedWithState):
    def eval_step(
        params: hk.Params,
        state: hk.State,
        dna_sequence: jax.Array,
        base_mask: jax.Array,
    ) -> jax.Array:
        logits, _ = forward.apply(
            params, state, None, dna_sequence, base_mask
        )
        return logits.astype(jnp.float32)

    return jax.pmap(eval_step, axis_name="data")


def replicate_optimizer_state(
    optimizer: optax.GradientTransformation,
    replicated_params: hk.Params,
) -> optax.OptState:
    return jax.pmap(optimizer.init)(replicated_params)


def make_sharded_batch(
    sequences: list[str],
    labels: np.ndarray,
    indices: np.ndarray,
    *,
    num_devices: int,
    per_device_batch_size: int,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    global_batch_size = num_devices * per_device_batch_size
    valid_count = int(indices.size)
    if valid_count <= 0 or valid_count > global_batch_size:
        raise ValueError(
            f"batch valid_count 应位于 [1, {global_batch_size}]，收到 {valid_count}"
        )
    selected_sequences = [sequences[int(index)] for index in indices]
    selected_labels = labels[indices].astype(np.int32, copy=False)
    padding_count = global_batch_size - valid_count
    if padding_count:
        selected_sequences.extend([""] * padding_count)
        selected_labels = np.pad(selected_labels, (0, padding_count))
    sample_mask = np.concatenate(
        (
            np.ones(valid_count, dtype=np.float32),
            np.zeros(padding_count, dtype=np.float32),
        )
    )
    encoded, base_mask = one_hot_encode_batch(selected_sequences, sequence_length)
    return (
        encoded.reshape(num_devices, per_device_batch_size, sequence_length, 4),
        base_mask.reshape(num_devices, per_device_batch_size, sequence_length),
        selected_labels.reshape(num_devices, per_device_batch_size),
        sample_mask.reshape(num_devices, per_device_batch_size),
        valid_count,
    )


def metric_scalars(metrics: dict[str, jax.Array]) -> dict[str, float]:
    host_metrics = jax.device_get(metrics)
    return {
        name: float(np.asarray(value).reshape(-1)[0])
        for name, value in host_metrics.items()
    }


def unreplicate_to_host(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda value: np.asarray(jax.device_get(value[0])), tree
    )


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def binary_metrics_from_probabilities(
    probabilities: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    if probabilities.shape != (labels.size, 2):
        raise ValueError(
            f"probabilities shape={probabilities.shape} 与 labels={labels.shape} 不匹配"
        )
    predictions = np.argmax(probabilities, axis=-1).astype(np.int32)
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    accuracy = (tp + tn) / labels.size
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    clipped = np.clip(probabilities[np.arange(labels.size), labels], 1e-12, 1.0)
    loss = float(-np.mean(np.log(clipped)))
    return {
        "loss": loss,
        "accuracy": float(accuracy),
        "mcc": float(mcc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "samples": int(labels.size),
    }


def evaluate_indices(
    *,
    sequences: list[str],
    labels: np.ndarray,
    indices: np.ndarray,
    replicated_params: hk.Params,
    replicated_state: hk.State,
    eval_step: Any,
    num_devices: int,
    per_device_batch_size: int,
    sequence_length: int,
) -> tuple[dict[str, Any], np.ndarray]:
    global_batch_size = num_devices * per_device_batch_size
    probability_chunks: list[np.ndarray] = []
    expected_labels = labels[indices]
    for start in range(0, indices.size, global_batch_size):
        batch_indices = indices[start : start + global_batch_size]
        (
            encoded,
            base_mask,
            _sharded_labels,
            _sample_mask,
            valid_count,
        ) = make_sharded_batch(
            sequences,
            labels,
            batch_indices,
            num_devices=num_devices,
            per_device_batch_size=per_device_batch_size,
            sequence_length=sequence_length,
        )
        logits = eval_step(replicated_params, replicated_state, encoded, base_mask)
        host_logits = np.asarray(jax.device_get(logits)).reshape(global_batch_size, 2)
        probability_chunks.append(softmax_numpy(host_logits[:valid_count]))
    probabilities = np.concatenate(probability_chunks, axis=0)
    if probabilities.shape[0] != indices.size:
        raise RuntimeError(
            f"评估输出数量 {probabilities.shape[0]} != 预期 {indices.size}"
        )
    metrics = binary_metrics_from_probabilities(probabilities, expected_labels)
    return metrics, probabilities


def train_one_epoch(
    *,
    sequences: list[str],
    labels: np.ndarray,
    epoch_indices: np.ndarray,
    replicated_params: hk.Params,
    replicated_state: hk.State,
    replicated_optimizer_state: optax.OptState,
    train_step: Any,
    learning_rate: float,
    num_devices: int,
    per_device_batch_size: int,
    sequence_length: int,
    log_every: int,
    fold_id: int,
    epoch: int,
    max_steps_per_epoch: int,
) -> tuple[hk.Params, hk.State, optax.OptState, dict[str, Any]]:
    global_batch_size = num_devices * per_device_batch_size
    total_steps = math.ceil(epoch_indices.size / global_batch_size)
    if max_steps_per_epoch:
        total_steps = min(total_steps, max_steps_per_epoch)
    epoch_start = time.perf_counter()
    loss_sum = 0.0
    correct_sum = 0.0
    sample_count = 0
    last_metrics: dict[str, float] = {}

    for step_index in range(total_steps):
        batch_indices = epoch_indices[
            step_index * global_batch_size : (step_index + 1) * global_batch_size
        ]
        encoded, base_mask, sharded_labels, sample_mask, valid_count = make_sharded_batch(
            sequences,
            labels,
            batch_indices,
            num_devices=num_devices,
            per_device_batch_size=per_device_batch_size,
            sequence_length=sequence_length,
        )
        step_start = time.perf_counter()
        (
            replicated_params,
            replicated_state,
            replicated_optimizer_state,
            device_metrics,
        ) = train_step(
            replicated_params,
            replicated_state,
            replicated_optimizer_state,
            encoded,
            base_mask,
            sharded_labels,
            sample_mask,
            np.float32(learning_rate),
        )
        last_metrics = metric_scalars(device_metrics)
        step_seconds = time.perf_counter() - step_start
        if not all(math.isfinite(value) for value in last_metrics.values()):
            raise FloatingPointError(
                f"fold={fold_id} epoch={epoch} step={step_index + 1} 出现非有限指标："
                f"{last_metrics}"
            )
        loss_sum += last_metrics["loss"] * valid_count
        correct_sum += last_metrics["accuracy"] * valid_count
        sample_count += valid_count
        completed_steps = step_index + 1
        if (
            completed_steps == 1
            or completed_steps % log_every == 0
            or completed_steps == total_steps
        ):
            print(
                json.dumps(
                    {
                        "event": "train_step",
                        "fold_id": fold_id,
                        "epoch": epoch,
                        "step": completed_steps,
                        "steps": total_steps,
                        "learning_rate": learning_rate,
                        "valid_samples": valid_count,
                        "step_seconds": step_seconds,
                        **last_metrics,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )

    epoch_seconds = time.perf_counter() - epoch_start
    return (
        replicated_params,
        replicated_state,
        replicated_optimizer_state,
        {
            "loss": loss_sum / sample_count,
            "accuracy": correct_sum / sample_count,
            "samples": sample_count,
            "steps": total_steps,
            "wall_seconds": epoch_seconds,
            "samples_per_second": sample_count / epoch_seconds,
            "last_gradient_norm": last_metrics["gradient_norm"],
            "last_update_norm": last_metrics["update_norm"],
        },
    )


def aggregate_scalar_metric(values: Iterable[float]) -> dict[str, float]:
    values = [float(value) for value in values]
    if not values:
        raise ValueError("不能汇总空指标")
    if len(values) == 1:
        return {"mean": values[0], "sample_std": 0.0, "sem": 0.0}
    sample_std = statistics.stdev(values)
    return {
        "mean": statistics.mean(values),
        "sample_std": sample_std,
        "sem": sample_std / math.sqrt(len(values)),
    }


def save_best_checkpoint(
    checkpoint_dir: Path,
    params: hk.Params,
    state: hk.State,
    metadata: dict[str, Any],
) -> None:
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(
        str(checkpoint_dir),
        {"params": params, "state": state},
        force=False,
        custom_metadata=metadata,
    )
    checkpointer.wait_until_finished()


def build_protocol_config(
    args: argparse.Namespace,
    *,
    train_path: Path,
    test_path: Path,
    checkpoint_path: Path,
    train_sequences: list[str],
    train_labels: np.ndarray,
    test_sequences: list[str],
    test_labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    devices: list[jax.Device],
    parameter_metadata: dict[str, int],
) -> dict[str, Any]:
    global_batch_size = args.num_devices * args.per_device_batch_size
    eval_global_batch_size = args.num_devices * args.eval_per_device_batch_size
    return {
        "schema_version": 1,
        "task": f"revised_nt_{args.task_name}",
        "task_name": args.task_name,
        "model": "alphagenome-all-folds",
        "finetune_method": "full_alphagenome_trunk_plus_nt_linear_classifier",
        "physical_ppu_ids_rank_order": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "jax_devices": [str(device) for device in devices],
        "jax_device_platform": args.device_platform,
        "num_devices": args.num_devices,
        "cross_validation": {
            "kind": "ordinary_row_level_kfold",
            "implementation_equivalent_to": (
                "sklearn.model_selection.KFold("
                f"n_splits={args.num_folds}, shuffle=True, "
                f"random_state={args.fold_seed})"
            ),
            "num_folds": args.num_folds,
            "fold_ids_zero_based": list(range(args.num_folds)),
            "shuffle": True,
            "seed": args.fold_seed,
            "fixed_test_excluded_from_kfold": True,
            "plan": fold_plan(folds, global_batch_size, eval_global_batch_size),
        },
        "data": {
            "train_parquet": str(train_path),
            "train_sha256": sha256_file(train_path),
            "train": split_summary(train_sequences, train_labels),
            "test_parquet": str(test_path),
            "test_sha256": sha256_file(test_path),
            "test": split_summary(test_sequences, test_labels),
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "metadata_sha256": sha256_file(checkpoint_path / "_METADATA"),
            **parameter_metadata,
        },
        "input_and_readout": {
            "raw_sequence_length": max(map(len, train_sequences)),
            "model_sequence_length": args.sequence_length,
            "padding": "right_zero_pad_to_2048bp",
            "unknown_bases": "zero_one_hot_but_included_in_valid_length_mask",
            "organism_index": 0,
            "organism_index_meaning": "human; revised NT has no per-row species ID",
            "representation": "final_1bp_embedding",
            "pooling": "masked_mean_over_original_sequence_length",
            "classifier": "Linear(1536, 2)",
            "reverse_complement_augmentation": False,
        },
        "optimization": {
            "loss": "softmax_cross_entropy",
            "optimizer": "AdamW",
            "initial_learning_rate": args.learning_rate,
            "adam_beta1": args.adam_beta1,
            "adam_beta2": args.adam_beta2,
            "adam_epsilon": args.adam_epsilon,
            "weight_decay": args.weight_decay,
            "weight_decay_mask": "ndim_gt_1; excludes bias and norm vectors",
            "max_global_gradient_norm": args.gradient_clip,
            "per_device_train_batch_size": args.per_device_batch_size,
            "global_train_batch_size": global_batch_size,
            "per_device_eval_batch_size": args.eval_per_device_batch_size,
            "global_eval_batch_size": eval_global_batch_size,
            "gradient_accumulation_steps": 1,
            "scheduler": "ReduceLROnPlateau",
            "scheduler_metric": "validation_mcc",
            "scheduler_mode": "max",
            "scheduler_patience": args.scheduler_patience,
            "scheduler_factor": args.scheduler_factor,
            "warmup_steps": 0,
            "max_epochs": args.max_epochs,
            "early_stopping_metric": "validation_mcc",
            "early_stopping_mode": "max",
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_threshold": args.early_stopping_threshold,
            "evaluation_strategy": "epoch",
            "checkpoint_strategy": "best_validation_mcc_only",
            "seed": args.seed,
            "fold_seed": args.fold_seed,
        },
        "precision": {
            "parameters": "float32",
            "alphagenome_compute": "bfloat16",
            "alphagenome_output": "bfloat16",
            "classifier_and_loss": "float32",
            "gradient_checkpointing": False,
        },
        "reporting": {
            "primary_metric": "mcc",
            "per_fold_fixed_test": True,
            "aggregate": "mean_sample_std_sem_over_4_folds",
            "soft_voting_test_ensemble": True,
        },
        "max_steps_per_epoch": args.max_steps_per_epoch,
    }


def ensure_manifest_compatible(path: Path, config: dict[str, Any]) -> None:
    if not path.exists():
        write_json(path, config)
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    if existing != config:
        raise RuntimeError(
            f"已有运行配置与当前配置不一致，拒绝混写：{path}"
        )


def load_completed_fold(fold_dir: Path) -> tuple[dict[str, Any], np.ndarray] | None:
    summary_path = fold_dir / "fold_summary.json"
    probabilities_path = fold_dir / "test_probabilities.npy"
    checkpoint_dir = fold_dir / "best_checkpoint"
    required = [summary_path, probabilities_path, checkpoint_dir / "_METADATA"]
    if all(path.exists() for path in required):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        probabilities = np.load(probabilities_path)
        return summary, probabilities
    if fold_dir.exists():
        raise RuntimeError(
            f"发现未完成的 fold 目录，拒绝自动覆盖或猜测恢复点：{fold_dir}"
        )
    return None


def run_fold(
    *,
    args: argparse.Namespace,
    fold_id: int,
    training_indices: np.ndarray,
    validation_indices: np.ndarray,
    train_sequences: list[str],
    train_labels: np.ndarray,
    test_sequences: list[str],
    test_labels: np.ndarray,
    checkpoint_path: Path,
    output_dir: Path,
    devices: list[jax.Device],
) -> tuple[dict[str, Any], np.ndarray, dict[str, int]]:
    fold_dir = output_dir / f"fold_{fold_id}"
    completed = load_completed_fold(fold_dir)
    if completed is not None:
        print(f"fold={fold_id} 已完整完成，复用现有结果。", flush=True)
        summary, probabilities = completed
        metadata = {
            key: int(summary["parameters"][key])
            for key in (
                "checkpoint_parameter_count",
                "trainable_parameter_count",
                "removed_pretrained_head_modules",
            )
        }
        return summary, probabilities, metadata

    fold_dir.mkdir(parents=True, exist_ok=False)
    history_path = fold_dir / "epoch_history.jsonl"
    fold_start = time.perf_counter()
    restore_start = time.perf_counter()
    params, state, parameter_metadata = restore_trainable_tree(
        checkpoint_path, args.seed
    )
    restore_seconds = time.perf_counter() - restore_start
    forward = build_forward()
    optimizer = build_optimizer(args, params)
    train_step = build_parallel_train_step(forward, optimizer)
    eval_step = build_parallel_eval_step(forward)

    replicated_params = jax.device_put_replicated(params, devices)
    replicated_state = jax.device_put_replicated(state, devices)
    replicated_optimizer_state = replicate_optimizer_state(
        optimizer, replicated_params
    )
    jax.tree_util.tree_leaves(replicated_optimizer_state)[0].block_until_ready()
    del params, state

    rng = np.random.RandomState(args.seed)
    current_learning_rate = float(args.learning_rate)
    best_validation_mcc = -math.inf
    best_epoch = 0
    best_params: hk.Params | None = None
    best_state: hk.State | None = None
    best_validation_metrics: dict[str, Any] | None = None
    early_stopping_bad_epochs = 0
    scheduler_best = -math.inf
    scheduler_bad_epochs = 0
    stopped_early = False
    executed_epochs = 0

    for epoch in range(1, args.max_epochs + 1):
        executed_epochs = epoch
        shuffled_training_indices = training_indices.copy()
        rng.shuffle(shuffled_training_indices)
        (
            replicated_params,
            replicated_state,
            replicated_optimizer_state,
            train_metrics,
        ) = train_one_epoch(
            sequences=train_sequences,
            labels=train_labels,
            epoch_indices=shuffled_training_indices,
            replicated_params=replicated_params,
            replicated_state=replicated_state,
            replicated_optimizer_state=replicated_optimizer_state,
            train_step=train_step,
            learning_rate=current_learning_rate,
            num_devices=args.num_devices,
            per_device_batch_size=args.per_device_batch_size,
            sequence_length=args.sequence_length,
            log_every=args.log_every,
            fold_id=fold_id,
            epoch=epoch,
            max_steps_per_epoch=args.max_steps_per_epoch,
        )
        validation_start = time.perf_counter()
        validation_metrics, _ = evaluate_indices(
            sequences=train_sequences,
            labels=train_labels,
            indices=validation_indices,
            replicated_params=replicated_params,
            replicated_state=replicated_state,
            eval_step=eval_step,
            num_devices=args.num_devices,
            per_device_batch_size=args.eval_per_device_batch_size,
            sequence_length=args.sequence_length,
        )
        validation_seconds = time.perf_counter() - validation_start
        validation_mcc = float(validation_metrics["mcc"])
        improved = (
            validation_mcc
            > best_validation_mcc + args.early_stopping_threshold
        )
        if improved:
            best_validation_mcc = validation_mcc
            best_epoch = epoch
            best_validation_metrics = validation_metrics
            best_params = unreplicate_to_host(replicated_params)
            best_state = unreplicate_to_host(replicated_state)
            early_stopping_bad_epochs = 0
        else:
            early_stopping_bad_epochs += 1

        learning_rate_before_scheduler = current_learning_rate
        if validation_mcc > scheduler_best + args.early_stopping_threshold:
            scheduler_best = validation_mcc
            scheduler_bad_epochs = 0
        else:
            scheduler_bad_epochs += 1
            if scheduler_bad_epochs > args.scheduler_patience:
                current_learning_rate *= args.scheduler_factor
                scheduler_bad_epochs = 0

        epoch_record = {
            "event": "epoch_complete",
            "fold_id": fold_id,
            "epoch": epoch,
            "learning_rate_used": learning_rate_before_scheduler,
            "learning_rate_next": current_learning_rate,
            "learning_rate_reduced": (
                current_learning_rate != learning_rate_before_scheduler
            ),
            "train": train_metrics,
            "validation": validation_metrics,
            "validation_wall_seconds": validation_seconds,
            "improved_best_validation_mcc": improved,
            "best_epoch": best_epoch,
            "best_validation_mcc": best_validation_mcc,
            "early_stopping_bad_epochs": early_stopping_bad_epochs,
            "scheduler_bad_epochs": scheduler_bad_epochs,
        }
        append_jsonl(history_path, epoch_record)
        write_json(fold_dir / "progress.json", epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=False, sort_keys=True), flush=True)

        if early_stopping_bad_epochs >= args.early_stopping_patience:
            stopped_early = True
            print(
                f"fold={fold_id} 在 epoch={epoch} early stop；best_epoch={best_epoch}, "
                f"best_validation_mcc={best_validation_mcc:.8f}",
                flush=True,
            )
            break

    if best_params is None or best_state is None or best_validation_metrics is None:
        raise RuntimeError(f"fold={fold_id} 未产生最佳模型")

    del replicated_params, replicated_state, replicated_optimizer_state
    gc.collect()
    best_replicated_params = jax.device_put_replicated(best_params, devices)
    best_replicated_state = jax.device_put_replicated(best_state, devices)
    test_indices = np.arange(len(test_sequences), dtype=np.int64)
    test_start = time.perf_counter()
    test_metrics, test_probabilities = evaluate_indices(
        sequences=test_sequences,
        labels=test_labels,
        indices=test_indices,
        replicated_params=best_replicated_params,
        replicated_state=best_replicated_state,
        eval_step=eval_step,
        num_devices=args.num_devices,
        per_device_batch_size=args.eval_per_device_batch_size,
        sequence_length=args.sequence_length,
    )
    test_seconds = time.perf_counter() - test_start
    np.save(fold_dir / "test_probabilities.npy", test_probabilities)
    save_best_checkpoint(
        fold_dir / "best_checkpoint",
        best_params,
        best_state,
        {
            "task": f"revised_nt_{args.task_name}",
            "fold_id_zero_based": fold_id,
            "best_epoch": best_epoch,
            "best_validation_mcc": best_validation_mcc,
        },
    )
    fold_summary = {
        "status": "complete",
        "fold_id_zero_based": fold_id,
        "fold_number_one_based": fold_id + 1,
        "training_samples": int(training_indices.size),
        "validation_samples": int(validation_indices.size),
        "fixed_test_samples": int(test_labels.size),
        "best_epoch": best_epoch,
        "epochs_executed": executed_epochs,
        "stopped_early": stopped_early,
        "best_validation": best_validation_metrics,
        "test": test_metrics,
        "test_wall_seconds": test_seconds,
        "checkpoint_restore_seconds": restore_seconds,
        "fold_total_wall_seconds": time.perf_counter() - fold_start,
        "best_checkpoint": str(fold_dir / "best_checkpoint"),
        "parameters": parameter_metadata,
    }
    write_json(fold_dir / "fold_summary.json", fold_summary)
    print(
        json.dumps(
            {"event": "fold_complete", **fold_summary},
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    del best_replicated_params, best_replicated_state, best_params, best_state
    gc.collect()
    return fold_summary, test_probabilities, parameter_metadata


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    cache_dir = Path(args.compilation_cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    devices = jax.devices(args.device_platform)
    if len(devices) != args.num_devices:
        raise RuntimeError(
            f"要求 {args.num_devices} 个可见 {args.device_platform} 设备，"
            f"JAX 实际看到 {len(devices)} 个：{devices}"
        )

    train_path = Path(args.train_parquet).resolve()
    test_path = Path(args.test_parquet).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    for required_path in (train_path, test_path, checkpoint_path / "_METADATA"):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    train_sequences, train_labels = load_nt_split(train_path, args.sequence_length)
    test_sequences, test_labels = load_nt_split(test_path, args.sequence_length)
    if len(train_sequences) < args.num_folds:
        raise ValueError("训练样本数小于 fold 数")
    folds = build_row_kfold_indices(
        len(train_sequences), args.num_folds, args.fold_seed
    )

    check_params, check_state, parameter_metadata = restore_trainable_tree(
        checkpoint_path, args.seed
    )
    # Build the optimizer and its decay mask during --plan-only as well. This
    # validates the complete parameter-tree/optimizer mapping without allocating
    # Adam moment buffers or executing a training update.
    _ = build_optimizer(args, check_params)
    del check_params, check_state
    gc.collect()
    config = build_protocol_config(
        args,
        train_path=train_path,
        test_path=test_path,
        checkpoint_path=checkpoint_path,
        train_sequences=train_sequences,
        train_labels=train_labels,
        test_sequences=test_sequences,
        test_labels=test_labels,
        folds=folds,
        devices=devices,
        parameter_metadata=parameter_metadata,
    )
    print(
        json.dumps(
            {"event": "protocol_configuration", **config},
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    if args.plan_only:
        print("PLAN_ONLY_OK：未创建训练输出、未执行任何参数更新。", flush=True)
        return

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_summary_path = output_dir / "cross_validation_results.json"
    if final_summary_path.exists():
        raise FileExistsError(f"四折结果已完成，拒绝覆盖：{final_summary_path}")
    ensure_manifest_compatible(output_dir / "protocol_config.json", config)
    write_json(output_dir / "fold_plan.json", config["cross_validation"])

    run_start = time.perf_counter()
    fold_summaries: list[dict[str, Any]] = []
    test_probabilities_by_fold: list[np.ndarray] = []
    observed_parameter_metadata: dict[str, int] | None = None
    for fold_id, (training_indices, validation_indices) in enumerate(folds):
        fold_summary, test_probabilities, fold_parameter_metadata = run_fold(
            args=args,
            fold_id=fold_id,
            training_indices=training_indices,
            validation_indices=validation_indices,
            train_sequences=train_sequences,
            train_labels=train_labels,
            test_sequences=test_sequences,
            test_labels=test_labels,
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
            devices=devices,
        )
        if observed_parameter_metadata is None:
            observed_parameter_metadata = fold_parameter_metadata
        elif observed_parameter_metadata != fold_parameter_metadata:
            raise RuntimeError("各 fold 的参数树元数据不一致")
        fold_summaries.append(fold_summary)
        test_probabilities_by_fold.append(test_probabilities)

    metric_names = ("loss", "accuracy", "mcc", "precision", "recall", "f1")
    aggregate = {
        metric_name: aggregate_scalar_metric(
            fold_summary["test"][metric_name] for fold_summary in fold_summaries
        )
        for metric_name in metric_names
    }
    ensemble_probabilities = np.mean(
        np.stack(test_probabilities_by_fold, axis=0), axis=0
    )
    ensemble_metrics = binary_metrics_from_probabilities(
        ensemble_probabilities, test_labels
    )
    np.save(output_dir / "soft_voting_test_probabilities.npy", ensemble_probabilities)
    final_summary = {
        "status": "complete",
        "task": f"revised_nt_{args.task_name}",
        "task_name": args.task_name,
        "model": "alphagenome-all-folds",
        "num_folds": args.num_folds,
        "fold_ids_zero_based": list(range(args.num_folds)),
        "folds": fold_summaries,
        "test_metrics_across_folds": aggregate,
        "soft_voting_test_ensemble": ensemble_metrics,
        "total_wall_seconds": time.perf_counter() - run_start,
        "parameters": observed_parameter_metadata,
        "protocol_config": str(output_dir / "protocol_config.json"),
    }
    write_json(final_summary_path, final_summary)
    print(
        json.dumps(
            {"event": "cross_validation_complete", **final_summary},
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
