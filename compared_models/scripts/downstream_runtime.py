"""Prepare fixed real folds and fine-tune one of the seven downstream models.

Data preparation imports neither torch nor JAX; native backends are loaded only
after --prepare-only has completed. Synthetic rows never enter the fold splitter.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from run_downstream import DATASETS, ROOT, plan
from run_generator_augmentation import label_counts


def load_backend(name, relative_path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_manifest(path, payload):
    payload = json.loads(json.dumps(payload))
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"配置或输入数据已变化，拒绝混用结果：{path}；请指定新的 --output-root")
    else:
        write_json(path, payload)


def canonical(sequence):
    return min(sequence, sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1])


def read_frame(path, length):
    frame = pd.read_csv(path, dtype={"sequence": str})
    if not {"sequence", "label"}.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{path} 需要非空的 sequence,label 数据")
    frame = frame[["sequence", "label"]].copy()
    frame.sequence = frame.sequence.str.strip().str.upper()
    if frame.sequence.isna().any() or not frame.sequence.str.fullmatch(f"[ACGT]{{{length}}}").all():
        raise ValueError(f"{path} 序列必须是长度为 {length} 的 A/C/G/T 字符串")
    frame.label = pd.to_numeric(frame.label, errors="raise")
    if not frame.label.isin([0, 1]).all() or set(frame.label) != {0, 1}:
        raise ValueError(f"{path} 的 label 必须是整数 0/1，并同时包含两类")
    frame.label = frame.label.astype(int)
    return frame.reset_index(drop=True)


def real_folds(size, count, seed):
    """Equivalent to sklearn KFold(shuffle=True), preserving original row order."""
    if size < count:
        raise ValueError("真实训练池小于折数")
    shuffled = np.random.RandomState(seed).permutation(size)
    sizes = np.full(count, size // count, dtype=int)
    sizes[:size % count] += 1
    folds, cursor = [], 0
    for fold_size in sizes:
        valid = np.sort(shuffled[cursor:cursor + fold_size])
        folds.append((np.setdiff1d(np.arange(size), valid), valid))
        cursor += fold_size
    return folds


def load_real(args):
    directory = args.data_root / args.dataset
    frames = {split: read_frame(directory / f"{split}.csv", DATASETS[args.dataset][0]) for split in ("train", "dev", "test")}
    hashes = {split: digest(directory / f"{split}.csv") for split in frames}
    pool = pd.concat([frames["train"], frames["dev"]], ignore_index=True)
    folds = real_folds(len(pool), args.num_folds, args.seed)
    for train, valid in folds:
        if set(pool.iloc[train].label) != {0, 1} or set(pool.iloc[valid].label) != {0, 1}:
            raise ValueError("某折训练集/验证集缺少一个标签，无法计算二分类指标")
    return pool, frames["test"], folds, hashes


def generator_config(args, hashes, folds):
    if args.generator_output is None:
        return None
    directory = args.generator_output
    config = json.loads((directory / "run_config.json").read_text())
    for key, expected in (("dataset", args.dataset), ("seed", args.seed), ("total_folds", args.num_folds), ("input_sha256", hashes)):
        if config.get(key) != expected:
            raise ValueError(f"生成器与下游的 {key} 不一致；请使用相同的任务、真实数据、seed 和折数")
    if config.get("generator_scope") not in ("fold1-shared", "per-fold"):
        raise ValueError("无法识别生成器的 generator_scope")
    recorded = json.loads((directory / "fold_indices.json").read_text())
    expected = {str(index): {"train": train.tolist(), "validation": valid.tolist()}
                for index, (train, valid) in enumerate(folds, 1)}
    if recorded != expected:
        raise ValueError("生成器保存的折索引与当前下游划分不一致")
    return config


def synthetic_frame(args, fold, config, forbidden):
    path = args.synthetic_file
    if config:
        generator_fold = 1 if config["generator_scope"] == "fold1-shared" else fold
        path = args.generator_output / f"synthetic/fold_{generator_fold}/synthetic_train.csv"
    if path is None:
        return None, None
    frame = read_frame(path, DATASETS[args.dataset][0])
    source_hash = digest(path)
    if config:
        audit = json.loads((path.parent / "generation.json").read_text())
        actual = {label: int(frame.label.eq(label).sum()) for label in (0, 1)}
        if source_hash != audit["synthetic_sha256"] or actual != label_counts(config["num_synthetic"]):
            raise ValueError(f"生成文件的哈希或标签数量不匹配：{path}")
    keys = [canonical(sequence) for sequence in frame.sequence]
    if len(set(keys)) != len(keys):
        raise ValueError(f"合成文件包含重复序列或反向互补重复：{path}")
    if set(keys) & forbidden:
        raise ValueError(f"合成文件与真实训练/验证/测试数据重复（含反向互补）：{path}")
    if args.num_synthetic is not None:
        selections = []
        for label, count in label_counts(args.num_synthetic).items():
            part = frame[frame.label.eq(label)]
            if len(part) < count:
                raise ValueError(f"合成数据不足：label={label} 有 {len(part)} 条，要求 {count} 条")
            selections.append(part.sample(n=count, random_state=args.seed + label))
        frame = pd.concat(selections, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    return frame, source_hash


def normalized_config(args, hashes):
    config = plan(args)
    for key in ("folds", "runtime", "device", "gpu_ids", "ppu_image", "dry_run", "prepare_only", "output_root", "input_files"):
        config.pop(key)
    for key in ("data_root", "model_path", "generator_output", "synthetic_file"):
        value = getattr(args, key)
        if value is not None and value.is_relative_to(ROOT):
            config[key] = str(value.relative_to(ROOT))
    return {"schema_version": 1, "config": config, "real_sha256": hashes}


def train_native(args, train, valid, test, directory, fold):
    pool = pd.concat([train, valid], ignore_index=True)
    train_indices, valid_indices = np.arange(len(train)), np.arange(len(train), len(pool))
    if args.model == "enformer":
        core = load_backend("downstream_enformer", "compared_models/scripts/train_enformer_nt_gb_onefold.py")
        params = SimpleNamespace(family="nt", task=args.dataset, nt_root=args.data_root, gb_root=args.data_root,
                                 model_repo=ROOT / "compared_models/models/enformer-pytorch", checkpoint=args.model_path,
                                 output_dir=directory / "enformer", fold_id=fold - 1, num_folds=args.num_folds,
                                 seed=args.seed, learning_rate=args.learning_rate, batch_size=args.batch_size,
                                 num_workers=0, max_epochs=args.epochs, eval_every_epochs=1,
                                 early_stopping_patience=args.early_stopping_patience, scheduler_patience=1,
                                 scheduler_factor=0.5, bucket_size_multiplier=8, precision=args.precision,
                                 overwrite=False, check_only=False)
        data = core.TaskData(pool.sequence.tolist(), pool.label.to_numpy(), test.sequence.tolist(), test.label.to_numpy(),
                             {"0": 0, "1": 1}, "prepared real fold plus training-only synthetic rows")
        core.train(params, data, core.task_summary(data), split_indices=(train_indices, valid_indices))
        result = json.loads((params.output_dir / "result.json").read_text())
        return {"test": result["test"], "model": str(params.output_dir / "best_valid.ckpt")}
    core = load_backend("downstream_alphagenome", "compared_models/scripts/train_alphagenome_nt_kfold_ppu.py")
    params = core.build_parser().parse_args(["--output-dir", str(directory / "alphagenome")])
    for key, value in dict(task_name=args.dataset, checkpoint=str(args.model_path), num_folds=args.num_folds,
                           fold_seed=args.seed, seed=args.seed, max_epochs=args.epochs,
                           per_device_batch_size=args.batch_size,
                           eval_per_device_batch_size=getattr(args, "eval_batch_size", None) or args.batch_size,
                           num_devices=len(args.gpu_ids.split(",")), learning_rate=args.learning_rate,
                           early_stopping_patience=args.early_stopping_patience).items():
        setattr(params, key, value)
    core.validate_args(params)
    devices = core.jax.devices("gpu")
    if len(devices) != params.num_devices:
        raise RuntimeError(f"AlphaGenome 要求 {params.num_devices} 张可见设备，实际为 {len(devices)}")
    result, _, _ = core.run_fold(args=params, fold_id=fold - 1, training_indices=train_indices,
                                 validation_indices=valid_indices, train_sequences=pool.sequence.tolist(),
                                 train_labels=pool.label.to_numpy(), test_sequences=test.sequence.tolist(),
                                 test_labels=test.label.to_numpy(), checkpoint_path=args.model_path,
                                 output_dir=Path(params.output_dir), devices=devices)
    return {"test": result["test"], "model": str(Path(params.output_dir) / f"fold_{fold - 1}")}


def run(args):
    pool, test, folds, hashes = load_real(args)
    config = generator_config(args, hashes, folds)
    forbidden = {canonical(sequence) for sequence in pd.concat([pool, test]).sequence}
    # Resolve all requested input files before creating outputs or loading a model.
    synthetic = {fold: synthetic_frame(args, fold, config, forbidden) for fold in args.folds}
    if not args.prepare_only:
        marker = "_METADATA" if args.model == "alphagenome" else "config.json"
        if not (args.model_path / marker).is_file():
            raise FileNotFoundError(f"缺少 {args.model} 本地权重配置：{args.model_path / marker}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"此输出目录已有运行中的任务：{args.output_root}") from error
        manifest = args.output_root / "run_config.json"
        if not manifest.exists() and any(path.name != ".run.lock" for path in args.output_root.iterdir()):
            raise ValueError("输出目录非空且没有 run_config.json，请指定新的输出目录")
        check_manifest(manifest, normalized_config(args, hashes))
        for fold in args.folds:
            train_indices, valid_indices = folds[fold - 1]
            real_train, valid = pool.iloc[train_indices].reset_index(drop=True), pool.iloc[valid_indices].reset_index(drop=True)
            generated, source_hash = synthetic[fold]
            train = real_train if generated is None else pd.concat([real_train, generated], ignore_index=True)
            data_dir = args.output_root / f"data/fold_{fold}"
            audit = {"fold": fold, "train_indices": train_indices.tolist(), "validation_indices": valid_indices.tolist(),
                     "real_train_rows": len(real_train), "synthetic_rows": 0 if generated is None else len(generated),
                     "train_rows": len(train), "validation_rows": len(valid), "test_rows": len(test),
                     "synthetic_source_sha256": source_hash,
                     "synthetic_label_counts": {} if generated is None else {str(label): int(generated.label.eq(label).sum()) for label in (0, 1)},
                     "online_extra_rows_per_epoch": args.num_synthetic if args.augmentation == "evoaug" else 0}
            check_manifest(data_dir / "data_manifest.json", audit)
            for split, frame in (("train", train), ("valid", valid), ("test", test)):
                path = data_dir / f"{split}.csv"
                temporary = path.with_suffix(".tmp.csv")
                frame.to_csv(temporary, index=False)
                temporary.replace(path)
            if args.prepare_only:
                continue
            directory = args.output_root / f"fold_{fold}"
            result_path = directory / "fold_result.json"
            if result_path.exists():
                continue
            if args.model in ("enformer", "alphagenome"):
                result = train_native(args, train, valid, test, directory, fold)
            else:
                from downstream_hf import train_fold
                result = train_fold(args, train, valid, test, directory, fold)
            write_json(result_path, {"model_name": args.model, **audit, **result})
        if not args.prepare_only:
            results = [json.loads(path.read_text()) for path in sorted(args.output_root.glob("fold_*/fold_result.json"))]
            metrics = set.intersection(*(set(item["test"]) for item in results))
            summary = {key: {"mean": float(np.mean([item["test"][key] for item in results])),
                             "std": float(np.std([item["test"][key] for item in results]))}
                       for key in sorted(metrics) if key in ("mcc", "accuracy", "f1", "auroc", "loss")}
            write_json(args.output_root / "summary.json", {"completed_folds": [item["fold"] for item in results],
                                                          "num_folds": args.num_folds, "test_metrics": summary})
    print(f"{'数据准备' if args.prepare_only else '下游训练'}完成：{args.output_root}", flush=True)
