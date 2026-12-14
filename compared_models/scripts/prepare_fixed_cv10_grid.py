#!/usr/bin/env python3
"""Freeze historical 10-fold splits and prepare two independent single-GPU grids.

Version 1: persist folds 1/2/6/9 with sample identities, verify against the
original DNABERT-2 runs, reuse all existing +100 samples, and divide the 880
requested fold jobs evenly into two queues. No training or checkpoints here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

from run_comparison_100_cv4 import (
    LENGTHS, MODEL_PATHS as TORCH_MODEL_PATHS, REAL_ROOT, ROOT, TASKS,
    canonical, digest, read_rows, write_json,
)

SEED = 42
TOTAL_FOLDS = 10
SELECTED_FOLDS = (1, 2, 6, 9)
SHARED_ROOT = ROOT / "data/shared_cv10_seed42_folds_1_2_6_9"
OLD_COMPARISON = ROOT / "outputs/comparison_100_cv4_20260912/experiment.json"
DNA_GRID = ROOT / "outputs/dnabert2_llm_quantity_grid_fp32_20260906/grid_config.json"
DNA_OLD_GRID = ROOT / "outputs/dnabert2_llm_quantity_grid_20260905/grid_config.json"
ENFORMER_GRID = ROOT / "outputs/enformer_llm_quantity_grid_bf16_5fold_20260907/grid_config.json"
MODEL_PATHS = dict(TORCH_MODEL_PATHS, alphagenome=(
    ROOT / "compared_models/models/alphagenome_research/weights/alphagenome-all-folds"))
MODEL_METHODS = (
    ("alphagenome", "baseline"), ("alphagenome", "LLM+100"),
    ("enformer", "LLM+100"),
    ("dnabert2", "DDIM"), ("enformer", "DDIM"),
    ("dnabert2", "WGAN"), ("enformer", "WGAN"),
    ("dnabert2", "VQ-VAE"), ("enformer", "VQ-VAE"),
    ("dnabert2", "EvoAug"), ("enformer", "EvoAug"),
)
HYPERPARAMETERS = (
    {"hp_id": "lr1e-4_bs16", "learning_rate": 1e-4, "batch_size": 16},
    {"hp_id": "lr1e-4_bs32", "learning_rate": 1e-4, "batch_size": 32},
    {"hp_id": "lr1e-4_bs64", "learning_rate": 1e-4, "batch_size": 64},
    {"hp_id": "lr2e-5_bs16", "learning_rate": 2e-5, "batch_size": 16},
)
CODE_PATHS = (
    Path(__file__), ROOT / "compared_models/scripts/run_fixed_cv10_grid.py",
    ROOT / "compared_models/scripts/train_fixed_cv10_torch.py",
    ROOT / "compared_models/scripts/train_fixed_cv10_alphagenome.py",
    ROOT / "compared_models/scripts/bash/run_fixed_cv10_queue_1.bash",
    ROOT / "compared_models/scripts/bash/run_fixed_cv10_queue_2.bash",
    ROOT / "compared_models/scripts/run_comparison_100_cv4.py",
    ROOT / "compared_models/scripts/train_comparison_100_cv4.py",
    ROOT / "compared_models/scripts/train_enformer_nt_gb_onefold.py",
    ROOT / "compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py",
    ROOT / "compared_models/models/DNABERT_2/finetune/train.py",
    ROOT / "compared_models/scripts/train_alphagenome_nt_kfold_ppu.py",
)


def immutable_json(path: Path, value: dict | list) -> None:
    """Never silently replace an established experiment or split definition."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Immutable manifest differs; existing file was not changed: {path}")
    else:
        write_json(path, value)


def checked_copy(source: Path, destination: Path, expected_sha256: str) -> None:
    if digest(source) != expected_sha256:
        raise ValueError(f"Source data changed since the reference run: {source}")
    if destination.exists():
        if digest(destination) != expected_sha256:
            raise ValueError(f"Immutable sample snapshot changed: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    if digest(temporary) != expected_sha256:
        temporary.unlink()
        raise ValueError(f"Source changed while copying: {source}")
    temporary.replace(destination)


def make_jobs() -> list[dict]:
    """Each model/method/task/HP contributes two folds to each queue."""
    jobs = []
    # Alternate queue assignment across configurations; neither queue is tied
    # exclusively to particular folds. Both queues cover every configuration.
    for fold_position, fold in enumerate(SELECTED_FOLDS):
        for hp_position, hp in enumerate(HYPERPARAMETERS):
            for task_position, task in enumerate(TASKS):
                for model_position, (model, method) in enumerate(MODEL_METHODS):
                    queue_id = 1 + ((fold_position + hp_position + task_position + model_position) % 2)
                    precision = "fp32" if model == "dnabert2" and task in (
                        "H3K4me1", "splice_sites_donors") else "bf16"
                    jobs.append(dict(
                        id=f"{method}/{model}/{task}/{hp['hp_id']}/fold_{fold}",
                        queue_id=queue_id, model=model, method=method, task=task,
                        fold=fold, precision=precision, **hp,
                    ))
    if len(jobs) != 880 or Counter(job["queue_id"] for job in jobs) != {1: 440, 2: 440}:
        raise AssertionError("Grid task count or queue balance changed")
    return jobs


def historical_reference(task: str, grids: dict) -> tuple[dict, Path]:
    best_path = DNA_GRID.parent / "best" / task / "n100/best_result.json"
    best = json.loads(best_path.read_text())
    run_dir = Path(best["result_dir"])
    grid_path = DNA_OLD_GRID if run_dir.is_relative_to(DNA_OLD_GRID.parent) else DNA_GRID
    grid = grids[str(grid_path)]
    if (grid["total_folds"], grid["seed"], tuple(grid["selected_fold_numbers"])) != (
            TOTAL_FOLDS, SEED, SELECTED_FOLDS):
        raise ValueError(f"Historical fold protocol changed: {grid_path}")
    source = grid["sources"][f"{task}/n100"]
    if source.get("normalize_real_order"):
        raise ValueError(f"Historical n100 unexpectedly reordered the real pool: {task}")
    reference = dict(
        grid_config=str(grid_path), grid_config_sha256=digest(grid_path),
        best_result=str(best_path), best_result_sha256=digest(best_path),
        selected_indices=str(run_dir / "selected_fold_indices.npz"),
        selected_indices_sha256=digest(run_dir / "selected_fold_indices.npz"),
        real_pool_sha256=source["sha256"]["real_kfold_pool.csv"],
        test_sha256=source["sha256"]["test.csv"],
        synthetic_sha256=source["sha256"]["synthetic_train.csv"],
    )
    return reference, run_dir / "selected_fold_indices.npz"


def build_split_manifest(task: str, real: list, hashes: dict, reference: dict,
                         historical_indices: Path) -> dict:
    import numpy as np
    from sklearn.model_selection import KFold

    all_splits = list(KFold(n_splits=TOTAL_FOLDS, shuffle=True, random_state=SEED).split(real))
    folds = {}
    with np.load(historical_indices, allow_pickle=False) as old:
        if old["selected_fold_ids_zero_based"].tolist() != [fold - 1 for fold in SELECTED_FOLDS]:
            raise ValueError(f"Historical selected fold IDs changed: {historical_indices}")
        for fold in SELECTED_FOLDS:
            train, validation = all_splits[fold - 1]
            for split_name, values in (("train", train), ("validation", validation)):
                if not np.array_equal(values, old[f"fold_{fold}_{split_name}_indices"]):
                    raise ValueError(f"KFold no longer matches historical DNABERT-2: {task}, fold {fold}")
            if len(train) != 27000 or len(validation) != 3000 or set(train) & set(validation):
                raise ValueError(f"Unexpected fold sizes/overlap: {task}, fold {fold}")
            folds[str(fold)] = dict(
                fold_number_one_based=fold, fold_id_zero_based=fold - 1,
                train_indices=train.tolist(), validation_indices=validation.tolist(),
                train_rows=len(train), validation_rows=len(validation),
                train_indices_sha256=hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
                validation_indices_sha256=hashlib.sha256(validation.astype("<i8").tobytes()).hexdigest(),
                train_label_counts={str(k): v for k, v in Counter(real[int(i)][1] for i in train).items()},
                validation_label_counts={str(k): v for k, v in Counter(real[int(i)][1] for i in validation).items()},
            )
    samples = []
    for index, (sequence, label) in enumerate(real):
        content_sha = hashlib.sha256(f"{sequence}\t{label}".encode()).hexdigest()
        samples.append(dict(
            sample_id=f"{task}:real:{index}:{content_sha[:16]}", index_zero_based=index,
            csv_line_number=index + 2, sequence_label_sha256=content_sha,
            label=label, provenance="real_kfold_pool.csv",
        ))
    return dict(
        schema_version=1, task=task, seed=SEED, total_folds=TOTAL_FOLDS,
        selected_fold_numbers=list(SELECTED_FOLDS),
        selected_fold_ids=[fold - 1 for fold in SELECTED_FOLDS],
        splitter="sklearn.model_selection.KFold(n_splits=10, shuffle=True, random_state=42)",
        pool_path=str(REAL_ROOT / task / "real_kfold_pool.csv"),
        pool_sha256=hashes["real_kfold_pool.csv"], real_rows=len(real),
        test_path=str(REAL_ROOT / task / "test.csv"), test_sha256=hashes["test.csv"],
        sample_id_definition="task:real:zero-based CSV row index:first 16 hex of SHA256(sequence TAB label)",
        historical_dnabert2_reference=reference, historical_indices_match=True,
        samples=samples, folds=folds,
    )


def prepare(output: Path, smoke: bool = False) -> dict:
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    SHARED_ROOT.mkdir(parents=True, exist_ok=True)
    # Preparation is serialized only while writing shared immutable manifests;
    # these locks never reserve GPUs or coordinate the independent run queues.
    with (SHARED_ROOT / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _prepare_locked(output, smoke)


def _prepare_locked(output: Path, smoke: bool) -> dict:
    paths = (DNA_GRID, DNA_OLD_GRID, ENFORMER_GRID, OLD_COMPARISON)
    grids = {str(path): json.loads(path.read_text()) for path in paths}
    old_comparison = grids[str(OLD_COMPARISON)]
    enformer_grid = grids[str(ENFORMER_GRID)]
    protocol = dict(old_comparison["protocol"])
    protocol.update(
        split="Fixed historical KFold(10, shuffle=True, random_state=42); run folds 1,2,6,9",
        offline="27000 real + fixed 100 synthetic per fold; 3000 real validation; fixed original test",
        baseline="27000 real training / 3000 real validation; fixed original test",
        hyperparameter_selection="mean validation MCC across all four selected folds",
        reporting="test mean and sample-standard-deviation/sqrt(4) SEM for the chosen HP",
        scheduling="two independent queues, GPUs 0-7 each, one job per GPU in each queue; GPU sharing allowed",
        alphagenome_max_epochs=10000,
    )
    config = dict(
        version=1, seed=SEED, total_folds=TOTAL_FOLDS,
        selected_fold_numbers=list(SELECTED_FOLDS), selected_fold_ids=[n - 1 for n in SELECTED_FOLDS],
        smoke=smoke, save_checkpoints=False, full_parameter_finetuning=True,
        gradient_accumulation_steps=1, gpus_per_job=1,
        model_paths={key: str(value) for key, value in MODEL_PATHS.items()},
        enformer_repo=str(ROOT / "compared_models/models/enformer-pytorch"),
        hyperparameters=list(HYPERPARAMETERS), real_references={}, split_manifests={},
        synthetic_sources={}, protocol=protocol,
        code_sha256={str(path): digest(path) for path in CODE_PATHS},
        historical_manifests={str(path): digest(path) for path in paths},
    )
    for task in TASKS:
        directory = REAL_ROOT / task
        data_paths = {name: directory / name for name in ("real_kfold_pool.csv", "test.csv")}
        hashes = {name: digest(path) for name, path in data_paths.items()}
        reference, historical_indices = historical_reference(task, grids)
        if hashes != {"real_kfold_pool.csv": reference["real_pool_sha256"], "test.csv": reference["test_sha256"]}:
            raise ValueError(f"Real data differs from historical DNABERT-2 +100: {task}")
        if hashes != old_comparison["real_references"][task]["sha256"]:
            raise ValueError(f"Real data differs from previous comparison: {task}")
        real = read_rows(data_paths["real_kfold_pool.csv"], LENGTHS[task])
        test = read_rows(data_paths["test.csv"], LENGTHS[task])
        if len(real) != 30000 or len(test) != (1584 if task == "promoter_all" else 3000):
            raise ValueError(f"Unexpected real data size: {task}")
        split_path = SHARED_ROOT / task / "split_manifest.json"
        split_manifest = build_split_manifest(task, real, hashes, reference, historical_indices)
        immutable_json(split_path, split_manifest)
        config["split_manifests"][task] = dict(path=str(split_path), sha256=digest(split_path))
        config["real_references"][task] = dict(
            path=str(directory), sha256=hashes, real_rows=len(real), test_rows=len(test))
        protected = {canonical(sequence) for sequence, _ in real + test}
        for method in ("DDIM", "WGAN", "VQ-VAE", "LLM+100"):
            key = f"{method}/{task}"
            if method == "LLM+100":
                source = directory / "synthetic_train.csv"
                source_sha = enformer_grid["sources"][f"{task}/n100"]["sha256"]["synthetic_train.csv"]
                if source_sha != reference["synthetic_sha256"]:
                    raise ValueError(f"Enformer and DNABERT historical +100 samples differ: {task}")
                provenance = dict(
                    source=str(source), source_sha256=source_sha,
                    historical_reference=str(ENFORMER_GRID), historical_reference_sha256=digest(ENFORMER_GRID),
                    reuse_existing_llm100=True,
                )
            else:
                provenance = dict(old_comparison["synthetic_sources"][key])
                source = Path(provenance.pop("path"))
                source_sha = provenance.pop("sha256")
                provenance.update(
                    reused_sample_path=str(source), reused_sample_sha256=source_sha,
                    historical_reference=str(OLD_COMPARISON), historical_reference_sha256=digest(OLD_COMPARISON),
                )
            sample = read_rows(source, LENGTHS[task])
            sample_keys = [canonical(sequence) for sequence, _ in sample]
            if len(sample) != 100 or Counter(label for _, label in sample) != {0: 50, 1: 50}:
                raise ValueError(f"Expected the fixed balanced 50+50 sample: {source}")
            if len(set(sample_keys)) != 100 or set(sample_keys) & protected:
                raise ValueError(f"Generated sample duplicates or overlaps real data: {source}")
            destination = output / "samples" / method / task / "synthetic_train.csv"
            checked_copy(source, destination, source_sha)
            config["synthetic_sources"][key] = dict(
                provenance, path=str(destination), sha256=source_sha,
                sampled_label_counts={"0": 50, "1": 50}, shared_across_models_and_folds=True,
            )
        print(f"Verified {task}: historical folds 1/2/6/9; 27000/3000; four fixed +100 sources", flush=True)
    for model, path in MODEL_PATHS.items():
        required = ("_METADATA",) if model == "alphagenome" else ("config.json", "pytorch_model.bin")
        for filename in required:
            if not (path / filename).is_file():
                raise FileNotFoundError(path / filename)
    config["jobs"] = make_jobs()
    if smoke:
        # Test all three backends, both AlphaGenome data modes, both EvoAug
        # implementations, highest requested batches and DNABERT's FP32 tasks.
        chosen = (
            ("alphagenome", "baseline", "enhancers", "lr1e-4_bs64"),
            ("alphagenome", "LLM+100", "enhancers", "lr1e-4_bs16"),
            ("enformer", "DDIM", "H2AFZ", "lr1e-4_bs64"),
            ("enformer", "LLM+100", "enhancers", "lr1e-4_bs32"),
            ("dnabert2", "EvoAug", "enhancers", "lr1e-4_bs16"),
            ("enformer", "EvoAug", "enhancers", "lr1e-4_bs16"),
            ("dnabert2", "DDIM", "H2AFZ", "lr1e-4_bs64"),
            ("dnabert2", "DDIM", "H3K4me1", "lr1e-4_bs64"),
        )
        config["jobs"] = [dict(next(job for job in config["jobs"] if
            (job["model"], job["method"], job["task"], job["hp_id"]) == choice),
            queue_id=1 + position % 2) for position, choice in enumerate(chosen)]
    config = json.loads(json.dumps(config))
    immutable_json(output / "experiment.json", config)
    for queue_id in (1, 2):
        immutable_json(output / f"queue_{queue_id}_jobs.json",
                       [job for job in config["jobs"] if job["queue_id"] == queue_id])
    print(f"Prepared {len(config['jobs'])} jobs; queue counts "
          f"{dict(Counter(job['queue_id'] for job in config['jobs']))}: {output}", flush=True)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prepare(args.output_root, smoke=args.smoke)


if __name__ == "__main__":
    main()
