#!/usr/bin/env python3
"""Version 1: compare five new enhancer CSVs using the existing fixed-fold trainers.

Freeze each complete 100-row CSV independently, verify the saved CV10 folds,
and dispatch 160 single-GPU jobs across two independent 80-job queues. Reuse
the established four hyperparameter pairs, full finetuning and RAM-only model
selection; only metrics, logs, inputs and provenance are written to disk.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil

from run_comparison_100_cv4 import ROOT, REAL_ROOT, MODEL_PATHS, canonical, digest, read_rows, write_json
from run_fixed_cv10_grid import aggregate, run_queue

DEFAULT_OUTPUT = ROOT / "outputs/new_llm_csv_enhancers_cv10_20260915"
REFERENCE = ROOT / "outputs/fixed_cv10_fourfold_grid_20260913/experiment.json"
INPUTS = (
    ("20", "synthetic_enhancers_100x400bp_20.csv"),
    ("40", "synthetic_enhancers_100x400bp_40.csv"),
    ("60", "synthetic_enhancers_100x400bp_60pct.csv"),
    ("80", "synthetic_enhancers_100x400bp_80.csv"),
    ("100", "synthetic_enhancers_100x400bp_100pct.csv"),
)
FOLDS = (1, 2, 6, 9)
HYPERPARAMETERS = (
    ("lr1e-4_bs16", 1e-4, 16), ("lr1e-4_bs32", 1e-4, 32),
    ("lr1e-4_bs64", 1e-4, 64), ("lr2e-5_bs16", 2e-5, 16),
)
CODE_PATHS = tuple(ROOT / "compared_models/scripts" / name for name in (
    "run_new_llm_csv_grid.py", "bash/run_new_llm_csv_queue_1.bash",
    "bash/run_new_llm_csv_queue_2.bash", "run_fixed_cv10_grid.py",
    "train_fixed_cv10_torch.py", "run_comparison_100_cv4.py",
    "train_comparison_100_cv4.py", "train_enformer_nt_gb_onefold.py",
)) + tuple(ROOT / "compared_models/models/DNABERT_2/finetune" / name for name in (
    "train_nt_evoaug_kfold.py", "train.py",
))


def freeze_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing experiment differs; choose a new --output-root: {path}")
    else:
        write_json(path, value)


def freeze_csv(source, destination, expected):
    if digest(source) != expected:
        raise ValueError(f"Input changed during preparation: {source}")
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f"Existing snapshot differs; choose a new --output-root: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".csv.tmp")
    shutil.copyfile(source, temporary)
    if digest(temporary) != expected:
        raise ValueError(f"CSV changed while copying: {source}")
    temporary.replace(destination)


def make_jobs():
    jobs = []
    for fold_position, fold in enumerate(FOLDS):
        for hp_position, (hp_id, lr, batch_size) in enumerate(HYPERPARAMETERS):
            for source_position, (tag, filename) in enumerate(INPUTS):
                for model_position, model in enumerate(("dnabert2", "enformer")):
                    method = f"LLM-new-{tag}"
                    jobs.append(dict(
                        id=f"{method}/{model}/enhancers/{hp_id}/fold_{fold}",
                        queue_id=1 + (fold_position + hp_position + source_position + model_position) % 2,
                        model=model, method=method, task="enhancers", fold=fold,
                        hp_id=hp_id, learning_rate=lr, batch_size=batch_size, precision="bf16",
                        source_filename=filename,
                    ))
    if len(jobs) != 160 or len({j["id"] for j in jobs}) != 160:
        raise AssertionError("Expected 160 distinct jobs")
    if Counter(j["queue_id"] for j in jobs) != {1: 80, 2: 80}:
        raise AssertionError("Expected exactly 80 jobs in each queue")
    return jobs


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(REFERENCE.read_text())
        reference = previous["real_references"]["enhancers"]
        split_reference = previous["split_manifests"]["enhancers"]
        if Path(reference["path"]) != REAL_ROOT / "enhancers":
            raise ValueError("Previous experiment used a different canonical real pool")
        for name, expected in reference["sha256"].items():
            if digest(Path(reference["path"]) / name) != expected:
                raise ValueError(f"Canonical real data changed: {name}")
        if digest(split_reference["path"]) != split_reference["sha256"]:
            raise ValueError("Previously fixed fold manifest changed")
        splits = json.loads(Path(split_reference["path"]).read_text())
        if (splits["total_folds"], splits["seed"], tuple(splits["selected_fold_numbers"])) != (10, 42, FOLDS):
            raise ValueError("Expected the established CV10 seed42 folds1/2/6/9")
        if splits["pool_sha256"] != reference["sha256"]["real_kfold_pool.csv"]:
            raise ValueError("Fold indices refer to a different real-data order")
        real = read_rows(Path(reference["path"]) / "real_kfold_pool.csv", 400)
        test = read_rows(Path(reference["path"]) / "test.csv", 400)
        if len(real) != 30000 or len(test) != 3000:
            raise ValueError("Expected 30000 real pool rows and 3000 independent test rows")
        for fold in FOLDS:
            entry = splits["folds"][str(fold)]
            train, valid = entry["train_indices"], entry["validation_indices"]
            if len(train) != 27000 or len(valid) != 3000 or sorted(train + valid) != list(range(30000)):
                raise ValueError(f"Invalid fixed partition for fold {fold}")
        protected = {canonical(sequence) for sequence, _ in real + test}
        sources, source_keys, audits = {}, {}, []
        for tag, filename in INPUTS:
            source = ROOT / "llm_gen_data" / filename
            source_sha = digest(source)
            rows = read_rows(source, 400)
            keys = [canonical(sequence) for sequence, _ in rows]
            if len(rows) != 100 or Counter(label for _, label in rows) != {0: 50, 1: 50}:
                raise ValueError(f"Expected exactly 100 rows with 50 labels of each class: {source}")
            if len(set(keys)) != 100 or set(keys) & protected:
                raise ValueError(f"Input duplicates or overlaps canonical real train/test data: {source}")
            method = f"LLM-new-{tag}"
            destination = output / "samples" / method / "enhancers/synthetic_train.csv"
            freeze_csv(source, destination, source_sha)
            sources[f"{method}/enhancers"] = dict(
                path=str(destination), sha256=source_sha, source=str(source), source_sha256=source_sha,
                source_rows=100, sampled_label_counts={"0": 50, "1": 50},
                use_all_source_rows=True, shared_across_models_and_folds=True,
            )
            source_keys[tag] = set(keys)
            audits.append(dict(method=method, source_filename=filename, rows=100,
                sequence_length=400, positive_rows=50, negative_rows=50,
                unique_sequences_including_reverse_complement=100, real_overlap=0,
                source_sha256=source_sha))
        for model, path in MODEL_PATHS.items():
            for filename in ("config.json", "pytorch_model.bin"):
                if not (path / filename).is_file():
                    raise FileNotFoundError(path / filename)
        config = dict(
            version=1, seed=42, total_folds=10, selected_fold_numbers=list(FOLDS),
            selected_fold_ids=[fold - 1 for fold in FOLDS], smoke=False,
            save_checkpoints=False, full_parameter_finetuning=True,
            gradient_accumulation_steps=1, gpus_per_job=1,
            real_references={"enhancers": reference}, split_manifests={"enhancers": split_reference},
            synthetic_sources=sources, model_paths={k: str(v) for k, v in MODEL_PATHS.items()},
            enformer_repo=str(ROOT / "compared_models/models/enformer-pytorch"),
            code_sha256={str(path): digest(path) for path in CODE_PATHS},
            source_experiment=str(REFERENCE), source_experiment_sha256=digest(REFERENCE),
            hyperparameters=[dict(hp_id=hp, learning_rate=lr, batch_size=bs) for hp, lr, bs in HYPERPARAMETERS],
            input_audit=audits,
            cross_csv_overlap={f"{a}/{b}": len(source_keys[a] & source_keys[b])
                               for index, (a, _) in enumerate(INPUTS) for b, _ in INPUTS[index + 1:]},
            protocol=dict(
                split="Use the saved historical CV10 indices; selected folds 1,2,6,9",
                train="27000 real + all 100 rows of exactly one new CSV",
                validation="3000 real rows; unchanged fixed split", test="3000 original real test rows",
                hyperparameter_selection="maximum mean validation MCC across the four selected folds",
                reporting="corresponding four-fold test mean and SEM",
                scheduling="two independent eight-worker queues both using GPUs0-7; no cross-queue GPU locks",
                training="same established BF16 full finetuning; AdamW; maxepochs1000; earlystopMCC5; RAM-only best weights",
            ),
            jobs=make_jobs(),
        )
        config = json.loads(json.dumps(config))
        freeze_json(output / "experiment.json", config)
        freeze_json(output / "input_audit.json", dict(inputs=audits, cross_csv_overlap=config["cross_csv_overlap"]))
        for queue_id in (1, 2):
            freeze_json(output / f"queue_{queue_id}_jobs.json", [j for j in config["jobs"] if j["queue_id"] == queue_id])
        print(f"Prepared 5 independent enhancer CSVs, 160 jobs, 80 per queue: {output}", flush=True)
        return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--queue-id", type=int, choices=(1, 2))
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    if args.aggregate_only:
        aggregate(output, json.loads((output / "experiment.json").read_text()))
        return 0
    if not args.prepare_only and args.queue_id is None:
        parser.error("--queue-id is required for training")
    gpus = [int(value) for value in args.gpu_ids.split(",")]
    if not gpus or len(set(gpus)) != len(gpus) or any(gpu not in range(8) for gpu in gpus):
        parser.error("GPU IDs must be unique IDs from 0 through 7")
    config = prepare(output)
    if args.prepare_only:
        aggregate(output, config)
        return 0
    with (output / f".queue_{args.queue_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_queue(output, config, args.queue_id, gpus)


if __name__ == "__main__":
    raise SystemExit(main())

# Version 1 freezes the five new enhancer CSV inputs and adds the independent
# 80/80 task split while reusing the validated single-GPU trainers and scheduler.
