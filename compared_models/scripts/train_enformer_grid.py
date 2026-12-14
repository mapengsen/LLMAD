#!/usr/bin/env python3
"""Single-device Enformer worker: one hyperparameter configuration, every real fold."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from types import SimpleNamespace
import traceback

import run_enformer_grid as grid


class CollapsedFold(RuntimeError):
    pass


def collapse_reasons(metrics):
    reasons = []
    for key in ("mcc", "loss"):
        if not math.isfinite(float(metrics.get(key, float("nan")))):
            reasons.append(f"non-finite validation {key}")
    if float(metrics.get("mcc", 0)) <= 0:
        reasons.append("best validation MCC <= 0")
    if int(metrics.get("predicted_class_count", 0)) < 2:
        reasons.append("best validation predictions cover only one class")
    return reasons


def balanced_prefix(rows, count):
    halves = [[r for r in rows if r[1] == label][:count // 2] for label in (0, 1)]
    if any(len(part) != count // 2 for part in halves):
        raise ValueError("Not enough rows for a balanced smoke fixture")
    return [row for pair in zip(*halves) for row in pair]


def augment_indices(real_train, validation, real_count, synthetic_count):
    train, valid = list(map(int, real_train)), list(map(int, validation))
    if set(train).intersection(valid) or set(train + valid) != set(range(real_count)):
        raise ValueError("Real training/validation indices must partition the real pool")
    return train + list(range(real_count, real_count + synthetic_count)), valid


def run(grid_root, job_id):
    import numpy as np
    import torch
    import train_enformer_nt_gb_onefold as core

    config_path = grid_root / "grid_config.json"
    config = json.loads(config_path.read_text())
    jobs = json.loads((grid_root / "execution_plan.json").read_text())["jobs_to_search"]
    matches = [j for j in jobs if j["id"] == job_id]
    if len(matches) != 1:
        raise ValueError("job-id is not in this grid")
    job = matches[0]
    directory = grid_root / "runs" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(job=job, grid_sha256=grid.digest(config_path))
    manifest_path = directory / "job_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Worker configuration changed; refusing to reuse results")
    grid.atomic_json(manifest_path, manifest)
    (directory / "failure.json").unlink(missing_ok=True)
    for name, expected in config["code_sha256"].items():
        if grid.digest(grid_root / "code" / name) != expected:
            raise ValueError(f"Worker code snapshot changed: {name}")
    reference = config["real_references"][job["task"]]
    source = config["sources"][f"{job['task']}/n{job['quantity']}"]
    for metadata in (reference, source):
        for name, expected in metadata["sha256"].items():
            if grid.digest(Path(metadata["path"]) / name) != expected:
                raise ValueError(f"Data changed after preflight: {metadata['path']}/{name}")
    length = grid.LENGTHS[job["task"]]
    real = grid.read_rows(Path(reference["path"]) / "real_kfold_pool.csv", length)
    test = grid.read_rows(Path(reference["path"]) / "test.csv", length)
    synthetic = grid.read_rows(Path(source["path"]) / "synthetic_train.csv", length) if job["quantity"] else []
    if config["smoke"]:
        real, test = balanced_prefix(real, 40), balanced_prefix(test, 10)
        synthetic = balanced_prefix(synthetic, min(job["quantity"], 10)) if synthetic else []
    pooled = real + synthetic
    data = core.TaskData([s for s, _ in pooled], np.asarray([label for _, label in pooled]),
        [s for s, _ in test], np.asarray([label for _, label in test]), {"0": 0, "1": 1},
        "canonical real NT pool + synthetic rows appended only to each fold training indices")
    folds, plan = [], []
    index_arrays = {}
    for fold_id in config["selected_fold_ids"]:
        train_real, validation = core.split_fold(len(real), config["total_folds"], fold_id, config["seed"])
        train, valid = augment_indices(train_real, validation, len(real), len(synthetic))
        if {int(data.train_labels[i]) for i in valid} != {0, 1}:
            raise ValueError("A validation fold lacks one label")
        index_arrays[f"fold_{fold_id + 1}_train"] = np.asarray(train)
        index_arrays[f"fold_{fold_id + 1}_validation"] = np.asarray(valid)
        plan.append(dict(fold=fold_id + 1, real_train_rows=len(train_real), synthetic_rows=len(synthetic),
            validation_rows=len(valid), test_rows=len(test), train_rows=len(train)))
    grid.atomic_json(directory / "fold_plan.json", dict(total_folds=config["total_folds"],
        smoke=config["smoke"], real_reference=reference, synthetic_source=source,
        synthetic_never_in_validation_or_test=True, folds=plan))
    np.savez_compressed(directory / "fold_indices.npz", **index_arrays)
    for fold_id in config["selected_fold_ids"]:
        number = fold_id + 1
        params = SimpleNamespace(family="nt", task=job["task"], nt_root=Path(reference["path"]),
            gb_root=Path(reference["path"]), model_repo=Path(config["model_repo"]), checkpoint=Path(config["model_path"]),
            output_dir=directory / f"fold_{number}", fold_id=fold_id, num_folds=config["total_folds"],
            seed=config["seed"], learning_rate=float(job["learning_rate"]), batch_size=job["batch_size"],
            num_workers=config["num_workers"], max_epochs=config["max_epochs"], eval_every_epochs=1,
            early_stopping_patience=config["early_stopping_patience"], scheduler_patience=1,
            scheduler_factor=0.5, bucket_size_multiplier=8, precision="bf16", overwrite=False, check_only=False)
        core.validate_args(params)
        try:
            core.train(params, data, core.task_summary(data), split_indices=(
                index_arrays[f"fold_{number}_train"], index_arrays[f"fold_{number}_validation"]))
            result = json.loads((params.output_dir / "result.json").read_text())
            audit = json.loads((params.output_dir / "precision_audit.json").read_text())
            if not audit["bf16_autocast"] or audit["fp16"] or audit["parameter_dtypes"] != ["torch.float32"]:
                raise RuntimeError("Enformer precision audit failed")
            reasons = collapse_reasons(result["best_validation"])
            if reasons and not config["smoke"]:
                raise CollapsedFold(f"Fold {number} collapsed; no retries: {'; '.join(reasons)}")
            folds.append(dict(fold_id_zero_based=fold_id, fold_number_one_based=number,
                best_validation=result["best_validation"], test=result["test"],
                epochs=max(event["epoch_fraction"] for event in json.loads((params.output_dir / "history.json").read_text())),
                best_checkpoint=result["best_checkpoint"], elapsed_seconds=result["elapsed_seconds"]))
            grid.atomic_json(directory / "partial_fold_results.json", folds)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    validation = grid.aggregate(f["best_validation"]["mcc"] for f in folds)
    test_metrics = grid.aggregate(f["test"]["mcc"] for f in folds)
    grid.atomic_json(directory / "cross_validation_results.json", dict(
        protocol=config["fold_protocol"], precision="bf16", smoke=config["smoke"],
        selected_fold_ids_zero_based=config["selected_fold_ids"],
        selected_fold_numbers_one_based=config["selected_fold_numbers"],
        synthetic_train_size_per_fold=len(synthetic), synthetic_never_in_validation_or_test=True,
        folds=folds, validation_aggregate={"validation_mcc": validation},
        primary_test_mcc_across_folds=test_metrics))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    # Validate the ID before constructing any writable path.
    plan = json.loads((args.grid_root / "execution_plan.json").read_text())
    if args.job_id not in {job["id"] for job in plan["jobs_to_search"]}:
        parser.error("job-id is absent from the execution plan")
    try:
        run(args.grid_root, args.job_id)
    except Exception as error:
        kind = "collapsed" if isinstance(error, CollapsedFold) else "process_error"
        grid.atomic_json(args.grid_root / "runs" / args.job_id / "failure.json",
            dict(failure_kind=kind, failure_detail=f"{type(error).__name__}: {error}"))
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
