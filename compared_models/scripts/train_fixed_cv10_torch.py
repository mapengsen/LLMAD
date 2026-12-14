#!/usr/bin/env python3
"""Train one DNABERT-2/Enformer job from the shared ten-fold manifest.

Version 1: consume saved real-data indices for folds 1, 2, 6 and 9; run one
GPU without gradient accumulation, with optional fixed +100 or legacy EvoAug.
Reuse the established training adapters and keep selected weights in CPU RAM;
write only provenance, metrics and logs, never training checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
import traceback

from run_comparison_100_cv4 import LENGTHS, digest, read_rows, write_json
from train_comparison_100_cv4 import evaluate_test, train_dnabert, train_enformer


def checked_source(path, expected_sha256, description):
    path = Path(path)
    if digest(path) != expected_sha256:
        raise ValueError(f"{description} changed after preparation: {path}")
    return path


def balanced_indices(rows, candidates, count):
    """Only shorten a smoke run after selecting its original full-data fold."""
    selected = []
    for label in (0, 1):
        matching = [index for index in candidates if rows[index][1] == label]
        selected.extend(matching[: count // 2])
    if len(selected) != count:
        raise ValueError(f"Smoke subset cannot supply {count // 2} rows of each label")
    return selected


def load_job_data(config, job):
    """Verify immutable files and return the exact saved real train/valid split."""
    import numpy as np

    task = job["task"]
    reference = config["real_references"][task]
    real_directory = Path(reference["path"])
    for name in ("real_kfold_pool.csv", "test.csv"):
        checked_source(real_directory / name, reference["sha256"][name], "Real data")
    real = read_rows(real_directory / "real_kfold_pool.csv", LENGTHS[task])
    test = read_rows(real_directory / "test.csv", LENGTHS[task])
    if len(real) != 30_000:
        raise ValueError(f"Expected the complete 30,000-row real pool; got {len(real)}")

    split_reference = config["split_manifests"][task]
    split_path = checked_source(split_reference["path"], split_reference["sha256"], "Shared split manifest")
    split_document = json.loads(split_path.read_text())
    fold = int(job["fold"])
    if fold not in (1, 2, 6, 9):
        raise ValueError(f"Fold {fold} is outside the fixed selected folds 1, 2, 6, 9")
    split = split_document["folds"][str(fold)]
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    valid_indices = np.asarray(split["validation_indices"], dtype=np.int64)
    if train_indices.ndim != 1 or valid_indices.ndim != 1:
        raise ValueError("Shared fold indices must be one-dimensional")
    if len(train_indices) != 27_000 or len(valid_indices) != 3_000:
        raise ValueError("A ten-fold run requires exactly 27,000 train and 3,000 validation real rows")
    combined = np.concatenate((train_indices, valid_indices))
    if not np.array_equal(np.sort(combined), np.arange(len(real))):
        raise ValueError("Saved train/validation indices must partition the complete real pool exactly once")

    synthetic, synthetic_reference = [], None
    if job["method"] != "EvoAug":
        synthetic_reference = config["synthetic_sources"][f"{job['method']}/{task}"]
        source = checked_source(synthetic_reference["path"], synthetic_reference["sha256"], "Shared synthetic data")
        synthetic = read_rows(source, LENGTHS[task])
        if len(synthetic) != 100 or sum(label for _, label in synthetic) != 50:
            raise ValueError("Expected exactly 100 fixed synthetic rows: 50 negative and 50 positive")

    used_train_indices = train_indices.tolist()
    used_valid_indices = valid_indices.tolist()
    used_test_indices = list(range(len(test)))
    if config.get("smoke", False):
        train_count = int(config.get("smoke_train_rows", max(32, 2 * int(job["batch_size"]))))
        eval_count = int(config.get("smoke_eval_rows", 32))
        if train_count <= 0 or eval_count <= 0 or train_count % 2 or eval_count % 2:
            raise ValueError("Smoke subset sizes must be positive even numbers")
        used_train_indices = balanced_indices(real, used_train_indices, train_count)
        used_valid_indices = balanced_indices(real, used_valid_indices, eval_count)
        used_test_indices = balanced_indices(test, used_test_indices, eval_count)
    train = [real[index] for index in used_train_indices]
    valid = [real[index] for index in used_valid_indices]
    selected_test = [test[index] for index in used_test_indices]
    audit = dict(
        task=task, total_folds=10, selected_folds=[1, 2, 6, 9], fold=fold,
        fold_zero_based=fold - 1, real_reference=reference,
        split_reference=split_reference, synthetic_reference=synthetic_reference,
        formal_real_train_rows=len(train_indices), formal_validation_rows=len(valid_indices),
        formal_test_rows=len(test), used_real_train_rows=len(train),
        used_validation_rows=len(valid), used_test_rows=len(selected_test),
        synthetic_rows=len(synthetic), smoke=bool(config.get("smoke", False)),
        generated_data_in_validation=False, generated_data_in_test=False,
        train_validation_indices_disjoint=True,
    )
    indices = dict(real_train=train_indices, real_validation=valid_indices)
    used_indices = dict(real_train=np.asarray(used_train_indices, dtype=np.int64),
        real_validation=np.asarray(used_valid_indices, dtype=np.int64),
        test=np.asarray(used_test_indices, dtype=np.int64))
    return train, valid, selected_test, synthetic, audit, indices, used_indices


def run(manifest, job_id):
    import numpy as np
    import torch

    manifest = Path(manifest).resolve()
    config = json.loads(manifest.read_text())
    config.setdefault("smoke", False)
    job = next(item for item in config["jobs"] if item["id"] == job_id)
    if job["model"] not in ("dnabert2", "enformer"):
        raise ValueError(f"Unsupported torch model: {job['model']}")
    if int(config.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError("This experiment must not use gradient accumulation")
    if int(job.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError("A job cannot override the required gradient accumulation of 1")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This trainer requires one process and one GPU per job")
    expected_precision = "fp32" if job["model"] == "dnabert2" and job["task"] in ("H3K4me1", "splice_sites_donors") else "bf16"
    if job["precision"] != expected_precision:
        raise ValueError(f"Expected established task/model precision {expected_precision}; got {job['precision']}")
    if (float(job["learning_rate"]), int(job["batch_size"])) not in (
        (1e-4, 16), (1e-4, 32), (1e-4, 64), (2e-5, 16),
    ):
        raise ValueError("Job is outside the user-selected four learning-rate/batch-size pairs")
    for path, expected in config.get("code_sha256", {}).items():
        checked_source(path, expected, "Training code")
    directory = manifest.parent / "runs" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_sha = digest(manifest)
    train, valid, test, synthetic, audit, indices, used_indices = load_job_data(config, job)
    np.savez_compressed(directory / "fold_indices.npz", **indices)
    if config["smoke"]:
        np.savez_compressed(directory / "smoke_used_indices.npz", **used_indices)
    write_json(directory / "data_audit.json", audit)
    write_json(directory / "job_config.json", dict(job=job, experiment_sha256=manifest_sha,
        manifest_path=str(manifest), data=audit, smoke=config["smoke"],
        gradient_accumulation_steps=1, effective_global_batch_size=job["batch_size"],
        full_parameter_finetuning=True, checkpoint_saved=False))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each job must see exactly one CUDA/PPU device")
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if job["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable; refusing a silent precision change")
    started = time.time()
    print(json.dumps(dict(event="fold_start", job=job, device=torch.cuda.get_device_name(0),
        real_train_rows=len(train), synthetic_rows=len(synthetic), validation_rows=len(valid),
        test_rows=len(test), smoke=config["smoke"], gradient_accumulation_steps=1)), flush=True)
    fit = train_dnabert if job["model"] == "dnabert2" else train_enformer
    candidate_results = []
    if job["method"] == "EvoAug":
        chosen_weights, chosen, model = None, None, None
        for max_augs in (1, 2, 3):
            if model is not None:
                del model
                gc.collect()
                torch.cuda.empty_cache()
            model, info, weights = fit(job, config, train, valid,
                directory / f"stage1_max{max_augs}", max_augs=max_augs)
            candidate_results.append(info)
            if chosen is None or info["validation"]["loss"] < chosen["validation"]["loss"]:
                chosen_weights, chosen = weights, info
            del weights
        model.load_state_dict(chosen_weights)
        del chosen_weights
        write_json(directory / "evoaug_selection.json", dict(selected_max_augs=chosen["max_augs"],
            selection_metric="validation_loss", candidates=candidate_results, test_used_for_selection=False))
        model, final_info, _ = fit(job, config, train, valid,
            directory / "stage2_real_only", model=model, stage=2)
    else:
        model, final_info, weights = fit(job, config, train + synthetic, valid, directory / "finetune")
        del weights
        chosen = None
    test_metrics = evaluate_test(model, test, job, config)
    result = dict(job=job, experiment_sha256=manifest_sha, manifest_path=str(manifest),
        split_sha256=audit["split_reference"]["sha256"], smoke=config["smoke"],
        validation=final_info["validation"], test=test_metrics, final_training=final_info,
        evoaug_selected_max_augs=chosen["max_augs"] if chosen else None,
        evoaug_candidates=candidate_results, elapsed_seconds=time.time() - started,
        checkpoint_saved=False, full_parameter_finetuning=True, gradient_accumulation_steps=1,
        effective_global_batch_size=job["batch_size"], total_folds=10, selected_folds=[1, 2, 6, 9],
        real_train_rows=len(train), synthetic_rows=len(synthetic), validation_rows=len(valid), test_rows=len(test),
        formal_real_train_rows=audit["formal_real_train_rows"], formal_validation_rows=audit["formal_validation_rows"],
        validation_collapsed=final_info["validation"]["mcc"] <= 0,
        completed_at=time.time(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    forbidden = [path for path in directory.rglob("*")
        if path.suffix in (".pt", ".pth", ".ckpt", ".bin", ".safetensors")]
    if forbidden:
        raise RuntimeError(f"Unexpected checkpoint files: {forbidden}")
    (directory / "failure.json").unlink(missing_ok=True)
    write_json(directory / "result.json", result)
    print(json.dumps(dict(event="fold_complete", test=test_metrics,
        elapsed_seconds=result["elapsed_seconds"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    config = json.loads(args.manifest.read_text())
    if args.job_id not in {job["id"] for job in config["jobs"]}:
        parser.error("job-id is absent from the experiment manifest")
    try:
        run(args.manifest, args.job_id)
    except Exception as error:
        write_json(args.manifest.resolve().parent / "runs" / args.job_id / "failure.json",
            dict(error_type=type(error).__name__, detail=str(error), traceback=traceback.format_exc()))
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
