#!/usr/bin/env python3
"""Run one AlphaGenome fold on one GPU, keeping selected weights in CPU RAM.

Version 1: consume the shared 10-fold manifest (selected folds 1, 2, 6, 9),
support the real-only baseline and fixed LLM+100 augmentation, preserve the
existing BF16 full-finetuning optimizer/model, and never export checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
HOST_ROOT = Path("/bmcp_lvm_fs/hun/mps/llm_enhance_downstream")
SELECTED_FOLDS = (1, 2, 6, 9)
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")


def local_path(value):
    path = Path(value)
    if not path.is_absolute():
        return ROOT / path
    if path.is_relative_to(HOST_ROOT) and ROOT != HOST_ROOT:
        return ROOT / path.relative_to(HOST_ROOT)
    if path.is_relative_to("/workspace/llm_enhance_downstream"):
        return ROOT / path.relative_to("/workspace/llm_enhance_downstream")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def checked_hash(path, expected):
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Missing pinned SHA256 for {path}")
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Data SHA256 mismatch: {path}: expected {expected}, received {actual}")
    return actual


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"sequence", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing sequence/label columns: {path}")
        rows = []
        for line, row in enumerate(reader, 2):
            sequence, label = row["sequence"].upper(), int(row["label"])
            if not sequence or len(sequence) > 2048 or label not in (0, 1):
                raise ValueError(f"Invalid DNA/label at {path}:{line}")
            sequence.encode("ascii")
            rows.append((sequence, label))
    if not rows or {label for _, label in rows} != {0, 1}:
        raise ValueError(f"Expected non-empty binary data: {path}")
    return rows


def prepare_job(manifest, job_id):
    config = read_json(manifest)
    for path, expected in config.get("code_sha256", {}).items():
        checked_hash(local_path(path), expected)
    matches = [job for job in config["jobs"] if job["id"] == job_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one job matching {job_id!r}, received {len(matches)}")
    job = matches[0]
    if job["model"] != "alphagenome" or job["method"] not in ("baseline", "LLM+100"):
        raise ValueError(f"Unsupported model/method: {job}")
    if job["task"] not in TASKS or int(job["fold"]) not in SELECTED_FOLDS:
        raise ValueError(f"Unsupported task/fold: {job}")
    if job.get("precision", "bf16") != "bf16":
        raise ValueError("AlphaGenome requires the existing BF16 compute policy")
    if int(job.get("gradient_accumulation_steps", config.get("gradient_accumulation_steps", 1))) != 1:
        raise ValueError("Gradient accumulation must equal 1")
    if int(config.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError("The experiment cannot enable gradient accumulation")
    if int(job.get("num_devices", 1)) != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Each AlphaGenome job requires one process and one GPU")
    if (float(job["learning_rate"]), int(job["batch_size"])) not in (
        (1e-4, 16), (1e-4, 32), (1e-4, 64), (2e-5, 16)
    ):
        raise ValueError("Job is outside the four authorized learning-rate/batch-size pairs")
    if int(config.get("seed", 42)) != 42:
        raise ValueError("The shared experiment requires seed=42")
    reference = config["real_references"][job["task"]]
    real_dir = local_path(reference["path"])
    pool_path, test_path = real_dir / "real_kfold_pool.csv", real_dir / "test.csv"
    hashes = reference["sha256"]
    if not isinstance(hashes, dict):
        raise ValueError("real_references SHA256 must pin both real_kfold_pool.csv and test.csv")
    pool_hash = checked_hash(pool_path, hashes.get("real_kfold_pool.csv", hashes.get("real_kfold_pool")))
    test_hash = checked_hash(test_path, hashes.get("test.csv", hashes.get("test")))
    split_reference = config["split_manifests"][job["task"]]
    split_path = local_path(split_reference["path"])
    checked_hash(split_path, split_reference["sha256"])
    splits = read_json(split_path)
    if int(splits.get("total_folds", splits.get("num_folds", -1))) != 10:
        raise ValueError("This runner requires ten underlying folds")
    fold = splits["folds"][str(job["fold"])]
    train_indices = [int(index) for index in fold["train_indices"]]
    valid_indices = [int(index) for index in fold["validation_indices"]]
    pool, test = read_rows(pool_path), read_rows(test_path)
    expected_test_rows = 1584 if job["task"] == "promoter_all" else 3000
    if len(test) != expected_test_rows:
        raise ValueError(f"Expected {expected_test_rows} independent test rows, received {len(test)}")
    if len(pool) != 30000 or len(train_indices) != 27000 or len(valid_indices) != 3000:
        raise ValueError("Expected 30000 real rows split into 27000 train / 3000 valid")
    train_set, valid_set = set(train_indices), set(valid_indices)
    if (len(train_set) != len(train_indices) or len(valid_set) != len(valid_indices)
            or train_set & valid_set or train_set | valid_set != set(range(len(pool)))):
        raise ValueError("The saved train/validation indices are not a disjoint complete partition")
    synthetic, synthetic_hash = [], None
    if job["method"] == "LLM+100":
        source = config["synthetic_sources"]["LLM+100/" + job["task"]]
        source_path = local_path(source["path"])
        synthetic_hash = checked_hash(source_path, source["sha256"])
        synthetic = read_rows(source_path)
        if len(synthetic) != 100 or sum(label == 1 for _, label in synthetic) != 50:
            raise ValueError("LLM+100 requires exactly 50 negative and 50 positive generated rows")
    train = [pool[index] for index in train_indices] + synthetic
    valid = [pool[index] for index in valid_indices]
    audit = dict(real_train_rows=27000, synthetic_rows=len(synthetic), train_rows=len(train),
                 validation_rows=len(valid), test_rows=len(test), real_pool_sha256=pool_hash,
                 test_sha256=test_hash, split_manifest=str(split_path),
                 split_manifest_sha256=split_reference["sha256"], synthetic_sha256=synthetic_hash,
                 total_folds=10, selected_folds_one_based=list(SELECTED_FOLDS),
                 fold_number_one_based=int(job["fold"]), gradient_accumulation_steps=1,
                 num_devices=1, global_train_batch_size=int(job["batch_size"]),
                 per_device_eval_batch_size=16, sequence_length=2048,
                 checkpoint_storage="CPU RAM only; no model/optimizer files")
    return config, job, train, valid, test, audit


def finite_metrics(metrics):
    for key in ("mcc", "accuracy", "loss"):
        if not math.isfinite(float(metrics[key])):
            raise FloatingPointError(f"Non-finite {key}: {metrics}")
    return metrics


def run_job(config, job, train, valid, test, audit, directory, manifest, manifest_sha):
    # These variables must be applied before JAX initializes a backend. A single
    # pmap axis of size one reuses the tested implementation without multi-GPU
    # data parallelism or gradient accumulation.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if len([value for value in visible.split(",") if value.strip()]) != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to exactly one physical GPU")
    import numpy as np
    import jax
    import train_alphagenome_nt_kfold_ppu as core

    devices = jax.devices("gpu")
    if len(devices) != 1 or jax.process_count() != 1:
        raise RuntimeError(f"Expected one process and one visible GPU, got {devices}")

    def forbid_weight_export(*args, **kwargs):
        raise RuntimeError("Saving model/optimizer checkpoints is forbidden for this experiment")

    core.save_best_checkpoint = forbid_weight_export
    core.ocp.StandardCheckpointer.save = forbid_weight_export
    smoke = config.get("smoke", False)
    smoke_options = smoke if isinstance(smoke, dict) else {}
    max_epochs = int(smoke_options.get("max_epochs", 1)) if smoke else 10000
    max_steps = int(smoke_options.get("max_steps_per_epoch", 1)) if smoke else 0
    if smoke and (max_epochs < 1 or max_steps < 1):
        raise ValueError("Smoke max_epochs and max_steps_per_epoch must be positive")
    eval_limit = int(smoke_options.get("eval_samples", 16)) if smoke else 0
    if smoke and eval_limit < 1:
        raise ValueError("Smoke eval_samples must be positive")
    args = argparse.Namespace(gradient_clip=1.0, adam_beta1=0.9, adam_beta2=0.95,
                              adam_epsilon=1e-8, weight_decay=0.1)
    cache = manifest.parent / "jax_compilation_cache"
    cache.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    def arrays(rows):
        return [row[0] for row in rows], np.asarray([row[1] for row in rows], dtype=np.int32)

    train_sequences, train_labels = arrays(train)
    valid_sequences, valid_labels = arrays(valid[:eval_limit] if smoke else valid)
    test_sequences, test_labels = arrays(test[:eval_limit] if smoke else test)
    audit.update(physical_cuda_visible_devices=visible, devices=[str(device) for device in devices],
                 jax_version=jax.__version__, bf16_compute=True, parameter_dtype_policy="preserve_checkpoint",
                 smoke=bool(smoke), max_epochs=max_epochs, max_steps_per_epoch=max_steps,
                 evaluated_validation_rows=len(valid_labels), evaluated_test_rows=len(test_labels))
    write_json(directory / "precision_audit.json", audit)
    print(json.dumps({"event": "configuration", "job": job, **audit}, ensure_ascii=False), flush=True)
    started = time.perf_counter()
    checkpoint = config["model_paths"]["alphagenome"]
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint["path"]
    params, state, parameter_metadata = core.restore_trainable_tree(local_path(checkpoint), 42)
    restore_seconds = time.perf_counter() - started
    parameter_dtype_counts = {}
    for value in jax.tree_util.tree_leaves(params):
        dtype = str(value.dtype)
        parameter_dtype_counts[dtype] = parameter_dtype_counts.get(dtype, 0) + int(value.size)
    parameter_dtypes = sorted(parameter_dtype_counts)
    # The original checkpoint contains BF16 trunk leaves and FP32 leaves/head.
    # Preserve their storage dtypes exactly as the existing training core does;
    # every leaf is still differentiated and passed to the optimizer.
    if not set(parameter_dtypes).issubset({"bfloat16", "float32"}):
        raise RuntimeError(f"Unexpected checkpoint parameter storage dtypes: {parameter_dtypes}")
    audit.update(parameters=parameter_metadata, parameter_dtypes=parameter_dtypes,
                 parameter_dtype_counts=parameter_dtype_counts,
                 checkpoint_restore_seconds=restore_seconds)
    write_json(directory / "precision_audit.json", audit)
    print(json.dumps({"event": "checkpoint_restored", **parameter_metadata,
                      "wall_seconds": restore_seconds}), flush=True)
    forward = core.build_forward()
    optimizer = core.build_optimizer(args, params)
    train_step = core.build_parallel_train_step(forward, optimizer)
    eval_step = core.build_parallel_eval_step(forward)
    device_params = jax.device_put_replicated(params, devices)
    device_state = jax.device_put_replicated(state, devices)
    optimizer_state = core.replicate_optimizer_state(optimizer, device_params)
    jax.tree_util.tree_leaves(optimizer_state)[0].block_until_ready()
    del params, state
    gc.collect()

    def evaluate(sequences, labels, current_params, current_state):
        metrics, _ = core.evaluate_indices(
            sequences=sequences, labels=labels, indices=np.arange(len(labels), dtype=np.int64),
            replicated_params=current_params, replicated_state=current_state, eval_step=eval_step,
            num_devices=1, per_device_batch_size=16, sequence_length=2048)
        return finite_metrics(metrics)

    def host_copy(tree):
        return jax.tree_util.tree_map(lambda value: np.array(value, copy=True), core.unreplicate_to_host(tree))

    rng = np.random.RandomState(42)
    learning_rate = float(job["learning_rate"])
    best_score, scheduler_best = -math.inf, -math.inf
    bad_epochs = scheduler_bad_epochs = 0
    best_params = best_state = best_validation = None
    best_epoch = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        epoch_indices = np.arange(len(train_labels), dtype=np.int64)
        rng.shuffle(epoch_indices)
        device_params, device_state, optimizer_state, train_metrics = core.train_one_epoch(
            sequences=train_sequences, labels=train_labels, epoch_indices=epoch_indices,
            replicated_params=device_params, replicated_state=device_state,
            replicated_optimizer_state=optimizer_state, train_step=train_step, learning_rate=learning_rate,
            num_devices=1, per_device_batch_size=int(job["batch_size"]), sequence_length=2048,
            log_every=50, fold_id=int(job["fold"]) - 1, epoch=epoch, max_steps_per_epoch=max_steps)
        validation = evaluate(valid_sequences, valid_labels, device_params, device_state)
        score = float(validation["mcc"])
        improved = score > best_score
        if improved:
            best_params = host_copy(device_params)
            best_state = host_copy(device_state)
            best_score, best_epoch, best_validation = score, epoch, validation
            bad_epochs = 0
        else:
            bad_epochs += 1
        learning_rate_used = learning_rate
        if score > scheduler_best:
            scheduler_best, scheduler_bad_epochs = score, 0
        else:
            scheduler_bad_epochs += 1
            if scheduler_bad_epochs > 1:
                learning_rate *= 0.5
                scheduler_bad_epochs = 0
        record = dict(event="epoch_complete", epoch=epoch, train=train_metrics, validation=validation,
                      improved=improved, best_epoch=best_epoch, best_validation_mcc=best_score,
                      learning_rate_used=learning_rate_used, learning_rate_next=learning_rate,
                      early_stopping_bad_epochs=bad_epochs, scheduler_bad_epochs=scheduler_bad_epochs)
        history.append(record)
        write_json(directory / "history.json", history)
        write_json(directory / "progress.json", record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if bad_epochs >= 5:
            break
    if best_params is None or best_state is None or best_validation is None:
        raise RuntimeError("No validation-selected in-memory model was produced")
    del device_params, device_state, optimizer_state
    gc.collect()
    selected_params = jax.device_put_replicated(best_params, devices)
    selected_state = jax.device_put_replicated(best_state, devices)
    test_metrics = evaluate(test_sequences, test_labels, selected_params, selected_state)
    elapsed = time.perf_counter() - started
    result = dict(status="complete", job=job, **job, validation=best_validation, test=test_metrics,
                  best_epoch=best_epoch, epochs_completed=len(history), stopped_early=bad_epochs >= 5,
                  checkpoint_saved=False, wall_seconds=elapsed, elapsed_seconds=elapsed,
                  experiment_sha256=manifest_sha, manifest_path=str(manifest),
                  full_parameter_finetuning=True, gpu=visible,
                  real_train_rows=audit["real_train_rows"], synthetic_rows=audit["synthetic_rows"],
                  train_rows=audit["train_rows"], validation_rows=len(valid_labels), test_rows=len(test_labels),
                  formal_real_train_rows=audit["real_train_rows"], formal_validation_rows=audit["validation_rows"],
                  split_sha256=audit["split_manifest_sha256"], total_folds=10,
                  selected_folds=list(SELECTED_FOLDS), completed_at=time.time(),
                  effective_global_batch_size=int(job["batch_size"]),
                  validation_collapsed=float(best_validation["mcc"]) <= 0,
                  selection_metric="validation_mcc", parameters=parameter_metadata,
                  gradient_accumulation_steps=1, num_devices=1, smoke=bool(smoke),
                  train_counts={key: audit[key] for key in ("real_train_rows", "synthetic_rows", "train_rows",
                                                          "validation_rows", "test_rows")},
                  data=audit)
    forbidden = [path for path in directory.rglob("*")
                 if path.suffix in (".pt", ".pth", ".ckpt", ".bin", ".safetensors")
                 or path.name in ("checkpoint", "best_checkpoint", "manifest.ocdbt", "_METADATA")]
    if forbidden:
        raise RuntimeError(f"Unexpected checkpoint exports: {forbidden}")
    (directory / "failure.json").unlink(missing_ok=True)
    write_json(directory / "result.json", result)
    print(json.dumps({"event": "job_complete", **result}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--check-only", action="store_true", help="Validate saved data/splits without importing JAX")
    args = parser.parse_args()
    manifest = local_path(args.manifest).resolve()
    config, job, train, valid, test, audit = prepare_job(manifest, args.job_id)
    if args.check_only:
        print(json.dumps({"job": job, "data": audit}, ensure_ascii=False, indent=2))
        return
    directory = manifest.parent / "runs" / job["id"]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        raise FileExistsError(f"Refusing to overwrite a completed job: {directory}")
    manifest_sha = digest(manifest)
    write_json(directory / "job_config.json", dict(job=job, experiment_sha256=manifest_sha,
                                                  manifest_path=str(manifest), data=audit))
    try:
        run_job(config, job, train, valid, test, audit, directory, manifest, manifest_sha)
    except BaseException as error:
        write_json(directory / "failure.json", dict(job=job, error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
