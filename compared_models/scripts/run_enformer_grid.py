#!/usr/bin/env python3
"""Enformer BF16 full fine-tuning: synthetic quantity x LR x batch, full 5-fold CV."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys

import run_dnabert2_grid as queue

ROOT = Path(os.environ.get("ENFORMER_GRID_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
LENGTHS = dict(enhancers=400, promoter_all=300, H2AFZ=1000, H3K4me1=1000, splice_sites_donors=600)
atomic_json, digest = queue.atomic_json, queue.digest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=queue.TASKS, default=list(queue.TASKS))
    parser.add_argument("--quantities", type=int, nargs="+", default=list(queue.QUANTITIES),
                        help="Synthetic totals; optionally include 0 for a real-only baseline.")
    parser.add_argument("--learning-rates", nargs="+", default=list(queue.LRS))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(queue.BATCHES))
    parser.add_argument("--num-folds", type=int, default=5, help="Full KFold; run every fold, default 5.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--model-repo", type=Path, default=ROOT / "compared_models/models/enformer-pytorch")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "compared_models/models/enformer-pytorch/weights/enformer-official-rough")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--keep-models", choices=("best", "all", "none"), default="best")
    parser.add_argument("--retry-failed", action="store_true", help="Retry process errors; collapsed jobs are always skipped.")
    parser.add_argument("--dry-run", action="store_true", help="Validate all inputs and print the plan; no output or training.")
    parser.add_argument("--prepare-only", action="store_true", help="Validate and save the grid and code snapshots; no training.")
    parser.add_argument("--smoke", action="store_true", help="Separate 1-epoch integration run, 40 real / <=10 synthetic / 10 test rows.")
    args = parser.parse_args(argv)
    for name in ("tasks", "quantities", "learning_rates", "batch_sizes"):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error(f"Duplicate values in {name}")
    if any(n not in (0, *queue.QUANTITIES) for n in args.quantities):
        parser.error("quantities must be 0 or 10,50,100,200,500,1000,2000,5000")
    try:
        rates = [float(x) for x in args.learning_rates]
        if len(set(rates)) != len(rates) or any(not math.isfinite(x) or not 0 < x < 1 for x in rates):
            raise ValueError
    except ValueError:
        parser.error("learning-rates must be distinct finite values between 0 and 1")
    if min(args.batch_sizes) < 1 or args.num_folds < 2 or args.num_folds > 10:
        parser.error("batch-sizes must be positive; num-folds must be in 2..10")
    if args.max_epochs < 1 or args.early_stopping_patience < 1 or args.num_workers < 0:
        parser.error("epochs/patience must be positive and num-workers nonnegative")
    if not 0 <= args.seed < 2**32 - 1:
        parser.error("seed is outside the supported range")
    try:
        args.gpu_ids = [int(x) for x in args.gpu_ids.split(",")]
        assert len(set(args.gpu_ids)) == len(args.gpu_ids) and all(0 <= x <= 7 for x in args.gpu_ids)
    except (ValueError, AssertionError):
        parser.error("gpu-ids must be distinct IDs in 0..7")
    if args.dry_run and args.prepare_only:
        parser.error("dry-run and prepare-only are mutually exclusive")
    for name in ("output_root", "checkpoint", "model_repo"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not all(getattr(args, name).is_relative_to(ROOT) for name in ("output_root", "checkpoint", "model_repo")):
        parser.error("output-root, checkpoint and model-repo must be inside this project")
    if args.smoke:
        args.max_epochs = 1
    args.max_fold_restarts = 0
    return args


def read_rows(path, length):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"sequence", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing sequence,label columns: {path}")
        rows = [(r["sequence"], int(r["label"])) for r in reader]
    if not rows or any(len(s) != length or set(s) - set("ACGT") or label not in (0, 1) for s, label in rows):
        raise ValueError(f"Invalid/empty binary DNA dataset: {path}")
    if {label for _, label in rows} != {0, 1}:
        raise ValueError(f"Both labels must be present: {path}")
    return rows


def canonical(sequence):
    return min(sequence, sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1])


def configuration(args):
    references, sources = {}, {}
    for task in args.tasks:
        reference = queue.data_path(task, 100)
        real = read_rows(reference / "real_kfold_pool.csv", LENGTHS[task])
        test = read_rows(reference / "test.csv", LENGTHS[task])
        ref_hashes = {name: digest(reference / name) for name in ("real_kfold_pool.csv", "test.csv")}
        references[task] = dict(path=str(reference), sha256=ref_hashes, real_rows=len(real), test_rows=len(test))
        forbidden = {canonical(s) for s, _ in (*real, *test)}
        for quantity in args.quantities:
            source = queue.data_path(task, quantity)
            metadata = json.loads((source / "conversion_summary.json").read_text())
            names = ["real_kfold_pool.csv", "test.csv"] + (["synthetic_train.csv"] if quantity else [])
            hashes = {name: digest(source / name) for name in names}
            if any(metadata["sha256"].get(name) != value for name, value in hashes.items()):
                raise ValueError(f"Dataset checksum mismatch: {source}")
            if hashes["test.csv"] != ref_hashes["test.csv"]:
                raise ValueError(f"Different test sets across quantities: {source}")
            normalize_order = hashes["real_kfold_pool.csv"] != ref_hashes["real_kfold_pool.csv"]
            if normalize_order:
                queue.verify_same_rows(source / "real_kfold_pool.csv", reference / "real_kfold_pool.csv")
            if quantity:
                synthetic = read_rows(source / "synthetic_train.csv", LENGTHS[task])
                if Counter(label for _, label in synthetic) != {0: quantity // 2, 1: quantity // 2}:
                    raise ValueError(f"Synthetic quantity / label count mismatch: {source}")
                keys = [canonical(s) for s, _ in synthetic]
                if len(set(keys)) != len(keys) or forbidden.intersection(keys):
                    raise ValueError(f"Synthetic duplicate / real overlap (including reverse complements): {source}")
            sources[f"{task}/n{quantity}"] = dict(path=str(source), sha256=hashes,
                metadata_sha256=digest(source / "conversion_summary.json"), normalize_real_order=normalize_order)
    weight = next((args.checkpoint / n for n in ("pytorch_model.bin", "model.safetensors") if (args.checkpoint / n).is_file()), None)
    if weight is None:
        raise FileNotFoundError(f"Missing pretrained Enformer weights: {args.checkpoint}")
    architecture = json.loads((args.checkpoint / "config.json").read_text())
    if any(architecture.get(k) != v for k, v in dict(dim=1536, depth=11, heads=8, attn_dim_key=64).items()):
        raise ValueError("Expected the local official Enformer 1536-dim / 11-layer checkpoint")
    code = {name: ROOT / "compared_models/scripts" / name for name in (
        "run_enformer_grid.py", "train_enformer_grid.py", "run_dnabert2_grid.py", "train_enformer_nt_gb_onefold.py")}
    model_files = [args.checkpoint / "config.json", weight]
    model_files += [args.model_repo / "enformer_pytorch" / n for n in (
        "config_enformer.py", "modeling_enformer.py", "precomputed/tf_gammas.pt")]
    config = dict(schema_version=1, model="enformer", tasks=args.tasks, quantities=args.quantities,
        learning_rates=args.learning_rates, batch_sizes=args.batch_sizes, total_folds=args.num_folds,
        selected_fold_ids=list(range(args.num_folds)), selected_fold_numbers=list(range(1, args.num_folds + 1)),
        fold_protocol="full shuffled KFold on canonical real pool; all folds evaluated", seed=args.seed,
        precision="bf16", gradient_accumulation_steps=1, max_fold_restarts=0,
        max_epochs=args.max_epochs, early_stopping_patience=args.early_stopping_patience,
        num_workers=args.num_workers, smoke=args.smoke, keep_models=args.keep_models,
        model_path=str(args.checkpoint), model_repo=str(args.model_repo),
        model_sha256={str(p): digest(p) for p in model_files},
        code_sha256={name: digest(path) for name, path in code.items()},
        selection_metric="mean_validation_mcc", real_references=references, sources=sources,
        collapse_policy="best validation MCC <= 0 or single-class predictions; end configuration, no restarts")
    return config, code


def aggregate(values):
    values = [float(x) for x in values]
    if len(values) < 2 or not all(math.isfinite(x) for x in values):
        raise ValueError("Need at least two finite fold metrics")
    std = statistics.stdev(values)
    return dict(values=values, mean=statistics.mean(values), sample_std=std,
                sem=std / math.sqrt(len(values)), num_folds=len(values))


def read_result(directory, config, job):
    result = json.loads((directory / "cross_validation_results.json").read_text())
    folds = result["folds"]
    if result["selected_fold_ids_zero_based"] != config["selected_fold_ids"] or (
        sorted(f["fold_id_zero_based"] for f in folds) != config["selected_fold_ids"]
    ):
        raise ValueError("Incomplete or incompatible Enformer folds")
    count = min(job["quantity"], 10) if config["smoke"] else job["quantity"]
    if result["synthetic_train_size_per_fold"] != count or result["precision"] != "bf16":
        raise ValueError("Wrong synthetic count / precision")
    if result["smoke"] != config["smoke"]:
        raise ValueError("Cannot mix smoke results and real experiment results")
    valid = aggregate(f["best_validation"]["mcc"] for f in folds)
    test = aggregate(f["test"]["mcc"] for f in folds)
    for metrics, saved in ((valid, result["validation_aggregate"]["validation_mcc"]),
                           (test, result["primary_test_mcc_across_folds"])):
        for key in ("mean", "sem"):
            if not math.isclose(metrics[key], saved[key], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Saved aggregate does not match individual folds")
    return dict(job, status="completed", validation_mcc=valid["mean"], validation_sem=valid["sem"],
        test_mcc=test["mean"], test_sem=test["sem"], selected_folds=config["selected_fold_numbers"],
        result_dir=str(directory), mean_epochs=statistics.mean(f["epochs"] for f in folds))


def command_for(args, config, job, gpu):
    command = [sys.executable, "-u", str(args.output_root / "code/train_enformer_grid.py"),
               "--grid-root", str(args.output_root), "--job-id", job["id"]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ENFORMER_GRID_PROJECT_ROOT=str(ROOT),
        TOKENIZERS_PARALLELISM="false", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        USE_TF="0", WANDB_DISABLED="true", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    return command, env


def failure_details(directory):
    path = directory / "failure.json"
    if path.exists():
        value = json.loads(path.read_text())
        return {k: value[k] for k in ("failure_kind", "failure_detail")}
    return dict(failure_kind="process_error", failure_detail="Worker exited before recording a result; see train.log")


def maintain_models(args, config, records, best):
    if args.keep_models == "all":
        return
    winners = {r["id"] for r in best.values()} if args.keep_models == "best" else set()
    # Publish the replacement only after all of its fold checkpoints exist.
    for row in best.values():
        if args.keep_models == "best" and not all(
            (Path(row["result_dir"]) / f"fold_{fold}/best_valid.ckpt").is_file()
            for fold in config["selected_fold_numbers"]
        ):
            raise RuntimeError(f"Best Enformer configuration lacks a checkpoint: {row['id']}")
    for row in records.values():
        if row["status"] not in ("completed", "failed") or row["id"] in winners:
            continue
        directory = args.output_root / "runs" / row["id"]
        for path in directory.glob("fold_*/best_valid.ckpt"):
            if path.is_file() and not path.is_symlink():
                path.unlink()


def main(argv=None):
    args = parse_args(argv)
    config, code = configuration(args)
    jobs = queue.jobs_for(args)
    plan = dict(model="enformer", jobs=len(jobs), fold_trainings=len(jobs) * args.num_folds,
        total_folds=args.num_folds, selected_folds=config["selected_fold_numbers"],
        precision="bf16", max_fold_restarts=0, gpu_ids=args.gpu_ids, smoke=args.smoke,
        selection_metric=config["selection_metric"], output_root=str(args.output_root),
        normalized_inputs=[key for key, source in config["sources"].items() if source["normalize_real_order"]])
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("An Enformer queue already owns this output directory") from None
        manifest = args.output_root / "grid_config.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError("Grid/data/code changed; choose a new --output-root")
        elif any(p.name != ".queue.lock" for p in args.output_root.iterdir()):
            raise ValueError("Output is nonempty without a grid manifest; choose a new --output-root")
        atomic_json(manifest, config)
        atomic_json(args.output_root / "execution_plan.json", dict(plan, jobs_to_search=jobs))
        snapshot = args.output_root / "code"
        snapshot.mkdir(exist_ok=True)
        for name, source in code.items():
            target = snapshot / name
            if target.exists() and digest(target) != config["code_sha256"][name]:
                raise ValueError(f"Changed code snapshot: {target}")
            shutil.copy2(source, target)
        if args.prepare_only:
            print("Prepared grid and immutable code snapshots; training has not started.", flush=True)
            return 0
        return queue.run_queue(args, config, jobs, command_builder=command_for,
            result_reader=read_result, failure_reader=failure_details, model_maintainer=maintain_models)


if __name__ == "__main__":
    raise SystemExit(main())
