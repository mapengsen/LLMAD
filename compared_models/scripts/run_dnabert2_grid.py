#!/usr/bin/env python3
"""Eight-device work queue for DNABERT2 quantity / learning-rate / batch grids."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
QUANTITIES = (10, 50, 100, 200, 500, 1000, 2000, 5000)
LRS = ("1e-5", "1e-4", "1e-3")
BATCHES = (16, 32, 64)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--quantities", type=int, nargs="+", default=list(QUANTITIES),
                        help="Synthetic totals; 0 selects real-only training.")
    parser.add_argument("--learning-rates", nargs="+", choices=LRS, default=list(LRS))
    parser.add_argument("--batch-sizes", type=int, nargs="+", choices=BATCHES, default=list(BATCHES))
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--total-folds", type=int, choices=(4, 10), default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--max-fold-restarts", type=int, default=0,
                        help="Extra attempts after a collapsed fold; 0 means a single attempt.")
    parser.add_argument("--continue-from", type=Path,
                        help="Retain completed configurations from a stopped grid and run only the rest here.")
    parser.add_argument("--keep-models", choices=("best", "all", "none"), default="best",
                        help="Retain four models for the best configuration per task/quantity.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Separate tiny-data, two-step integration test.")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    for name in ("tasks", "quantities", "learning_rates", "batch_sizes"):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error(f"Duplicate values in {name}.")
    if any(n not in (0, *QUANTITIES) for n in args.quantities):
        parser.error("quantities must be 0 or one of 10,50,100,200,500,1000,2000,5000")
    try:
        args.gpu_ids = [int(x) for x in args.gpu_ids.split(",")]
        assert args.gpu_ids and len(args.gpu_ids) == len(set(args.gpu_ids))
        assert all(0 <= gpu <= 7 for gpu in args.gpu_ids)
    except (ValueError, AssertionError):
        parser.error("gpu-ids must be distinct device IDs in 0-7")
    if not 0 <= args.seed < 2**32 - 10:
        parser.error("seed is outside the supported range")
    if not 0 <= args.max_fold_restarts <= 9:
        parser.error("max-fold-restarts must be in 0-9")
    args.output_root = args.output_root.expanduser().resolve()
    if not args.output_root.is_relative_to(ROOT):
        parser.error("output-root must be inside this project")
    if args.continue_from is not None:
        args.continue_from = args.continue_from.expanduser().resolve()
        if not args.continue_from.is_relative_to(ROOT) or args.continue_from == args.output_root:
            parser.error("continue-from must be a different project output directory")
    return args


def jobs_for(args):
    return [dict(id=f"{task}/n{count}/lr{lr}_bs{batch}", task=task, quantity=count,
                 learning_rate=lr, batch_size=batch, precision=args.precision,
                 max_fold_restarts=args.max_fold_restarts, result_origin="current")
            for task, count, lr, batch in itertools.product(
                args.tasks, args.quantities, args.learning_rates, args.batch_sizes)]


def data_path(task, quantity):
    # The 100-row augmented dataset supplies the same original-order real pool
    # for the optional 0-row baseline; --real_kfold_pool_file excludes synthetic.
    return ROOT / f"data/NT_real_plus_synthetic_kfold_dnabert2（{quantity or 100}）" / task


def verify_same_rows(first, second):
    def rows(path):
        with Path(path).open(newline="") as handle:
            return Counter((r["sequence"], r["label"]) for r in csv.DictReader(handle))
    if rows(first) != rows(second):
        raise ValueError(f"Real samples differ, not just their order: {first}, {second}")


def configuration(args):
    import numpy as np
    folds = list(range(4)) if args.total_folds == 4 else sorted(
        int(i) for i in np.random.RandomState(args.seed).choice(10, 4, replace=False))
    sources = {}
    references = {}
    for task in args.tasks:
        directory = data_path(task, 100)
        summary = json.loads((directory / "conversion_summary.json").read_text())
        hashes = {name: digest(directory / name)
                  for name in ("train.csv", "dev.csv", "real_kfold_pool.csv", "test.csv")}
        if any(summary["sha256"].get(name) != value for name, value in hashes.items()):
            raise ValueError(f"Reference dataset checksum mismatch: {directory}")
        references[task] = {"path": str(directory), "sha256": hashes}
    for task, count in itertools.product(args.tasks, args.quantities):
        directory = data_path(task, count)
        summary_path = directory / "conversion_summary.json"
        summary = json.loads(summary_path.read_text())
        if count and summary["splits"]["synthetic_train"]["rows"] != count:
            raise ValueError(f"Synthetic count mismatch: {directory}")
        files = ["train.csv", "dev.csv", "real_kfold_pool.csv", "test.csv"]
        if count:
            files += ["synthetic_train.csv", "combined_train.csv"]
        hashes = {}
        for name in files:
            hashes[name] = digest(directory / name)
            if summary["sha256"].get(name) != hashes[name]:
                raise ValueError(f"Dataset checksum mismatch: {directory / name}")
        reference = references[task]
        if hashes["test.csv"] != reference["sha256"]["test.csv"]:
            raise ValueError(f"Quantities use different fixed test data: {directory}")
        reorder = hashes["real_kfold_pool.csv"] != reference["sha256"]["real_kfold_pool.csv"]
        if reorder:
            verify_same_rows(directory / "real_kfold_pool.csv", Path(reference["path"]) / "real_kfold_pool.csv")
        sources[f"{task}/n{count}"] = dict(path=str(directory), sha256=hashes,
            metadata_sha256=digest(summary_path), normalize_real_order=reorder)
    code = {
        "train_dnabert2_grid.py": ROOT / "compared_models/scripts/train_dnabert2_grid.py",
        "train_nt_kfold.py": ROOT / "compared_models/models/DNABERT_2/finetune/train_nt_kfold.py",
        "train.py": ROOT / "compared_models/models/DNABERT_2/finetune/train.py",
    }
    model = ROOT / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M"
    model_hashes = {p.name: digest(p) for p in sorted(model.iterdir())
                    if p.is_file() and p.suffix in (".py", ".json", ".bin", ".safetensors")}
    result = dict(schema_version=3, tasks=args.tasks, quantities=args.quantities,
                  learning_rates=args.learning_rates, batch_sizes=args.batch_sizes,
                  total_folds=args.total_folds, selected_fold_ids=folds,
                  selected_fold_numbers=[i + 1 for i in folds], seed=args.seed,
                  precision=args.precision, gradient_accumulation_steps=1,
                  max_fold_restarts=args.max_fold_restarts, early_stop_hard_collapsed_attempt=False,
                  max_epochs=1000, early_stopping_patience=5, smoke=args.smoke,
                  keep_models=args.keep_models, model_path=str(model), model_sha256=model_hashes,
                  selection_metric="mean_validation_mcc", sources=sources, real_references=references,
                  code_sha256={name: digest(path) for name, path in code.items()},
                  scheduler_sha256=digest(Path(__file__)))
    return result, code


def input_path(args, config, task, quantity):
    source = config["sources"][f"{task}/n{quantity}"]
    if source["normalize_real_order"]:
        return args.output_root / "inputs" / task / f"n{quantity}"
    return Path(source["path"])


def prepare_ordered_input(source, reference, output):
    """Copy an order-only mismatch into this experiment; leave source data intact."""
    verify_same_rows(source / "real_kfold_pool.csv", reference / "real_kfold_pool.csv")
    if digest(source / "test.csv") != digest(reference / "test.csv"):
        raise ValueError("Cannot normalize datasets with different test sets")
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((source / "conversion_summary.json").read_text())
    reference_summary = json.loads((reference / "conversion_summary.json").read_text())
    names = ("train.csv", "dev.csv", "real_kfold_pool.csv", "test.csv")
    for name in names:
        shutil.copy2(reference / name, output / name)
    shutil.copy2(source / "synthetic_train.csv", output / "synthetic_train.csv")
    with (output / "combined_train.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence", "label"], lineterminator="\n")
        writer.writeheader()
        for name in ("real_kfold_pool.csv", "synthetic_train.csv"):
            with (output / name).open(newline="") as rows:
                writer.writerows(csv.DictReader(rows))
    for name, split in reference_summary["splits"].items():
        if split["file"] in names:
            summary["splits"][name] = split
    summary.setdefault("split_policy", {})["real_kfold_pool"] = (
        "Same real samples, ordered identically to the task's n100 reference for every grid quantity")
    summary["grid_normalization"] = dict(original_path=str(source), reference_path=str(reference),
        original_sha256=json.loads((source / "conversion_summary.json").read_text())["sha256"],
        reference_sha256=reference_summary["sha256"], change="real sample order only; synthetic rows unchanged")
    summary["sha256"] = {name: digest(output / name)
                         for name in (*names, "synthetic_train.csv", "combined_train.csv")}
    summary.pop("training_profile", None)
    atomic_json(output / "conversion_summary.json", summary)


def smoke_data(source, output, quantity):
    output.mkdir(parents=True, exist_ok=True)
    def first_rows(name, count):
        with (source / name).open() as handle:
            return list(itertools.islice(csv.DictReader(handle), count))
    pool = first_rows("real_kfold_pool.csv", 80)
    synthetic = []
    if quantity:
        by_label = {}
        for row in first_rows("synthetic_train.csv", quantity):
            by_label.setdefault(row["label"], []).append(row)
        # Source files may be grouped by label; the tiny fixture needs both classes.
        synthetic = [row for batch in itertools.zip_longest(*by_label.values())
                     for row in batch if row is not None][:min(quantity, 10)]
    datasets = dict(train=pool[:64], dev=pool[64:], real_kfold_pool=pool,
                    test=first_rows("test.csv", 24), synthetic_train=synthetic,
                    combined_train=pool + synthetic)
    for name, rows in datasets.items():
        with (output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence", "label"])
            writer.writeheader(); writer.writerows(rows)
    metadata = dict(
        splits={name: {"file": f"{name}.csv", "rows": len(rows)} for name, rows in datasets.items()},
        integrity=dict(kfold_pool_only_real_nt=True, synthetic_only_in_fold_train=True,
                       validation_and_test_only_real_nt=True),
        sha256={f"{name}.csv": digest(output / f"{name}.csv") for name in datasets},
        smoke_test=True)
    atomic_json(output / "conversion_summary.json", metadata)
    return output


def command_for(args, config, job, gpu):
    directory = args.output_root / "runs" / job["id"]
    source = input_path(args, config, job["task"], job["quantity"])
    if args.smoke:
        source = args.output_root / "smoke_data" / job["task"] / f"n{job['quantity']}"
    command = [sys.executable, "-u", str(args.output_root / "code/train_dnabert2_grid.py"),
               "--engine-dir", str(args.output_root / "code"),
               "--model_name_or_path", config["model_path"], "--data_path", str(source),
               "--output_dir", str(directory), "--run_name", job["id"].replace("/", "_"),
               "--learning_rate", job["learning_rate"],
               "--per_device_train_batch_size", str(job["batch_size"]),
               "--per_device_eval_batch_size", "64", "--gradient_accumulation_steps", "1",
               "--total_folds", str(args.total_folds), "--selected_fold_count", "4",
               "--selected_fold_ids", ",".join(map(str, config["selected_fold_ids"])),
               "--fold_seed", str(args.seed), "--seed", str(args.seed), "--data_seed", str(args.seed),
               "--bf16", str(args.precision == "bf16"), "--fp16", "False", "--tf32", "False",
               "--save_model", "True", "--save_only_model", "True", "--save_safetensors", "False",
               "--save_total_limit", "1", "--resume_kfold", "True", "--strict_resume_compatibility", "True",
               "--dataloader_num_workers", "0", "--disable_tqdm", "True", "--logging_strategy", "epoch",
               "--max_fold_restarts", str(args.max_fold_restarts),
               "--early_stop_hard_collapsed_attempt", "False", "--report_to", "none"]
    command += (["--synthetic_train_file", "synthetic_train.csv"] if job["quantity"]
                else ["--real_kfold_pool_file", "real_kfold_pool.csv"])
    if args.smoke:
        command += ["--grid-smoke", "--max_steps", "2", "--num_train_epochs", "1"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false",
               TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", USE_TF="0", WANDB_DISABLED="true",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    # A child is always an independent single-device process, never a DDP rank.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    return command, env


def read_result(directory, config, job):
    summary = json.loads((directory / "cross_validation_results.json").read_text())
    if summary["selected_fold_ids_zero_based"] != config["selected_fold_ids"]:
        raise ValueError("Completed run uses different folds")
    folds = summary["folds"]
    if len(folds) != 4 or sorted(f["fold_id_zero_based"] for f in folds) != config["selected_fold_ids"]:
        raise ValueError("Incomplete/duplicate fold results")
    expected_count = min(job["quantity"], 10) if config["smoke"] else job["quantity"]
    if summary["synthetic_train_size_per_fold"] != expected_count:
        raise ValueError("Completed run has wrong synthetic count")
    validation = summary["validation_aggregate"]["validation_mcc"]
    test = summary["primary_test_mcc_across_folds"]
    if not all(math.isfinite(float(x)) for x in (validation["mean"], test["mean"], test["sem"])):
        raise ValueError("Non-finite result")
    return dict(job, status="completed", validation_mcc=validation["mean"],
                validation_sem=validation["sem"], test_mcc=test["mean"], test_sem=test["sem"],
                selected_folds=config["selected_fold_numbers"], result_dir=str(directory),
                mean_epochs=sum(f["train_metrics"].get("epoch", 0) for f in folds) / 4)


def retain_completed(source, config, jobs):
    """Reuse only complete four-fold results, with their original precision recorded."""
    previous_config = json.loads((source / "grid_config.json").read_text())
    for key in ("tasks", "quantities", "learning_rates", "batch_sizes", "total_folds",
                "selected_fold_ids", "seed", "gradient_accumulation_steps", "max_epochs",
                "early_stopping_patience", "smoke", "model_path", "model_sha256",
                "selection_metric", "sources", "real_references"):
        if previous_config.get(key) != config.get(key):
            raise ValueError(f"Continuation changes a protected experiment setting: {key}")
    for name in ("train_nt_kfold.py", "train.py"):
        if previous_config["code_sha256"][name] != config["code_sha256"][name]:
            raise ValueError(f"Continuation changes the training engine: {name}")
    previous_status = json.loads((source / "status.json").read_text())
    previous_rows = {row["id"]: row for row in previous_status["results"]}
    if set(previous_rows) != {job["id"] for job in jobs}:
        raise ValueError("Continuation job IDs do not match the source grid")
    if any(row["status"] == "running" for row in previous_rows.values()):
        raise ValueError("Stop the source grid before continuing it in a new directory")
    retained, result_hashes = {}, {}
    for job in jobs:
        previous = previous_rows[job["id"]]
        job["previous_status"] = previous["status"]
        if previous["status"] != "completed":
            continue
        directory = Path(previous.get("result_dir", source / "runs" / job["id"]))
        record = read_result(directory, previous_config, job)
        record.update(precision=previous.get("precision", previous_config["precision"]),
                      max_fold_restarts=previous.get("max_fold_restarts", previous_config.get("max_fold_restarts", 2)),
                      result_origin="retained", retained_from=str(source))
        record.update({key: previous[key] for key in ("gpu", "started_at", "finished_at") if key in previous})
        retained[job["id"]] = record
        result_hashes[job["id"]] = digest(directory / "cross_validation_results.json")
    config["continuation"] = dict(source=str(source),
        source_config_sha256=digest(source / "grid_config.json"),
        source_status_sha256=digest(source / "status.json"),
        previous_counts=previous_status["counts"], retained_completed=len(retained),
        configurations_to_train=len(jobs)-len(retained), completed_result_sha256=result_hashes)
    return retained


def failure_details(directory):
    path = directory / "train.log"
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 16384))
        tail = handle.read().decode(errors="replace")
    errors = [line for line in tail.splitlines() if re.match(r"\w*(?:Error|Exception):", line)]
    detail = errors[-1] if errors else "See train.log for the process failure"
    kind = "collapsed" if re.search(r"Fold \d+ collapsed for all seeds", detail) else "process_error"
    return dict(failure_kind=kind, failure_detail=detail)


def best_rows(records):
    best = {}
    for row in records:
        if row["status"] != "completed":
            continue
        key = (row["task"], row["quantity"])
        # Deterministic ties never consult the test set.
        score = (-row["validation_mcc"], float(row["learning_rate"]), row["batch_size"])
        previous = best.get(key)
        if previous is None or score < (-previous["validation_mcc"], float(previous["learning_rate"]), previous["batch_size"]):
            best[key] = row
    return best


def write_csv(path, rows, fields):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def publish(output, jobs, records):
    ordered = [records.get(j["id"], dict(j, status="pending")) for j in jobs]
    best = best_rows(ordered)
    fields = ["task", "quantity", "learning_rate", "batch_size", "precision", "max_fold_restarts",
              "result_origin", "previous_status", "status", "validation_mcc",
              "validation_sem", "test_mcc", "test_sem", "selected_folds", "result_dir",
              "failure_kind", "failure_detail", "error"]
    write_csv(output / "grid_results.csv", ordered, fields)
    write_csv(output / "best_results.csv", list(best.values()), fields)
    counts = {state: sum(r["status"] == state for r in ordered)
              for state in ("pending", "running", "completed", "failed", "interrupted")}
    retained_count = sum(row.get("result_origin") == "retained" for row in ordered)
    atomic_json(output / "status.json", {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "jobs": len(jobs), "counts": counts, "retained_completed": retained_count,
        "new_completed": counts["completed"] - retained_count,
        "configurations_to_train": len(jobs) - retained_count, "results": ordered})
    for (task, quantity), row in best.items():
        group = [r for r in ordered if r["task"] == task and r["quantity"] == quantity]
        target = output / "best" / task / f"n{quantity}"
        atomic_json(target / "best_result.json", dict(row,
            selection_metric="mean_validation_mcc", configurations_requested=len(group),
            configurations_completed=sum(r["status"] == "completed" for r in group),
            search_finished=all(r["status"] in ("completed", "failed") for r in group)))
        shutil.copy2(Path(row["result_dir"]) / "cross_validation_results.json", target / "cross_validation_results.json")
        link = target / "models"
        if link.is_symlink():
            link.unlink()
        if not link.exists():
            link.symlink_to(os.path.relpath(row["result_dir"], target), target_is_directory=True)
    return best, counts


def prune_models(directory):
    # Only artifacts inside this run's private directory are eligible.
    removed = []
    for path in directory.rglob("*"):
        if path.is_file() and not path.is_symlink() and (
            path.name in ("pytorch_model.bin", "model.safetensors", "optimizer.pt", "scheduler.pt")
        ):
            removed.append(dict(path=str(path), bytes=path.stat().st_size))
            path.unlink()
    return removed


def maintain_best_models(args, config, records, best):
    if args.keep_models == "all":
        return
    winners = {row["id"] for row in best.values()} if args.keep_models == "best" else set()
    for row in records.values():
        if row["status"] not in ("completed", "failed") or row["id"] in winners:
            continue
        if row.get("result_origin") != "retained":
            prune_models(args.output_root / "runs" / row["id"])
            continue
        # Continue the original best-only policy across both precisions. Never
        # discard a retained model until its replacement has all four models.
        replacement = best.get((row["task"], row["quantity"]))
        if args.keep_models != "best" or not replacement or replacement.get("result_origin") == "retained":
            continue
        replacement_dir = Path(replacement["result_dir"])
        if not all(any((replacement_dir / f"fold_{fold}" / name).is_file()
                       for name in ("pytorch_model.bin", "model.safetensors"))
                   for fold in config["selected_fold_numbers"]):
            continue
        directory = Path(row["result_dir"]).resolve()
        if not directory.is_relative_to(Path(row["retained_from"]).resolve() / "runs"):
            raise ValueError(f"Refusing to prune models outside the declared source runs: {directory}")
        removed = prune_models(directory)
        if removed:
            atomic_json(args.output_root / "superseded_models" / row["id"] / "pruning.json",
                        dict(original=row["id"], replacement=replacement["id"],
                             replacement_dir=str(replacement_dir), removed=removed,
                             metrics_and_predictions_preserved=True))


def run_queue(args, config, jobs, retained=None, *, command_builder=None,
              result_reader=None, failure_reader=None, model_maintainer=None):
    # Other native-model grids share scheduling, restart handling and CSV output.
    build_command = command_builder or command_for
    load_result = result_reader or read_result
    load_failure = failure_reader or failure_details
    maintain_models = model_maintainer or maintain_best_models
    output = args.output_root
    records = dict(retained or {})
    for job in jobs:
        if job["id"] in records:
            continue
        status_path = output / "runs" / job["id"] / "job_status.json"
        if not status_path.exists():
            continue
        previous = json.loads(status_path.read_text())
        if previous["status"] == "completed":
            records[job["id"]] = dict(load_result(status_path.parent, config, job), **{
                k: previous[k] for k in ("gpu", "started_at", "finished_at") if k in previous})
        elif previous["status"] == "failed" and (
            not args.retry_failed or previous.get("failure_kind") == "collapsed"
        ):
            records[job["id"]] = previous
    pending = [j for j in jobs if j["id"] not in records]
    active = {}
    interrupted = False
    def stop(signum, _frame):
        nonlocal interrupted
        interrupted = True
        for process, *_ in active.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
    old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    publish(output, jobs, records)
    try:
        while pending or active:
            launched = False
            for gpu, (process, job, log, started) in list(active.items()):
                if process.poll() is None:
                    continue
                log.close(); del active[gpu]
                directory = output / "runs" / job["id"]
                try:
                    if process.returncode:
                        raise RuntimeError(f"exit code {process.returncode}; see {directory / 'train.log'}")
                    record = load_result(directory, config, job)
                except Exception as exc:
                    record = dict(job, status="interrupted" if interrupted else "failed", error=str(exc))
                    if not interrupted:
                        record.update(load_failure(directory))
                record.update(gpu=gpu, started_at=started, finished_at=time.time())
                records[job["id"]] = record
                atomic_json(directory / "job_status.json", record)
                best, counts = publish(output, jobs, records)
                maintain_models(args, config, records, best)
                print(f"[finish] ppu={gpu} {job['id']} {record['status']} {counts}", flush=True)
            if interrupted:
                if not active:
                    break
            else:
                for gpu in args.gpu_ids:
                    if gpu in active or not pending:
                        continue
                    job = pending.pop(0)
                    directory = output / "runs" / job["id"]
                    directory.mkdir(parents=True, exist_ok=True)
                    command, env = build_command(args, config, job, gpu)
                    atomic_json(directory / "command.json", {"argv": command, "CUDA_VISIBLE_DEVICES": str(gpu)})
                    log = (directory / "train.log").open("a", buffering=1)
                    started = time.time()
                    try:
                        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                   start_new_session=True, cwd=ROOT)
                    except OSError:
                        log.close()
                        raise
                    active[gpu] = (process, job, log, started)
                    records[job["id"]] = dict(job, status="running", gpu=gpu, started_at=started)
                    atomic_json(directory / "job_status.json", records[job["id"]])
                    print(f"[start] ppu={gpu} {job['id']} pid={process.pid}", flush=True)
                    launched = True
                if launched:
                    publish(output, jobs, records)
            if active:
                time.sleep(1)
        _, counts = publish(output, jobs, records)
        return 130 if interrupted else (1 if counts["failed"] else 0)
    finally:
        for process, _, log, _ in active.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()
            log.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def main(argv=None):
    args = parse_args(argv)
    with ExitStack() as locks:
        if args.continue_from is not None:
            # Keep the retained models/results stable while this queue uses them.
            source_lock = locks.enter_context((args.continue_from / ".queue.lock").open("r"))
            try:
                fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("The source grid is still running; stop it first") from None
        config, sources = configuration(args)
        jobs = jobs_for(args)
        retained = retain_completed(args.continue_from, config, jobs) if args.continue_from else {}
        plan = dict(output_root=str(args.output_root), jobs=len(jobs), retained_completed=len(retained),
                    configurations_to_train=len(jobs)-len(retained),
                    fold_trainings=(len(jobs)-len(retained))*4, precision=args.precision,
                    max_fold_restarts=args.max_fold_restarts, gpu_ids=args.gpu_ids,
                    selected_folds=config["selected_fold_numbers"],
                    normalized_inputs=[key for key, source in config["sources"].items()
                                       if source["normalize_real_order"]],
                    smoke=args.smoke, selection_metric=config["selection_metric"])
        print(json.dumps(plan, ensure_ascii=False), flush=True)
        if args.dry_run:
            return 0
        args.output_root.mkdir(parents=True, exist_ok=True)
        lock = locks.enter_context((args.output_root / ".queue.lock").open("w"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A scheduler already owns this output directory") from None
        manifest = args.output_root / "grid_config.json"
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise RuntimeError("Existing output has a different grid/data/code configuration; use a new output-root")
        atomic_json(manifest, config)
        atomic_json(args.output_root / "execution_plan.json", dict(plan,
            retained_ids=list(retained), train_ids=[j["id"] for j in jobs if j["id"] not in retained]))
        atomic_json(args.output_root / "retained_results.json", list(retained.values()))
        code = args.output_root / "code"
        code.mkdir(exist_ok=True)
        for name, source in sources.items():
            destination = code / name
            if destination.exists() and digest(destination) != config["code_sha256"][name]:
                raise RuntimeError(f"Snapshot checksum mismatch: {destination}")
            shutil.copy2(source, destination)
        for task, count in itertools.product(args.tasks, args.quantities):
            source = config["sources"][f"{task}/n{count}"]
            prepared = input_path(args, config, task, count)
            if source["normalize_real_order"]:
                prepare_ordered_input(Path(source["path"]), Path(config["real_references"][task]["path"]), prepared)
            if args.smoke:
                smoke_data(prepared, args.output_root / "smoke_data" / task / f"n{count}", count)
        return run_queue(args, config, jobs, retained)


if __name__ == "__main__":
    raise SystemExit(main())
