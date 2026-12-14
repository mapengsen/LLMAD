#!/usr/bin/env python3
"""Queue the GROVER synthetic-data-use runs across GPUs 0--6.

The queue has one worker per visible GPU.  A worker starts one fold process;
when that process exits successfully, the worker immediately claims the next
pending job.  Existing ``run_result.json`` files are treated as completed and
are skipped, so an interrupted queue can be restarted safely.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_grover_synthetic_methods.py"
OUTPUT = HERE / "outputs/grover_synthetic_usage_seed42"
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
FOLDS = (1, 2, 5, 7, 10)
METHODS = (
    ("weighted_joint_w0p2", "weighted_joint", 0.2),
    ("weighted_joint_w0p5", "weighted_joint", 0.5),
    ("synthetic_to_real", "synthetic_to_real", None),
    ("real_to_synthetic_to_real", "real_to_synthetic_to_real", None),
    ("confidence_filter", "confidence_filter", None),
    ("confidence_weight", "confidence_weight", None),
    ("representation_pretrain", "representation_pretrain", None),
    ("curriculum_mixing", "curriculum_mixing", None),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="debug only: run at most N jobs")
    args = parser.parse_args(argv)
    try:
        args.gpu_ids = [int(value.strip()) for value in args.gpu_ids.split(",")]
    except ValueError as error:
        parser.error(f"gpu-ids 无法解析：{error}")
    if not args.gpu_ids or len(set(args.gpu_ids)) != len(args.gpu_ids) or min(args.gpu_ids) < 0:
        parser.error("gpu-ids 必须是非空且不重复的非负整数")
    args.output_root = args.output_root.expanduser().resolve()
    return args


def jobs(args):
    result = []
    for method_label, method, weight in METHODS:
        for task in TASKS:
            for fold in FOLDS:
                run_id = f"{method_label}/{task}/fold_{fold}"
                output_dir = args.output_root / method_label / task / f"fold_{fold}"
                result.append({"id": run_id, "method_label": method_label, "method": method,
                               "task": task, "fold": fold, "weight": weight,
                               "output_dir": str(output_dir)})
    if args.limit:
        result = result[:args.limit]
    return result


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_command(job, args, gpu):
    command = [sys.executable, str(RUNNER), "--method", job["method"], "--task", job["task"],
               "--fold", str(job["fold"]), "--seed", str(args.seed), "--gpu-id", str(gpu),
               "--output-dir", job["output_dir"], "--confidence-threshold", str(args.confidence_threshold),
               "--max-epochs", str(args.max_epochs), "--patience", str(args.patience),
               "--num-workers", str(args.num_workers)]
    if job["weight"] is not None:
        command.extend(["--synthetic-weight", str(job["weight"])])
    if args.smoke:
        command.append("--smoke")
    return command


def aggregate(output: Path, planned_jobs):
    rows = []
    for job in planned_jobs:
        result_path = Path(job["output_dir"]) / "run_result.json"
        if result_path.exists():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            row = {"id": job["id"], "method": job["method_label"], "task": job["task"],
                   "fold": job["fold"], "status": "completed"}
            row.update({f"test_{key}": value for key, value in payload.get("test", {}).items()})
            rows.append(row)
    write_json(output / "aggregate.json", {
        "completed_runs": len(rows), "planned_runs": len(planned_jobs), "runs": rows,
    })
    if rows:
        import csv
        output.mkdir(parents=True, exist_ok=True)
        fields = sorted({key for row in rows for key in row})
        with (output / "aggregate.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main():
    args = parse_args()
    output = args.output_root
    planned = jobs(args)
    if args.dry_run:
        print(json.dumps({"planned_runs": len(planned), "gpu_ids": args.gpu_ids, "runs": planned[:5]},
                         ensure_ascii=False, indent=2))
        return 0
    if args.aggregate_only:
        aggregate(output, planned)
        return 0
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "queue_config.json", {
        "seed": args.seed, "folds": FOLDS, "tasks": TASKS,
        "confidence_threshold": args.confidence_threshold, "gpu_ids": args.gpu_ids,
        "planned_runs": len(planned), "runner": str(RUNNER), "runner_sha256": digest(RUNNER),
        "jobs": planned,
    })
    pending = queue.Queue()
    states = {}
    for job in planned:
        done = (Path(job["output_dir"]) / "run_result.json").exists()
        states[job["id"]] = {"status": "completed" if done else "pending"}
        if not done:
            pending.put(job)
    lock = threading.RLock()
    stop = threading.Event()

    def save_status():
        with lock:
            counts = Counter(state["status"] for state in states.values())
            write_json(output / "queue_status.json", {
                "pid": os.getpid(), "updated_at": time.time(), "gpu_ids": args.gpu_ids,
                "counts": dict(counts), "states": states,
            })

    def stop_handler(_signum, _frame):
        stop.set()

    old_handlers = {sig: signal.signal(sig, stop_handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    save_status()

    def worker(gpu):
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            log_path = output / "logs" / (job["id"].replace("/", "__") + f".gpu{gpu}.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command = build_command(job, args, gpu)
            with lock:
                states[job["id"]] = {"status": "running", "gpu": gpu, "started_at": time.time(),
                                      "log": str(log_path), "command": command}
                save_status()
            print(f"START gpu={gpu} {job['id']}", flush=True)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["HF_DATASETS_OFFLINE"] = "1"
            env["WANDB_DISABLED"] = "true"
            env["USE_TF"] = "0"
            env["PYTHONUNBUFFERED"] = "1"
            code = -1
            try:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"event": "launcher", "command": command, "gpu": gpu}, ensure_ascii=False) + "\n")
                    log.flush()
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                    code = process.wait()
            except Exception as error:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"launcher exception: {type(error).__name__}: {error}\n")
            result_exists = (Path(job["output_dir"]) / "run_result.json").exists()
            success = code == 0 and result_exists
            with lock:
                states[job["id"]].update(status="completed" if success else "failed",
                                          exit_code=code, finished_at=time.time())
                save_status()
            print(f"{'DONE' if success else 'FAILED'} gpu={gpu} {job['id']} exit={code}", flush=True)
            pending.task_done()

    try:
        with ThreadPoolExecutor(max_workers=len(args.gpu_ids)) as executor:
            futures = [executor.submit(worker, gpu) for gpu in args.gpu_ids]
            for future in futures:
                future.result()
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        aggregate(output, planned)
        save_status()
    counts = Counter(state["status"] for state in states.values())
    print(f"Queue finished: {dict(counts)}", flush=True)
    return 0 if counts.get("failed", 0) == 0 and counts.get("pending", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
