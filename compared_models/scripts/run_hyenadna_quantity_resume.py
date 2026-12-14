#!/usr/bin/env python3
"""Resume the unfinished HyenaDNA quantity grid on one process per GPU.

Each queue item is one model/dataset/quantity configuration and runs the four
selected 10-fold splits (1, 2, 6, 9) sequentially.  ``run_downstream.py``
already writes one fold_result.json per fold, so an interrupted item is safe to
rerun and only missing folds are trained.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/opt/conda/envs/visualdna/bin/python")
MODEL_PATH = ROOT / "compared_models/models/hyena-dna/weights/hyenadna-large-1m-seqlen-hf"
QUANTITIES = (10, 50, 100, 200, 500, 1000, 2000, 5000)
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
SELECTED_FOLDS = (1, 2, 6, 9)
QUANTITY_OUTPUT = ROOT / "outputs/quantity_20261012_hyenadna_resume"


def missing_from_report() -> list[tuple[str, int]]:
    completed = {
        "H2AFZ": {10, 50, 200, 500, 2000},
        "H3K4me1": {200},
        "enhancers": set(QUANTITIES),
        "promoter_all": set(QUANTITIES),
        "splice_sites_donors": set(),
    }
    return [(task, n) for task in TASKS for n in QUANTITIES if n not in completed[task]]


def fold_result_paths(output: Path) -> list[Path]:
    return [output / f"fold_{fold}" / "fold_result.json" for fold in SELECTED_FOLDS]


def item_status(output: Path) -> str:
    paths = fold_result_paths(output)
    completed = sum(path.is_file() for path in paths)
    if completed == len(paths):
        return "completed"
    if completed:
        return "partial"
    return "pending"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def build_command(task: str, quantity: int, output: Path, gpu: int) -> list[str]:
    data_root = ROOT / f"data/NT_real_plus_synthetic_kfold_dnabert2（{quantity}）"
    synthetic = data_root / task / "synthetic_train.csv"
    return [
        str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
        "--model", "hyenadna", "--dataset", task,
        "--num-folds", "10", "--folds", *(str(fold) for fold in SELECTED_FOLDS),
        "--data-root", str(data_root), "--synthetic-file", str(synthetic),
        "--num-synthetic", str(quantity), "--batch-size", "64",
        "--learning-rate", "5e-4", "--epochs", "10000",
        "--early-stopping-patience", "5", "--precision", "bf16",
        "--model-path", str(MODEL_PATH), "--output-root", str(output),
        "--gpu-ids", str(gpu), "--runtime", "local",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6")
    parser.add_argument("--output-root", type=Path, default=QUANTITY_OUTPUT)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    gpus = [int(value.strip()) for value in args.gpus.split(",") if value.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise SystemExit("--gpus must contain unique GPU ids")
    if not PYTHON.is_file():
        raise SystemExit(f"missing Python environment: {PYTHON}")
    if not MODEL_PATH.is_dir():
        raise SystemExit(f"missing HyenaDNA model: {MODEL_PATH}")

    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for task, quantity in missing_from_report():
        output = root / task / f"n{quantity}"
        jobs.append(dict(id=f"{task}/n{quantity}", task=task, quantity=quantity,
                         output=str(output), status=item_status(output), retries=0))
    manifest = root / "queue_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous.get("selected_folds") != list(SELECTED_FOLDS):
            raise SystemExit("existing queue_manifest.json has different selected folds")
    write_json(manifest, {
        "version": 1, "model": "hyenadna", "precision": "bf16",
        "learning_rate": 5e-4, "batch_size": 64, "max_epochs": 10000,
        "early_stopping_patience": 5, "num_folds": 10,
        "selected_folds": list(SELECTED_FOLDS), "jobs": jobs,
    })
    if args.dry_run:
        print(json.dumps({"jobs": len(jobs), "gpus": gpus, "queue_root": str(root)}, ensure_ascii=False, indent=2))
        return 0

    state = {job["id"]: job for job in jobs}
    pending: queue.Queue[dict] = queue.Queue()
    for job in jobs:
        if job["status"] != "completed":
            pending.put(job)
    active: dict[int, subprocess.Popen] = {}
    lock = threading.RLock()
    stop = threading.Event()

    def save_state() -> None:
        with lock:
            counts = Counter(job["status"] for job in state.values())
            write_json(root / "queue_state.json", {
                "updated_at": time.time(), "pid": os.getpid(), "gpus": gpus,
                "counts": dict(counts), "jobs": state,
            })

    def interrupt(signum, _frame) -> None:
        stop.set()
        with lock:
            processes = list(active.values())
        for process in processes:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    save_state()

    def worker(gpu: int) -> None:
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            output = Path(job["output"])
            log_path = root / "logs" / f"{job['id'].replace('/', '__')}.gpu{gpu}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command = build_command(job["task"], job["quantity"], output, gpu)
            job["status"] = "running"; job["gpu"] = gpu; job["started_at"] = time.time()
            job["log"] = str(log_path); save_state()
            print(f"START gpu={gpu} {job['id']}", flush=True)
            code = 1
            try:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"command": command, "started_at": time.time()}, ensure_ascii=False) + "\n")
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                                    "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
                    with lock: active[gpu] = process
                    code = process.wait()
            finally:
                with lock: active.pop(gpu, None)
            status = item_status(output)
            if code == 0 and status == "completed":
                job["status"] = "completed"
            elif job["retries"] < args.max_retries and not stop.is_set():
                job["status"] = "retry_pending"; job["retries"] += 1; pending.put(job)
            else:
                job["status"] = "failed"; job["exit_code"] = code
            job["fold_status"] = status; job["finished_at"] = time.time(); save_state()
            print(f"{'DONE' if job['status']=='completed' else 'FAILED'} gpu={gpu} {job['id']} exit={code} folds={status}", flush=True)
            pending.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=False) for gpu in gpus]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    save_state()
    counts = Counter(job["status"] for job in state.values())
    print(json.dumps({"event": "queue_finished", "counts": dict(counts)}, ensure_ascii=False), flush=True)
    return 0 if counts.get("completed", 0) == len(state) else 1


if __name__ == "__main__":
    raise SystemExit(main())
