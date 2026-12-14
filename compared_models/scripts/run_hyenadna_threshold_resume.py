#!/usr/bin/env python3
"""Continue the missing HyenaDNA teacher and threshold downstream jobs.

The quantity queue owns all seven GPUs first.  This process waits for that
queue to become idle, rebuilds the three unavailable n=1000 teachers, freezes
their candidate scores, and then runs the missing threshold folds.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
import os
import queue
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/opt/conda/envs/visualdna/bin/python")
MODEL_PATH = ROOT / "compared_models/models/hyena-dna/weights/hyenadna-large-1m-seqlen-hf"
DATA_ROOT = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（1000）"
QUANTITY_STATE = ROOT / "outputs/quantity_20261012_hyenadna_resume/queue_state.json"
OUTPUT = ROOT / "outputs/threshold_20261012_hyenadna_resume"
TEACHER_FOLDS = {"H2AFZ": 3, "H3K4me1": 8, "splice_sites_donors": 3}
THRESHOLDS = ("t0.1", "t0.2", "t0.3", "t0.4", "t0.5", "t0.6", "t0.7", "t0.8", "t0.9", "all")
FOLDS = (1, 2, 6, 9)

# The report already contains these HyenaDNA folds.  Only the absent folds are
# queued; existing local output is also accepted on resume if present.
MISSING = {
    "H2AFZ": {"t0.6": (1, 9), "t0.8": (2,), "all": (1, 2, 6), "t0.9": FOLDS},
    "H3K4me1": {threshold: FOLDS for threshold in THRESHOLDS},
    "splice_sites_donors": {threshold: FOLDS for threshold in THRESHOLDS},
}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def run_process(command: list[str], log_path: Path, gpu: int) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONUNBUFFERED": "1",
                   "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": str(gpu)}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"command": command, "gpu": gpu, "started_at": time.time()}, ensure_ascii=False) + "\n")
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
    return process.returncode


def teacher_command(task: str, fold: int, output: Path, gpu: int) -> list[str]:
    synthetic = DATA_ROOT / task / "synthetic_train.csv"
    return [str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
            "--model", "hyenadna", "--dataset", task, "--num-folds", "10", "--folds", str(fold),
            "--data-root", str(DATA_ROOT), "--synthetic-file", str(synthetic), "--num-synthetic", "1000",
            "--batch-size", "64", "--learning-rate", "5e-4", "--epochs", "10000",
            "--early-stopping-patience", "5", "--precision", "bf16", "--model-path", str(MODEL_PATH),
            "--output-root", str(output), "--gpu-ids", str(gpu), "--runtime", "local"]


def teacher_complete(output: Path, fold: int) -> bool:
    return (output / f"fold_{fold}" / "fold_result.json").is_file() and \
        (output / f"fold_{fold}" / "training" / "model").is_dir()


def score_command(task: str, fold: int, teacher_output: Path, output: Path) -> list[str]:
    return [str(PYTHON), str(ROOT / "compared_models/scripts/score_hyenadna_teacher.py"),
            "--teacher-output", str(teacher_output), "--fold", str(fold),
            "--synthetic-file", str(DATA_ROOT / task / "synthetic_train.csv"),
            "--output-dir", str(output), "--batch-size", "64"]


def score_complete(output: Path) -> bool:
    return (output / "score_manifest.json").is_file() and all(
        (output / threshold / "synthetic_train.csv").is_file() for threshold in THRESHOLDS)


def downstream_command(task: str, threshold: str, fold: int, synthetic: Path, output: Path, gpu: int) -> list[str]:
    return [str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
            "--model", "hyenadna", "--dataset", task, "--num-folds", "10", "--folds", str(fold),
            "--data-root", str(DATA_ROOT), "--synthetic-file", str(synthetic), "--batch-size", "64",
            "--learning-rate", "5e-4", "--epochs", "10000", "--early-stopping-patience", "5",
            "--precision", "bf16", "--model-path", str(MODEL_PATH), "--output-root", str(output),
            "--gpu-ids", str(gpu), "--runtime", "local"]


def wait_for_quantity(state_path: Path) -> None:
    while True:
        try:
            state = json.loads(state_path.read_text())
            counts = state.get("counts", {})
            running = counts.get("running", 0) + counts.get("pending", 0) + counts.get("retry_pending", 0)
            if running == 0:
                print(json.dumps({"event": "quantity_idle", "counts": counts}), flush=True)
                return
            print(json.dumps({"event": "waiting_for_quantity", "counts": counts}), flush=True)
        except (FileNotFoundError, json.JSONDecodeError):
            print(json.dumps({"event": "waiting_for_quantity_state"}), flush=True)
        time.sleep(30)


def build_jobs() -> list[dict[str, object]]:
    jobs = []
    for task, thresholds in MISSING.items():
        for threshold, folds in thresholds.items():
            for fold in folds:
                output = OUTPUT / "downstream" / task / threshold / f"fold_{fold}"
                jobs.append({"id": f"{task}/{threshold}/fold_{fold}", "task": task, "threshold": threshold,
                             "fold": fold, "output": str(output),
                             "synthetic": str(OUTPUT / "teachers" / task / "scores" / threshold / "synthetic_train.csv"),
                             "status": "completed" if (output / f"fold_{fold}" / "fold_result.json").is_file() else "pending",
                             "retries": 0})
    return jobs


def run_teachers(gpus: list[int], state: dict[str, object], lock: threading.RLock) -> None:
    def save():
        with lock:
            write_json(OUTPUT / "queue_state.json", state)

    def one(task: str, gpu: int):
        fold = TEACHER_FOLDS[task]
        output = OUTPUT / "teachers" / task
        teacher_job = state["teachers"][task]
        teacher_job.update(status="running", gpu=gpu, started_at=time.time())
        save()
        code = 0
        if not teacher_complete(output, fold):
            code = run_process(teacher_command(task, fold, output, gpu), OUTPUT / "logs" / f"teacher__{task}.gpu{gpu}.log", gpu)
        if code == 0 and not teacher_complete(output, fold):
            code = 1
        if code == 0:
            score_output = output / "scores"
            if not score_complete(score_output):
                code = run_process(score_command(task, fold, output, score_output),
                                   OUTPUT / "logs" / f"score__{task}.gpu{gpu}.log", gpu)
        if code == 0 and score_complete(output / "scores"):
            teacher_job.update(status="completed", finished_at=time.time())
        else:
            teacher_job.update(status="failed", exit_code=code, finished_at=time.time())
        save()
        if code:
            raise RuntimeError(f"teacher or scoring failed: {task}, exit={code}")
        print(f"DONE teacher gpu={gpu} {task}", flush=True)

    threads = [threading.Thread(target=one, args=(task, gpu), daemon=False)
               for task, gpu in zip(TEACHER_FOLDS, gpus)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if any(value["status"] != "completed" for value in state["teachers"].values()):
        raise RuntimeError("one or more teachers failed")


def run_downstream(gpus: list[int], state: dict[str, object], max_retries: int, lock: threading.RLock) -> None:
    jobs = state["jobs"]
    pending: queue.Queue[dict[str, object]] = queue.Queue()
    for job in jobs.values():
        if job["status"] != "completed":
            pending.put(job)

    def save():
        with lock:
            counts = Counter(job["status"] for job in jobs.values())
            state["counts"] = dict(counts)
            state["updated_at"] = time.time()
            write_json(OUTPUT / "queue_state.json", state)

    def worker(gpu: int):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            output = Path(job["output"])
            command = downstream_command(job["task"], job["threshold"], int(job["fold"]),
                                         Path(job["synthetic"]), output, gpu)
            job.update(status="running", gpu=gpu, started_at=time.time(), log=str(OUTPUT / "logs" / f"{job['id'].replace('/', '__')}.gpu{gpu}.log"))
            save()
            code = run_process(command, Path(job["log"]), gpu)
            result = output / f"fold_{job['fold']}" / "fold_result.json"
            if code == 0 and result.is_file():
                job.update(status="completed", finished_at=time.time())
            elif job["retries"] < max_retries:
                job["retries"] += 1
                job["status"] = "retry_pending"
                pending.put(job)
            else:
                job.update(status="failed", exit_code=code, finished_at=time.time())
            save()
            pending.task_done()
            print(f"{'DONE' if job['status']=='completed' else 'FAILED'} gpu={gpu} {job['id']} exit={code}", flush=True)

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=False) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    save()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--wait-for-quantity", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    gpus = [int(value.strip()) for value in args.gpus.split(",") if value.strip()]
    if len(gpus) < 3 or len(set(gpus)) != len(gpus):
        raise SystemExit("at least three unique GPU ids are required")
    if not MODEL_PATH.is_dir() or not DATA_ROOT.is_dir():
        raise SystemExit("HyenaDNA model or n=1000 data is missing")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = {job["id"]: job for job in build_jobs()}
    state = {"pid": os.getpid(), "phase": "waiting", "gpus": gpus,
             "teachers": {task: {"status": "pending", "fold": fold} for task, fold in TEACHER_FOLDS.items()},
             "jobs": jobs, "counts": dict(Counter(job["status"] for job in jobs.values()))}
    write_json(OUTPUT / "queue_manifest.json", {"model": "hyenadna", "precision": "bf16", "teacher_folds": TEACHER_FOLDS,
                                                   "thresholds": THRESHOLDS, "downstream_folds": FOLDS, "missing_jobs": len(jobs)})
    if args.dry_run:
        print(json.dumps({"teachers": len(TEACHER_FOLDS), "jobs": len(jobs), "gpus": gpus}, ensure_ascii=False, indent=2))
        return 0
    lock = threading.RLock()
    if args.wait_for_quantity:
        wait_for_quantity(QUANTITY_STATE)
    state["phase"] = "teachers"
    write_json(OUTPUT / "queue_state.json", state)
    run_teachers(gpus[:3], state, lock)
    state["phase"] = "downstream"
    write_json(OUTPUT / "queue_state.json", state)
    run_downstream(gpus, state, args.max_retries, lock)
    state["phase"] = "complete" if all(job["status"] == "completed" for job in jobs.values()) else "failed"
    write_json(OUTPUT / "queue_state.json", state)
    print(json.dumps({"event": "queue_finished", "phase": state["phase"],
                      "counts": Counter(job["status"] for job in jobs.values())}, ensure_ascii=False), flush=True)
    return 0 if state["phase"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
