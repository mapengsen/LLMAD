#!/usr/bin/env python3
"""Use extra shared GPUs while another HyenaDNA queue is already running.

The local quantity/threshold schedulers were started before the second
machine was added and keep their queues in memory.  This process therefore
does not write those queue files.  It scans the shared output directories,
avoids jobs reported as running by the local scheduler, and lets the output
directory lock make an occasional race harmless.  Every remote worker takes
another incomplete item as soon as its previous item exits.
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
import threading
import time


ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/opt/conda/envs/visualdna/bin/python")
MODEL_PATH = ROOT / "compared_models/models/hyena-dna/weights/hyenadna-large-1m-seqlen-hf"
QUANTITIES = (10, 50, 100, 200, 500, 1000, 2000, 5000)
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
FOLDS = (1, 2, 6, 9)
QUANTITY_OUTPUT = ROOT / "outputs/quantity_20261012_hyenadna_resume"
THRESHOLD_OUTPUT = ROOT / "outputs/threshold_20261012_hyenadna_resume"
QUANTITY_STATE = QUANTITY_OUTPUT / "queue_state.json"
THRESHOLD_STATE = THRESHOLD_OUTPUT / "queue_state.json"
REMOTE_STATE = ROOT / "outputs/remote_hyenadna_workers_state.json"
REMOTE_LOG_ROOT = ROOT / "outputs/remote_hyenadna_workers_logs"

TEACHER_FOLDS = {"H2AFZ": 3, "H3K4me1": 8, "splice_sites_donors": 3}
THRESHOLDS = ("t0.1", "t0.2", "t0.3", "t0.4", "t0.5", "t0.6", "t0.7", "t0.8", "t0.9", "all")
MISSING_THRESHOLD = {
    "H2AFZ": {"t0.6": (1, 9), "t0.8": (2,), "all": (1, 2, 6), "t0.9": FOLDS},
    "H3K4me1": {threshold: FOLDS for threshold in THRESHOLDS},
    "splice_sites_donors": {threshold: FOLDS for threshold in THRESHOLDS},
}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_json(path: Path, default: object) -> object:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def local_job_status(path: Path, job_id: str) -> str | None:
    state = read_json(path, {})
    job = state.get("jobs", {}).get(job_id, {}) if isinstance(state, dict) else {}
    return job.get("status") if isinstance(job, dict) else None


def local_phase(path: Path) -> str | None:
    state = read_json(path, {})
    return state.get("phase") if isinstance(state, dict) else None


def quantity_missing_from_report() -> list[tuple[str, int]]:
    completed = {
        "H2AFZ": {10, 50, 200, 500, 2000},
        "H3K4me1": {200},
        "enhancers": set(QUANTITIES),
        "promoter_all": set(QUANTITIES),
        "splice_sites_donors": set(),
    }
    return [(task, n) for task in TASKS for n in QUANTITIES if n not in completed[task]]


def quantity_complete(output: Path) -> bool:
    return all((output / f"fold_{fold}" / "fold_result.json").is_file() for fold in FOLDS)


def threshold_complete(output: Path, fold: int) -> bool:
    return (output / f"fold_{fold}" / "fold_result.json").is_file()


def score_complete(output: Path) -> bool:
    return (output / "score_manifest.json").is_file() and all(
        (output / threshold / "synthetic_train.csv").is_file() for threshold in THRESHOLDS
    )


def quantity_command(task: str, quantity: int, output: Path, gpu: int) -> list[str]:
    data_root = ROOT / f"data/NT_real_plus_synthetic_kfold_dnabert2（{quantity}）"
    return [
        str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
        "--model", "hyenadna", "--dataset", task, "--num-folds", "10", "--folds",
        *(str(fold) for fold in FOLDS), "--data-root", str(data_root),
        "--synthetic-file", str(data_root / task / "synthetic_train.csv"),
        "--num-synthetic", str(quantity), "--batch-size", "64", "--learning-rate", "5e-4",
        "--epochs", "10000", "--early-stopping-patience", "5", "--precision", "bf16",
        "--model-path", str(MODEL_PATH), "--output-root", str(output), "--gpu-ids", str(gpu),
        "--runtime", "local",
    ]


def teacher_command(task: str, output: Path, gpu: int) -> list[str]:
    data_root = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（1000）"
    return [
        str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
        "--model", "hyenadna", "--dataset", task, "--num-folds", "10", "--folds",
        str(TEACHER_FOLDS[task]), "--data-root", str(data_root), "--synthetic-file",
        str(data_root / task / "synthetic_train.csv"), "--num-synthetic", "1000",
        "--batch-size", "64", "--learning-rate", "5e-4", "--epochs", "10000",
        "--early-stopping-patience", "5", "--precision", "bf16", "--model-path",
        str(MODEL_PATH), "--output-root", str(output), "--gpu-ids", str(gpu), "--runtime", "local",
    ]


def score_command(task: str, output: Path) -> list[str]:
    data_root = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（1000）"
    return [
        str(PYTHON), str(ROOT / "compared_models/scripts/score_hyenadna_teacher.py"),
        "--teacher-output", str(output), "--fold", str(TEACHER_FOLDS[task]),
        "--synthetic-file", str(data_root / task / "synthetic_train.csv"),
        "--output-dir", str(output / "scores"), "--batch-size", "64",
    ]


def threshold_command(task: str, threshold: str, fold: int, synthetic: Path,
                      output: Path, gpu: int) -> list[str]:
    data_root = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（1000）"
    return [
        str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
        "--model", "hyenadna", "--dataset", task, "--num-folds", "10", "--folds", str(fold),
        "--data-root", str(data_root), "--synthetic-file", str(synthetic), "--batch-size", "64",
        "--learning-rate", "5e-4", "--epochs", "10000", "--early-stopping-patience", "5",
        "--precision", "bf16", "--model-path", str(MODEL_PATH), "--output-root", str(output),
        "--gpu-ids", str(gpu), "--runtime", "local",
    ]


def run_process(command: list[str], log_path: Path, gpu: int) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"command": command, "gpu": gpu, "started_at": time.time()}, ensure_ascii=False) + "\n")
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
    return process.returncode


class SharedQueue:
    def __init__(self, phase: str, gpus: list[int], max_retries: int, poll_seconds: int):
        self.phase = phase
        self.gpus = gpus
        self.max_retries = max_retries
        self.poll_seconds = poll_seconds
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.claimed: set[str] = set()
        self.next_try: dict[str, float] = {}
        self.jobs: dict[str, dict[str, object]] = {}
        self.local_state = QUANTITY_STATE if phase == "quantity" else THRESHOLD_STATE
        self.state_path = REMOTE_STATE
        self._build_jobs()

    def _build_jobs(self) -> None:
        if self.phase == "quantity":
            for task, quantity in quantity_missing_from_report():
                job_id = f"{task}/n{quantity}"
                output = QUANTITY_OUTPUT / task / f"n{quantity}"
                self.jobs[job_id] = {"id": job_id, "task": task, "quantity": quantity,
                                     "output": str(output), "status": "pending", "retries": 0}
        else:
            for task, thresholds in MISSING_THRESHOLD.items():
                for threshold, folds in thresholds.items():
                    for fold in folds:
                        job_id = f"{task}/{threshold}/fold_{fold}"
                        output = THRESHOLD_OUTPUT / "downstream" / task / threshold / f"fold_{fold}"
                        synthetic = THRESHOLD_OUTPUT / "teachers" / task / "scores" / threshold / "synthetic_train.csv"
                        self.jobs[job_id] = {"id": job_id, "task": task, "threshold": threshold,
                                             "fold": fold, "output": str(output), "synthetic": str(synthetic),
                                             "status": "pending", "retries": 0}

    def complete(self, job: dict[str, object]) -> bool:
        output = Path(str(job["output"]))
        if self.phase == "quantity":
            return quantity_complete(output)
        return threshold_complete(output, int(job["fold"]))

    def save(self) -> None:
        with self.lock:
            counts = Counter(str(job["status"]) for job in self.jobs.values())
            write_json(self.state_path, {"pid": os.getpid(), "phase": self.phase, "gpus": self.gpus,
                                         "counts": dict(counts), "updated_at": time.time(), "jobs": self.jobs})

    def eligible(self, job: dict[str, object]) -> bool:
        job_id = str(job["id"])
        if job_id in self.claimed or self.complete(job):
            return False
        if self.next_try.get(job_id, 0) > time.time():
            return False
        if local_job_status(self.local_state, job_id) == "running":
            return False
        return str(job["status"]) not in {"failed", "completed"}

    def take(self) -> dict[str, object] | None:
        with self.lock:
            for job in self.jobs.values():
                if self.eligible(job):
                    job_id = str(job["id"])
                    self.claimed.add(job_id)
                    job.update(status="running_remote", started_at=time.time())
                    self.save()
                    return job
        return None

    def all_finished(self) -> bool:
        with self.lock:
            return all(self.complete(job) or str(job["status"]) == "failed" for job in self.jobs.values())

    def worker(self, gpu: int) -> None:
        while not self.stop.is_set():
            job = self.take()
            if job is None:
                if self.all_finished():
                    return
                time.sleep(self.poll_seconds)
                continue
            job_id = str(job["id"])
            output = Path(str(job["output"]))
            log_path = REMOTE_LOG_ROOT / self.phase / f"{job_id.replace('/', '__')}.remote_gpu{gpu}.log"
            if self.phase == "quantity":
                command = quantity_command(str(job["task"]), int(job["quantity"]), output, gpu)
            else:
                command = threshold_command(str(job["task"]), str(job["threshold"]), int(job["fold"]),
                                            Path(str(job["synthetic"])), output, gpu)
            print(f"START remote_gpu={gpu} {job_id}", flush=True)
            code = run_process(command, log_path, gpu)
            complete = self.complete(job)
            local_running = local_job_status(self.local_state, job_id) == "running"
            with self.lock:
                self.claimed.discard(job_id)
                if complete:
                    job.update(status="completed", finished_at=time.time(), exit_code=code, gpu=gpu)
                elif local_running:
                    # The local scheduler owns it; its output lock may have
                    # rejected this attempt.  Reconsider it after a delay.
                    job.update(status="waiting_local", gpu=gpu)
                    self.next_try[job_id] = time.time() + self.poll_seconds
                elif int(job.get("retries", 0)) < self.max_retries:
                    job["retries"] = int(job.get("retries", 0)) + 1
                    job.update(status="retry_pending", exit_code=code, gpu=gpu)
                    self.next_try[job_id] = time.time() + self.poll_seconds
                else:
                    job.update(status="failed", exit_code=code, finished_at=time.time(), gpu=gpu)
                self.save()
            print(f"{'DONE' if complete else 'FAILED'} remote_gpu={gpu} {job_id} exit={code}", flush=True)

    def run(self) -> int:
        self.save()
        threads = [threading.Thread(target=self.worker, args=(gpu,), daemon=False) for gpu in self.gpus]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.save()
        return 0 if all(self.complete(job) for job in self.jobs.values()) else 1


def quantity_idle() -> bool:
    state = read_json(QUANTITY_STATE, {})
    if not isinstance(state, dict):
        return False
    counts = state.get("counts", {})
    return sum(int(counts.get(key, 0)) for key in ("running", "pending", "retry_pending")) == 0


def teachers_ready() -> bool:
    return all(score_complete(THRESHOLD_OUTPUT / "teachers" / task / "scores") for task in TEACHER_FOLDS)


def ensure_teachers(gpus: list[int], max_retries: int) -> None:
    data = []
    for task, fold in TEACHER_FOLDS.items():
        output = THRESHOLD_OUTPUT / "teachers" / task
        data.append((task, output, fold))
    for index, (task, output, _fold) in enumerate(data):
        if score_complete(output / "scores"):
            continue
        for attempt in range(max_retries + 1):
            if score_complete(output / "scores"):
                break
            # Let the local threshold queue finish a teacher it already owns.
            local = read_json(THRESHOLD_STATE, {})
            local_teacher = local.get("teachers", {}).get(task, {}) if isinstance(local, dict) else {}
            if isinstance(local_teacher, dict) and local_teacher.get("status") == "running":
                time.sleep(30)
                continue
            teacher_log = REMOTE_LOG_ROOT / "threshold" / f"teacher__{task}.remote_gpu{gpus[index % len(gpus)]}.log"
            code = 0
            teacher_model = output / f"fold_{TEACHER_FOLDS[task]}" / "training" / "model"
            teacher_result = output / f"fold_{TEACHER_FOLDS[task]}" / "fold_result.json"
            if not (teacher_result.is_file() and teacher_model.is_dir()):
                code = run_process(teacher_command(task, output, gpus[index % len(gpus)]), teacher_log,
                                   gpus[index % len(gpus)])
            if code == 0 and not (teacher_result.is_file() and teacher_model.is_dir()):
                code = 1
            if code == 0 and not score_complete(output / "scores"):
                score_log = REMOTE_LOG_ROOT / "threshold" / f"score__{task}.remote_gpu{gpus[index % len(gpus)]}.log"
                code = run_process(score_command(task, output), score_log, gpus[index % len(gpus)])
            if code == 0 and score_complete(output / "scores"):
                break
            if attempt < max_retries:
                time.sleep(30)
        if not score_complete(output / "scores"):
            raise RuntimeError(f"teacher/scoring is incomplete: {task}")


def wait_for_quantity_and_teachers(gpus: list[int], max_retries: int, poll_seconds: int) -> None:
    while not quantity_idle():
        print("waiting for quantity queues", flush=True)
        time.sleep(poll_seconds)
    ensure_teachers(gpus, max_retries)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("quantity", "threshold", "all"), default="all")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    gpus = [int(value.strip()) for value in args.gpus.split(",") if value.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise SystemExit("--gpus must contain unique GPU ids")
    if not PYTHON.is_file() or not MODEL_PATH.is_dir():
        raise SystemExit("HyenaDNA environment or model is missing")
    if args.dry_run:
        print(json.dumps({"phase": args.phase, "gpus": gpus,
                          "quantity_jobs": len(quantity_missing_from_report()),
                          "threshold_jobs": sum(len(folds) for values in MISSING_THRESHOLD.values() for folds in values.values())},
                         ensure_ascii=False, indent=2))
        return 0

    def interrupt(_signum, _frame):
        # The process is detached on the 4-GPU server; stop only its workers.
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    if args.phase in ("quantity", "all"):
        result = SharedQueue("quantity", gpus, args.max_retries, args.poll_seconds).run()
        if result and args.phase == "quantity":
            return result
    if args.phase in ("threshold", "all"):
        wait_for_quantity_and_teachers(gpus, args.max_retries, args.poll_seconds)
        return SharedQueue("threshold", gpus, args.max_retries, args.poll_seconds).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
