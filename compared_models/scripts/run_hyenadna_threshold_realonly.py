#!/usr/bin/env python3
"""HyenaDNA threshold experiment with teachers trained on real data only.

Repeats outputs/threshold_20261012_hyenadna_resume for H2AFZ, H3K4me1 and
splice_sites_donors.  The only intended difference is the teacher training
set: the earlier rebuilt teachers were trained on 27,000 real rows plus the
1,000 generated candidates they later scored; here the teacher sees the
27,000 real rows only.  Model, folds, seed, learning rate, batch size,
precision, candidate file and filtering rule are unchanged.

Several worker processes on hosts that share this file system can run at the
same time.  A job is taken by creating its claim file with O_EXCL.

    worker    --gpus 0,1,2,3 --slots-per-gpu 2 [--reclaim-dead] [--retry-failed]
    status
    aggregate
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import socket
import statistics
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/opt/conda/envs/visualdna/bin/python")
MODEL_PATH = ROOT / "compared_models/models/hyena-dna/weights/hyenadna-large-1m-seqlen-hf"
DATA_ROOT = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（1000）"
OLD = ROOT / "outputs/threshold_20261012_hyenadna_resume"
OUT = ROOT / "outputs/threshold_20261114_hyenadna_realonly_teacher"
REPORT = ROOT / "completed_training_results_20261012.md"
TEACHER_FOLDS = {"H2AFZ": 3, "H3K4me1": 8, "splice_sites_donors": 3}
THRESHOLDS = tuple(f"t0.{i}" for i in range(1, 10))
CONDITIONS = ("all",) + THRESHOLDS
FOLDS = (1, 2, 6, 9)
ALL_TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
HOST = socket.gethostname()
COMMON = ["--batch-size", "64", "--learning-rate", "5e-4", "--epochs", "10000",
          "--early-stopping-patience", "5", "--precision", "bf16", "--model-path", str(MODEL_PATH),
          "--runtime", "local"]


def base_command(task: str, fold: int, output: Path, gpu: int) -> list[str]:
    return [str(PYTHON), str(ROOT / "compared_models/scripts/run_downstream.py"),
            "--model", "hyenadna", "--dataset", task, "--num-folds", "10", "--folds", str(fold),
            "--data-root", str(DATA_ROOT), "--output-root", str(output), "--gpu-ids", str(gpu), *COMMON]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def synthetic_path(task: str, condition: str) -> Path:
    if condition == "all":
        return DATA_ROOT / task / "synthetic_train.csv"
    return OUT / "teachers" / task / "scores" / condition / "synthetic_train.csv"


def teacher_done(task: str) -> bool:
    return (OUT / "teachers" / task / "scores" / "score_manifest.json").is_file()


def downstream_result(task: str, condition: str, fold: int) -> Path:
    return OUT / "downstream" / task / condition / f"fold_{fold}" / f"fold_{fold}" / "fold_result.json"


def untrainable(task: str, condition: str) -> str | None:
    """A filtered set that is empty or has one class cannot be used (same handling as the earlier run)."""
    labels = [row["label"] for row in read_rows(synthetic_path(task, condition))]
    if not labels:
        return "no sequence kept"
    if len(set(labels)) < 2:
        return f"{len(labels)} sequences kept, all label {labels[0]}"
    return None


def jobs() -> list[dict]:
    result = [{"id": f"teacher__{task}", "kind": "teacher", "task": task} for task in TEACHER_FOLDS]
    for condition in CONDITIONS:
        for task in TEACHER_FOLDS:
            for fold in FOLDS:
                result.append({"id": f"{task}__{condition}__fold_{fold}", "kind": "downstream",
                               "task": task, "condition": condition, "fold": fold})
    return result


def job_done(job: dict) -> bool:
    if job["kind"] == "teacher":
        return teacher_done(job["task"])
    return downstream_result(job["task"], job["condition"], job["fold"]).is_file()


def claim_path(job: dict) -> Path:
    return OUT / "claims" / f"{job['id']}.claim"


def failed_path(job: dict) -> Path:
    return OUT / "claims" / f"{job['id']}.failed"


def skipped_path(job: dict) -> Path:
    return OUT / "claims" / f"{job['id']}.untrainable"


def try_claim(job: dict, gpu: int) -> bool:
    path = claim_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"host": HOST, "pid": os.getpid(), "gpu": gpu, "time": time.time()}, stream)
    return True


def run_logged(command: list[str], log: Path, gpu: int) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONUNBUFFERED": "1",
                   "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": str(gpu)}
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"command": command, "gpu": gpu, "host": HOST, "started_at": time.time()},
                                ensure_ascii=False) + "\n")
        stream.flush()
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=environment).returncode


def execute(job: dict, gpu: int) -> int:
    log = OUT / "logs" / f"{job['id']}.{HOST}.gpu{gpu}.log"
    task = job["task"]
    if job["kind"] == "teacher":
        fold = TEACHER_FOLDS[task]
        output = OUT / "teachers" / task
        if not ((output / f"fold_{fold}" / "fold_result.json").is_file()
                and (output / f"fold_{fold}" / "training" / "model").is_dir()):
            code = run_logged(base_command(task, fold, output, gpu), log, gpu)   # no --synthetic-file: real rows only
            if code:
                return code
        audit = json.loads((output / f"fold_{fold}" / "fold_result.json").read_text())
        if audit["synthetic_rows"] != 0 or audit["real_train_rows"] != audit["train_rows"]:
            raise RuntimeError(f"teacher training set is not real-only: {task}")
        return run_logged([str(PYTHON), str(ROOT / "compared_models/scripts/score_hyenadna_teacher.py"),
                           "--teacher-output", str(output), "--fold", str(fold),
                           "--synthetic-file", str(DATA_ROOT / task / "synthetic_train.csv"),
                           "--output-dir", str(output / "scores"), "--batch-size", "64"], log, gpu)
    output = OUT / "downstream" / task / job["condition"] / f"fold_{job['fold']}"
    command = base_command(task, job["fold"], output, gpu) + ["--synthetic-file", str(synthetic_path(task, job["condition"]))]
    return run_logged(command, log, gpu)


def next_job(gpu: int, lock: threading.Lock) -> tuple[dict | None, bool]:
    """Return (job, waiting).  waiting is True when work remains that cannot start yet."""
    waiting = False
    with lock:
        for job in jobs():
            if job_done(job) or failed_path(job).exists() or skipped_path(job).exists():
                continue
            if claim_path(job).exists():
                waiting = True          # another worker is on it; a later job may depend on it
                continue
            if job["kind"] == "downstream" and job["condition"] != "all":
                if not teacher_done(job["task"]):
                    # a failed teacher must not keep the workers waiting for ever
                    waiting = waiting or not failed_path({"id": f"teacher__{job['task']}"}).exists()
                    continue
                reason = untrainable(job["task"], job["condition"])
                if reason:
                    skipped_path(job).parent.mkdir(parents=True, exist_ok=True)
                    skipped_path(job).write_text(json.dumps({"reason": reason}) + "\n")
                    continue
            if try_claim(job, gpu):
                return job, False
    return None, waiting


def worker(gpu: int, slot: int, lock: threading.Lock) -> None:
    while True:
        job, waiting = next_job(gpu, lock)
        if job is None:
            if not waiting:
                return
            time.sleep(30)
            continue
        print(f"START {HOST} gpu={gpu} slot={slot} {job['id']}", flush=True)
        try:
            code = execute(job, gpu)
        except Exception as error:  # noqa: BLE001 - recorded and reported, the queue continues
            print(f"ERROR {job['id']}: {error}", flush=True)
            code = 99
        if code == 0 and job_done(job):
            claim_path(job).unlink(missing_ok=True)
            print(f"DONE {HOST} gpu={gpu} {job['id']}", flush=True)
        else:
            claim_path(job).replace(failed_path(job))
            print(f"FAILED {HOST} gpu={gpu} {job['id']} exit={code}", flush=True)


def reclaim(retry_failed: bool) -> None:
    for path in (OUT / "claims").glob("*.claim"):
        try:
            owner = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if owner.get("host") == HOST and not Path(f"/proc/{owner.get('pid')}").exists():
            print(f"reclaim {path.name}", flush=True)
            path.unlink()
    if retry_failed:
        for path in (OUT / "claims").glob("*.failed"):
            print(f"retry {path.name}", flush=True)
            path.unlink()


def status() -> dict:
    counts = {"done": 0, "running": 0, "failed": 0, "untrainable": 0, "pending": 0}
    running, failed = [], []
    for job in jobs():
        if job_done(job):
            counts["done"] += 1
        elif failed_path(job).exists():
            counts["failed"] += 1
            failed.append(job["id"])
        elif skipped_path(job).exists():
            counts["untrainable"] += 1
        elif claim_path(job).exists():
            counts["running"] += 1
            running.append(job["id"])
        else:
            counts["pending"] += 1
    return {"total": len(jobs()), **counts, "running_jobs": running, "failed_jobs": failed}


def old_report_means() -> dict[tuple[str, str], tuple[float, list[float]]]:
    """Mean and fold values of the earlier HyenaDNA threshold runs (report section 5)."""
    result = {}
    for line in REPORT.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 6 and cells[1] == "hyenadna" and (cells[3] == "all" or cells[3].startswith("t0.")):
            match = re.match(r"([\d.]+) ±", cells[6])
            if match:
                folds = [float(value) for value in re.findall(r"\d=([\d.]+)", cells[5])]
                result[(cells[2], cells[3])] = (float(match.group(1)), folds)
    return result


def aggregate() -> None:
    old = old_report_means()
    rows, new = [], {}
    for task in TEACHER_FOLDS:
        new_manifest_path = OUT / "teachers" / task / "scores" / "score_manifest.json"
        kept_new = json.loads(new_manifest_path.read_text())["retained_rows"] if new_manifest_path.is_file() else {}
        kept_old = json.loads((OLD / "teachers" / task / "scores" / "score_manifest.json").read_text())["retained_rows"]
        for condition in CONDITIONS:
            values = {}
            for fold in FOLDS:
                path = downstream_result(task, condition, fold)
                if path.is_file():
                    values[fold] = json.loads(path.read_text())["test"]["mcc"]
            mean = statistics.mean(values.values()) if values else None
            new[(task, condition)] = (mean, values)
            rows.append({"task": task, "condition": condition,
                         "kept_new_teacher": kept_new.get(condition), "kept_old_rebuilt_teacher": kept_old.get(condition),
                         "folds_done": len(values),
                         **{f"fold_{fold}": values.get(fold) for fold in FOLDS},
                         "mean_mcc": mean,
                         "sd_mcc": statistics.stdev(values.values()) if len(values) > 1 else None,
                         "old_mean_mcc": old.get((task, condition), (None,))[0]})
    for row in rows:
        reference = new[(row["task"], "all")][0]
        old_reference = old.get((row["task"], "all"), (None,))[0]
        row["delta_vs_new_all"] = None if row["mean_mcc"] is None or reference is None else row["mean_mcc"] - reference
        row["old_delta_vs_old_all"] = (None if row["old_mean_mcc"] is None or old_reference is None
                                       else row["old_mean_mcc"] - old_reference)
    target = OUT / "summary_per_task.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Model-level means.  enhancers and promoter_all keep the earlier runs (teachers not retrained).
    def delta(task: str, condition: str, source: str) -> float | None:
        if task in TEACHER_FOLDS and source == "new":
            value, reference = new[(task, condition)][0], new[(task, "all")][0]
            complete = len(new[(task, condition)][1]) == len(FOLDS) and len(new[(task, "all")][1]) == len(FOLDS)
            return value - reference if complete else None
        value, reference = old.get((task, condition), (None,))[0], old.get((task, "all"), (None,))[0]
        return None if value is None or reference is None else value - reference

    summary = []
    for condition in THRESHOLDS:
        entry = {"condition": condition}
        for source in ("new", "old"):
            deltas = {task: delta(task, condition, source) for task in ALL_TASKS}
            for label, tasks in (("five_tasks", ALL_TASKS), ("without_splice_donor", ALL_TASKS[:4])):
                available = [deltas[task] for task in tasks if deltas[task] is not None]
                entry[f"{source}_{label}_mean_delta"] = statistics.mean(available) if available else None
                entry[f"{source}_{label}_n_tasks"] = len(available)
            if source == "new":
                entry.update({f"new_delta_{task}": deltas[task] for task in ALL_TASKS})
        summary.append(entry)
    target = OUT / "summary_model_means.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(status(), ensure_ascii=False))
    print(f"wrote {OUT / 'summary_per_task.csv'} and {target}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("worker")
    run.add_argument("--gpus", required=True)
    run.add_argument("--slots-per-gpu", type=int, default=1)
    run.add_argument("--reclaim-dead", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    sub.add_parser("status")
    sub.add_parser("aggregate")
    args = parser.parse_args()
    if args.mode == "status":
        print(json.dumps(status(), ensure_ascii=False, indent=2))
        return 0
    if args.mode == "aggregate":
        aggregate()
        return 0
    if not MODEL_PATH.is_dir() or not DATA_ROOT.is_dir() or not PYTHON.is_file():
        raise SystemExit("HyenaDNA weights, n=1000 data or the Python environment is missing")
    (OUT / "claims").mkdir(parents=True, exist_ok=True)
    reclaim(args.retry_failed) if (args.reclaim_dead or args.retry_failed) else None
    manifest = {"teacher_training_data": "27,000 real rows of the teacher fold, no generated rows",
                "teacher_folds": TEACHER_FOLDS, "conditions": CONDITIONS, "downstream_folds": FOLDS,
                "settings": COMMON, "candidates": "data/NT_real_plus_synthetic_kfold_dnabert2（1000）/<task>/synthetic_train.csv",
                "rule": "keep iff opposite-label probability < threshold; a filtered set that is empty or has one class is not trained",
                "earlier_run": str(OLD.relative_to(ROOT))}
    (OUT / "queue_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    lock = threading.Lock()
    threads = [threading.Thread(target=worker, args=(gpu, slot, lock)) for slot in range(args.slots_per_gpu) for gpu in gpus]
    for thread in threads:
        thread.start()
        time.sleep(2)
    for thread in threads:
        thread.join()
    print(json.dumps({"event": "worker_finished", "host": HOST, **status()}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
