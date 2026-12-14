#!/usr/bin/env python3
"""HyenaDNA threshold experiment for the unified Fig. 4d setting (2026-11-15).

2,000 generated sequences per task, five tasks, downstream folds 1/2/5/7/10, conditions "all" and
thresholds 0.1-0.9.  Queue, commands, model and settings are those of
run_hyenadna_threshold_realonly.py (hyenadna-large-1m, lr 5e-4, batch 64, BF16, seed 42, patience 5).

Teachers are trained on the 27,000 real rows of one fold, with no generated rows.  H2AFZ (fold 3),
H3K4me1 (fold 8) and splice donor (fold 3) reuse the real-only teachers trained on 2026-11-14 (the real
files of the n=1000 and n=2000 data folders are byte-identical); enhancers and promoter_all are trained
here on fold 3.  Every teacher then scores the 2,000 candidates of its task.

    worker    --gpus 0,1,2,3 --slots-per-gpu 2 [--reclaim-dead] [--retry-failed]
    status
    aggregate
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hyenadna_threshold_realonly as base  # noqa: E402

ROOT = base.ROOT
EARLIER_TEACHERS = ROOT / "outputs/threshold_20261114_hyenadna_realonly_teacher/teachers"
base.DATA_ROOT = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（2000）"
base.OUT = ROOT / "outputs/threshold_20261115_hyenadna_2000_cv5"
base.TEACHER_FOLDS = {"enhancers": 3, "promoter_all": 3, "H2AFZ": 3, "H3K4me1": 8, "splice_sites_donors": 3}
base.FOLDS = (1, 2, 5, 7, 10)
OUT, TASKS, FOLDS = base.OUT, tuple(base.TEACHER_FOLDS), base.FOLDS

_run_logged = base.run_logged


def run_logged(command, log, gpu):
    if any(str(part).endswith("score_hyenadna_teacher.py") for part in command):
        command = [*command, "--expected-rows", "2000"]
    return _run_logged(command, log, gpu)


base.run_logged = run_logged


def link_earlier_teachers() -> None:
    for task in ("H2AFZ", "H3K4me1", "splice_sites_donors"):
        fold = base.TEACHER_FOLDS[task]
        source = EARLIER_TEACHERS / task / f"fold_{fold}"
        audit = json.loads((source / "fold_result.json").read_text())
        if audit["synthetic_rows"] != 0 or audit["real_train_rows"] != audit["train_rows"]:
            raise SystemExit(f"earlier teacher is not real-only: {task}")
        target = OUT / "teachers" / task / f"fold_{fold}"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                target.symlink_to(source)
            except FileExistsError:
                pass


def aggregate() -> None:
    rows, means = [], {}
    for task in TASKS:
        manifest = OUT / "teachers" / task / "scores" / "score_manifest.json"
        kept = json.loads(manifest.read_text())["retained_rows"] if manifest.is_file() else {}
        for condition in base.CONDITIONS:
            values = {}
            for fold in FOLDS:
                path = base.downstream_result(task, condition, fold)
                if path.is_file():
                    values[fold] = json.loads(path.read_text())["test"]["mcc"]
            means[(task, condition)] = values
            rows.append({"task": task, "condition": condition, "kept": kept.get(condition), "folds_done": len(values),
                         **{f"fold_{fold}": values.get(fold) for fold in FOLDS},
                         "mean_mcc": statistics.mean(values.values()) if values else None,
                         "sd_mcc": statistics.stdev(values.values()) if len(values) > 1 else None})
    for row in rows:
        reference = means[(row["task"], "all")]
        own = means[(row["task"], row["condition"])]
        shared = [fold for fold in FOLDS if fold in own and fold in reference]
        row["paired_delta_vs_all"] = statistics.mean(own[f] - reference[f] for f in shared) if shared else None
        row["paired_folds"] = len(shared)
        row["folds_positive"] = sum(own[f] > reference[f] for f in shared)
    with (OUT / "summary_per_task.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for condition in base.THRESHOLDS:
        deltas = {row["task"]: row["paired_delta_vs_all"] for row in rows
                  if row["condition"] == condition and row["paired_folds"] == len(FOLDS)}
        entry = {"condition": condition, **{f"delta_{task}": deltas.get(task) for task in TASKS}}
        for label, tasks in (("five_tasks", TASKS), ("without_splice_donor", TASKS[:4])):
            available = [deltas[task] for task in tasks if task in deltas]
            entry[f"{label}_mean_delta"] = statistics.mean(available) if len(available) == len(tasks) else None
        summary.append(entry)
    with (OUT / "summary_model_means.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(base.status(), ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("worker")
    run.add_argument("--gpus", required=True)
    run.add_argument("--slots-per-gpu", type=int, default=2)
    run.add_argument("--reclaim-dead", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    sub.add_parser("status")
    sub.add_parser("aggregate")
    args = parser.parse_args()
    if args.mode == "status":
        print(json.dumps(base.status(), ensure_ascii=False, indent=2))
        return 0
    if args.mode == "aggregate":
        aggregate()
        return 0
    (OUT / "claims").mkdir(parents=True, exist_ok=True)
    link_earlier_teachers()
    if args.reclaim_dead or args.retry_failed:
        base.reclaim(args.retry_failed)
    (OUT / "queue_manifest.json").write_text(json.dumps({
        "teacher_training_data": "27,000 real rows of the teacher fold, no generated rows",
        "teacher_folds": base.TEACHER_FOLDS, "teachers_reused_from_20261114": ["H2AFZ", "H3K4me1", "splice_sites_donors"],
        "conditions": base.CONDITIONS, "downstream_folds": FOLDS, "settings": base.COMMON,
        "candidates": "data/NT_real_plus_synthetic_kfold_dnabert2（2000）/<task>/synthetic_train.csv",
        "rule": "keep iff opposite-label probability < threshold; a filtered set that is empty or has one class is not trained",
    }, ensure_ascii=False, indent=2) + "\n")
    lock = threading.Lock()
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    threads = [threading.Thread(target=base.worker, args=(gpu, slot, lock))
               for slot in range(args.slots_per_gpu) for gpu in gpus]
    for thread in threads:
        thread.start()
        time.sleep(2)
    for thread in threads:
        thread.join()
    print(json.dumps({"event": "worker_finished", "host": base.HOST, **base.status()}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
