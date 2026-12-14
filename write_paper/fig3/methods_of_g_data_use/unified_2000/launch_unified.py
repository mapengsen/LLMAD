#!/usr/bin/env python3
"""Queue for the unified Fig. 4a-d runs with DNABERT-2 and GROVER (2,000 sequences, folds 1/2/5/7/10).

Jobs, in this order:
  0. one check run: GROVER t0.5 on enhancers fold 1, to compare with the stored Fig. 4a,b confidence filtering run
  1. DNABERT-2, the nine Fig. 4a,b arms (joint training and eight strategies; confidence filtering = t0.5)
  2. DNABERT-2, the other eight thresholds of Fig. 4d
  3. GROVER, the other eight thresholds of Fig. 4d (joint training and t0.5 already exist:
     outputs/grover_joint_w1p0_paired_baseline_20261114 and outputs/grover_synthetic_usage_seed42)
Workers on several hosts share the queue through claim files (O_EXCL) in <output>/claims.

    worker --gpus 0,1,2 --slots-per-gpu 2 [--reclaim-dead] [--retry-failed]
    status
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "outputs" / "unified_2000_20261115"
PYTHON = "/opt/conda/envs/visualdna/bin/python"
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
FOLDS = (1, 2, 5, 7, 10)
AB_ARMS = ("joint", "t0.5", "confidence_weight", "weighted_joint_w0p2", "weighted_joint_w0p5", "curriculum_mixing",
           "synthetic_to_real", "real_to_synthetic_to_real", "representation_pretrain")
OTHER_THRESHOLDS = tuple(f"t0.{i}" for i in (1, 2, 3, 4, 6, 7, 8, 9))
COMMON = ["--seed", "42", "--max-epochs", "1000", "--patience", "5", "--num-workers", "2"]
HOST = socket.gethostname()


def job(model, arm, task, fold):
    out = OUTPUT / model / arm / task / f"fold_{fold}"
    return {"id": f"{model}__{arm}__{task}__fold_{fold}", "model": model, "arm": arm, "task": task, "out": out,
            "cmd": [PYTHON, str(HERE / "run_unified.py"), "--model", model, "--arm", arm, "--task", task,
                    "--fold", str(fold), "--output-dir", str(out), *COMMON]}


def jobs():
    result = [job("grover", "t0.5", "enhancers", 1)]
    result += [job("dnabert2", arm, task, fold) for fold in FOLDS for task in TASKS for arm in AB_ARMS]
    result += [job(model, arm, task, fold) for model in ("dnabert2", "grover")
               for fold in FOLDS for task in TASKS for arm in OTHER_THRESHOLDS]
    return result


def done(item):
    return (item["out"] / "run_result.json").exists()


def marker(item, suffix):
    return OUTPUT / "claims" / f"{item['id']}.{suffix}"


def untrainable(item):
    if not item["arm"].startswith("t0."):
        return None
    info = json.loads((OUTPUT / "teacher_scores" / item["model"] / f"{item['task']}.json").read_text())
    kept = info["thresholds"][item["arm"]]
    return None if kept["usable"] else f"{kept['rows']} sequences kept, label 0: {kept['label_0']}, label 1: {kept['label_1']}"


def status():
    counts = {"total": 0, "done": 0, "running": 0, "failed": 0, "untrainable": 0, "pending": 0}
    failed = []
    for item in jobs():
        counts["total"] += 1
        if done(item):
            counts["done"] += 1
        elif marker(item, "failed").exists():
            counts["failed"] += 1
            failed.append(item["id"])
        elif marker(item, "untrainable").exists():
            counts["untrainable"] += 1
        elif marker(item, "claim").exists():
            counts["running"] += 1
        else:
            counts["pending"] += 1
    return {**counts, "failed_jobs": failed}


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("worker")
    run.add_argument("--gpus", required=True)
    run.add_argument("--slots-per-gpu", type=int, default=2)
    run.add_argument("--reclaim-dead", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.mode == "status":
        print(json.dumps(status(), indent=2))
        return 0
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "claims").mkdir(parents=True, exist_ok=True)
    if args.reclaim_dead:
        for path in (OUTPUT / "claims").glob("*.claim"):
            owner = json.loads(path.read_text() or "{}")
            if owner.get("host") == HOST and not Path(f"/proc/{owner.get('pid')}").exists():
                path.unlink()
    if args.retry_failed:
        for path in (OUTPUT / "claims").glob("*.failed"):
            path.unlink()
    lock = threading.Lock()

    def log(message):
        with lock, (OUTPUT / "queue_launcher.log").open("a") as handle:
            handle.write(f"{time.strftime('%F %T')} {message}\n")

    def take():
        with lock:
            for item in jobs():
                if done(item) or marker(item, "failed").exists() or marker(item, "untrainable").exists():
                    continue
                reason = untrainable(item)
                if reason:
                    marker(item, "untrainable").write_text(json.dumps({"reason": reason}) + "\n")
                    continue
                try:
                    descriptor = os.open(marker(item, "claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    continue
                with os.fdopen(descriptor, "w") as handle:
                    handle.write(json.dumps({"host": HOST, "pid": os.getpid(), "time": time.time()}))
                return item
        return None

    def worker(gpu):
        while True:
            item = take()
            if item is None:
                return
            log(f"START {HOST} gpu={gpu} {item['id']}")
            with (OUTPUT / "logs" / f"{item['id']}.{HOST}.gpu{gpu}.log").open("a") as handle:
                code = subprocess.call(item["cmd"] + ["--gpu-id", str(gpu)], stdout=handle, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false"))
            if code == 0 and done(item):
                marker(item, "claim").unlink(missing_ok=True)
                log(f"DONE {HOST} gpu={gpu} {item['id']}")
            else:
                marker(item, "claim").replace(marker(item, "failed"))
                log(f"FAILED {HOST} gpu={gpu} {item['id']} exit={code}")

    threads = [threading.Thread(target=worker, args=(int(gpu),)) for _ in range(args.slots_per_gpu)
               for gpu in args.gpus.split(",")]
    for thread in threads:
        thread.start()
        time.sleep(3)
    for thread in threads:
        thread.join()
    log(f"worker finished on {HOST}: {json.dumps(status())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
