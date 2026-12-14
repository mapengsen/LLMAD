#!/usr/bin/env python3
"""Version 1: two independent eight-worker single-GPU queues over fixed CV10 folds.

Each queue uses GPUs 0-7 without checking the other queue or GPU utilization.
Only result files are resumable; no training checkpoint is written. Backend
containers provide separate compatible PyTorch and AlphaGenome environments.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import statistics
import subprocess
import sys
import threading
import time

from run_comparison_100_cv4 import ROOT, digest, write_json

DEFAULT_OUTPUT = ROOT / "outputs/fixed_cv10_fourfold_grid_20260913"
TORCH_IMAGE = "<PYTORCH_IMAGE>"
ALPHA_IMAGE = "<ALPHAGENOME_IMAGE>"
SCRIPTS = ROOT / "compared_models/scripts"


def container_command(name, backend, script, arguments, gpu=None):
    alpha = backend == "alphagenome"
    executable = ROOT / (".venv_alphagenome_ppu/bin/python" if alpha else ".venv_ntv2_ppu/bin/python")
    image = ALPHA_IMAGE if alpha else TORCH_IMAGE
    command = ["nerdctl", "--namespace", "k8s.io", "run", "--rm", "--name", name,
               "--pull=never", "--privileged", "--net", "host", "--ipc", "host",
               "--volume", f"{ROOT}:{ROOT}:rw", "--volume", "/tmp:/tmp:rw", "--workdir", str(ROOT)]
    environment = dict(CUDA_VISIBLE_DEVICES=str(gpu) if gpu is not None else "",
        OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
        PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="42",
        TOKENIZERS_PARALLELISM="false", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1", USE_TF="0", WANDB_DISABLED="true",
        XLA_PYTHON_CLIENT_PREALLOCATE="false", TF_CPP_MIN_LOG_LEVEL="2",
        NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="lo")
    for key, value in environment.items():
        command.extend(["--env", f"{key}={value}"])
    # All paths and job IDs are positional shell arguments, never interpolated code.
    boot = 'set -e; '
    if not alpha:
        boot += 'if [ -f /usr/local/PPU_SDK/envsetup.sh ]; then source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null 2>&1; fi; '
    boot += 'exec "$@"'
    return command + [image, "bash", "-c", boot, "fixed-cv10", str(executable), "-u", str(script), *arguments]


def validate_result(path, manifest_sha, job):
    try:
        result = json.loads(path.read_text())
        if result.get("experiment_sha256") != manifest_sha or result.get("job") != job:
            return None
        if result.get("checkpoint_saved") is not False:
            return None
        for split in ("validation", "test"):
            for metric in ("mcc", "accuracy", "loss"):
                if not math.isfinite(float(result[split][metric])):
                    return None
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return None


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def aggregate(output, config):
    """Select hyperparameters using validation only; explicitly mark partial grids."""
    with (output / ".aggregate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_sha = digest(output / "experiment.json")
        groups = defaultdict(list)
        for job in config["jobs"]:
            groups[(job["model"], job["method"], job["task"], job["hp_id"])].append(job)
        rows = []
        for (model, method, task, hp_id), jobs in groups.items():
            results = [r for job in jobs if (r := validate_result(output / "runs" / job["id"] / "result.json", manifest_sha, job))]
            row = dict(model=model, method=method, task=task, hp_id=hp_id,
                learning_rate=jobs[0]["learning_rate"], batch_size=jobs[0]["batch_size"],
                total_folds=10, selected_folds="1,2,6,9", expected_folds=len(jobs), completed_folds=len(results),
                status="completed" if len(results) == len(jobs) == 4 else "incomplete", smoke=config["smoke"])
            for split in ("validation", "test"):
                for metric in ("mcc", "accuracy", "loss"):
                    values = [float(r[split][metric]) for r in results]
                    std = statistics.stdev(values) if len(values) > 1 else None
                    row[f"{split}_{metric}_mean"] = statistics.mean(values) if values else None
                    row[f"{split}_{metric}_std"] = std
                    row[f"{split}_{metric}_sem"] = std / math.sqrt(len(values)) if std is not None else None
            rows.append(row)
        best_rows = []
        keys = sorted({(r["model"], r["method"], r["task"]) for r in rows})
        for model, method, task in keys:
            candidates = [r for r in rows if (r["model"], r["method"], r["task"]) == (model, method, task)]
            complete = [r for r in candidates if r["status"] == "completed"]
            best = max(complete, key=lambda r: r["validation_mcc_mean"]) if complete else None
            best_rows.append(dict(model=model, method=method, task=task,
                status="completed" if len(complete) == 4 else "incomplete",
                completed_hyperparameters=len(complete), expected_hyperparameters=4,
                selection_metric="mean_validation_mcc_over_four_selected_folds",
                provisional=len(complete) != 4,
                hp_id=best["hp_id"] if best else None,
                learning_rate=best["learning_rate"] if best else None,
                batch_size=best["batch_size"] if best else None,
                validation_mcc_mean=best["validation_mcc_mean"] if best else None,
                test_mcc_mean=best["test_mcc_mean"] if best else None,
                test_mcc_sem=best["test_mcc_sem"] if best else None))
        write_json(output / "grid_results.json", rows)
        write_json(output / "best_results.json", best_rows)
        write_csv(output / "grid_results.csv", rows)
        write_csv(output / "best_results.csv", best_rows)


def ensure_prepared(output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = output / "experiment.json"
        if not manifest.exists():
            args = ["--output-root", str(output)] + (["--smoke"] if smoke else [])
            command = container_command(f"fixedcv10-prepare-{os.getpid()}", "torch",
                SCRIPTS / "prepare_fixed_cv10_grid.py", args)
            subprocess.run(command, check=True)
        config = json.loads(manifest.read_text())
        if bool(config["smoke"]) != smoke:
            raise ValueError("Smoke and formal runs must have different output directories")
        for path, expected in config.get("code_sha256", {}).items():
            if digest(path) != expected:
                raise ValueError(f"Code changed since preparation: {path}; use a new experiment directory")
        return config


def run_queue(output, config, queue_id, gpus, command_builder=None):
    """No cross-queue GPU locks, memory polling, or waits for the other queue."""
    pending = queue.Queue()
    manifest_sha = digest(output / "experiment.json")
    jobs = [job for job in config["jobs"] if job["queue_id"] == queue_id]
    states, active = {}, {}
    state_lock = threading.RLock()
    stop = threading.Event()
    for job in jobs:
        completed = validate_result(output / "runs" / job["id"] / "result.json", manifest_sha, job) is not None
        states[job["id"]] = dict(status="completed" if completed else "pending")
        if not completed:
            pending.put(job)

    def save():
        write_json(output / f"queue_{queue_id}_status.json", dict(queue_id=queue_id,
            updated_at=time.time(), pid=os.getpid(), gpus=gpus,
            counts=dict(Counter(s["status"] for s in states.values())), jobs=states,
            single_gpu_per_job=True, gradient_accumulation_steps=1,
            independent_of_other_queue=True))

    def interrupted(signum, frame):
        stop.set()
        with state_lock:
            running = list(active.values())
        for process, container in running:
            if container is not None:
                subprocess.run(["nerdctl", "--namespace", "k8s.io", "kill", container],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, interrupted)
    save()

    aggregation_stop = threading.Event()

    def refresh_summaries():
        while not aggregation_stop.wait(30):
            try:
                aggregate(output, config)
            except Exception as error:
                print(f"Summary refresh failed: {type(error).__name__}: {error}", flush=True)

    summary_thread = threading.Thread(target=refresh_summaries, daemon=True)
    summary_thread.start()

    def worker(gpu):
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            log_path = output / "logs" / f"queue_{queue_id}" / (job["id"].replace("/", "__") + ".log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            container = f"fixedcv10-q{queue_id}-g{gpu}-{os.getpid()}-{hashlib.sha256(job['id'].encode()).hexdigest()[:10]}"
            trainer = "train_fixed_cv10_alphagenome.py" if job["model"] == "alphagenome" else "train_fixed_cv10_torch.py"
            command = container_command(container, job["model"], SCRIPTS / trainer,
                ["--manifest", str(output / "experiment.json"), "--job-id", job["id"]], gpu)
            if command_builder is not None:
                command, container = command_builder(job, gpu), None
            with state_lock:
                states[job["id"]] = dict(status="running", gpu=gpu, started_at=time.time(),
                    log=str(log_path), container=container)
                save()
            print(f"START queue={queue_id} gpu={gpu} {job['id']}", flush=True)
            code, detail = -1, None
            try:
                with log_path.open("a") as log:
                    log.write(json.dumps(dict(event="launcher", job=job, command=command, started_at=time.time())) + "\n")
                    log.flush()
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    with state_lock:
                        active[gpu] = process, container
                        states[job["id"]]["process_pid"] = process.pid
                        save()
                    if stop.is_set():
                        interrupted(signal.SIGTERM, None)
                    code = process.wait()
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
            finally:
                with state_lock:
                    active.pop(gpu, None)
                result_path = output / "runs" / job["id"] / "result.json"
                success = code == 0 and validate_result(result_path, manifest_sha, job) is not None
                with state_lock:
                    states[job["id"]].update(status="completed" if success else "failed",
                        exit_code=code, detail=detail, finished_at=time.time())
                    save()
                print(f"{'DONE' if success else 'FAILED'} queue={queue_id} gpu={gpu} {job['id']} exit={code}", flush=True)
                pending.task_done()
            # Summaries are independent of job dispatch. A failed fold stays visible;
            # the same GPU immediately advances to another job in this queue.
    try:
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = [executor.submit(worker, gpu) for gpu in gpus]
            for future in futures:
                future.result()
    finally:
        aggregation_stop.set()
        summary_thread.join(timeout=30)
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    aggregate(output, config)
    counts = dict(Counter(s["status"] for s in states.values()))
    print(json.dumps(dict(event="queue_finished", queue_id=queue_id, counts=counts)), flush=True)
    return 0 if counts.get("completed", 0) == len(jobs) and not stop.is_set() else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--queue-id", type=int, choices=(1, 2))
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    if args.aggregate_only:
        aggregate(output, json.loads((output / "experiment.json").read_text()))
        return 0
    config = ensure_prepared(output, args.smoke)
    if args.prepare_only:
        print(f"Prepared {len(config['jobs'])} jobs: {output}", flush=True)
        return 0
    if args.queue_id is None:
        parser.error("--queue-id is required when running")
    gpus = [int(item) for item in args.gpu_ids.split(",")]
    if not gpus or len(gpus) != len(set(gpus)) or any(gpu not in range(8) for gpu in gpus):
        parser.error("gpu-ids must be unique IDs within 0-7")
    # This lock prevents accidental duplicate execution of this exact queue only.
    # Queue 1 and queue 2 use different locks and intentionally share all GPUs.
    with (output / f".queue_{args.queue_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_queue(output, config, args.queue_id, gpus)


if __name__ == "__main__":
    raise SystemExit(main())

# Version 1 adds backend-specific single-GPU dispatch, independent queues,
# result-only resumption, and validation-selected four-configuration summaries.
