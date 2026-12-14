#!/usr/bin/env python3
"""Prepare and schedule DDIM/WGAN/VQ-VAE +100 and online EvoAug on 8 single GPUs.

Version 1: shared balanced samples, historical LLM+100 hyperparameters, full
4-fold evaluation, dynamic per-GPU queues, result-only resumability; no weights
are written. LLM-enhanced is a hyperparameter reference, never a training job.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import signal
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
LENGTHS = dict(zip(TASKS, (400, 300, 1000, 1000, 600)))
METHODS = ("DDIM", "WGAN", "VQ-VAE", "EvoAug")
REAL_ROOT = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（100）"
SOURCES = {
    "DDIM": dict(zip(TASKS, (
        "DDIM_synthetic/enhancers_two_label_fold1_shared_ratio_1_1/fold_1/synthetic_train.csv",
        "DDIM_synthetic/promoter_all_two_label_fold1_shared_ratio_1_1/fold_1/synthetic_train.csv",
        "DDIM_synthetic/H2AFZ_fold1_label_generators_balanced_1to1_20260903_bs60_formal_212100/synthetic_train.csv",
        "DDIM_NT_H3K4me1_two_label_fold1_shared_real_plus_synthetic_kfold_dnabert2/H3K4me1/synthetic_train.csv",
        "DDIM_synthetic/splice_sites_donor/synthetic_train.csv"))),
    "WGAN": dict(zip(TASKS, (
        "WGAN_synthetic/synthetic_train.csv", "WGAN_synthetic_promoter_all/synthetic_train.csv",
        "WGAN_synthetic_H2AFZ/synthetic_train.csv", "WGAN_synthetic_H3K4me1/synthetic_train.csv",
        "WGAN_synthetic_splice_sites_donor/synthetic_train.csv"))),
    "VQ-VAE": dict(zip(TASKS, (
        "VQ_VAE_synthetic/enhancers/two_label_generators/fold_1/synthetic_train.csv",
        "VQ_VAE_synthetic/promoter_all_two_label_fold1_shared_ratio_1_1p01/fold_1/synthetic_train.csv",
        "VQ_VAE_synthetic/H2AFZ/labelwise_fold1_shared_cv4/shared_synthetic_train.csv",
        "VQ_VAE_synthetic/H3K4me1_two_label_fold1_shared/fold_1/synthetic_train.csv",
        "VQ_VAE_synthetic/splice_sites_donors_two_label_fold1_shared/fold_1/synthetic_train.csv"))),
}
HP_ROOTS = {
    "dnabert2": ROOT / "outputs/dnabert2_llm_quantity_grid_fp32_20260906",
    "enformer": ROOT / "outputs/enformer_llm_quantity_grid_bf16_5fold_20260907",
}
EXPECTED_HP = {
    "dnabert2": dict(zip(TASKS, ((1e-5, 16, "bf16"), (1e-5, 16, "bf16"),
        (1e-5, 16, "bf16"), (1e-5, 32, "fp32"), (1e-4, 64, "fp32")))),
    "enformer": dict(zip(TASKS, ((1e-4, 32, "bf16"), (1e-4, 32, "bf16"),
        (1e-4, 64, "bf16"), (1e-4, 32, "bf16"), (1e-3, 16, "bf16")))),
}
MODEL_PATHS = {
    "dnabert2": ROOT / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M",
    "enformer": ROOT / "compared_models/models/enformer-pytorch/weights/enformer-official-rough",
}
CODE_PATHS = [Path(__file__), ROOT / "compared_models/scripts/train_comparison_100_cv4.py",
    ROOT / "compared_models/scripts/train_enformer_nt_gb_onefold.py",
    ROOT / "compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py",
    ROOT / "compared_models/models/DNABERT_2/finetune/train.py"]


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path, length):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = []
        for number, row in enumerate(csv.DictReader(stream), 2):
            sequence = row["sequence"].strip().upper()
            label = int(row["label"])
            if label not in (0, 1) or len(sequence) != length or set(sequence) - set("ACGTN"):
                raise ValueError(f"Invalid sequence/label at {path}:{number}")
            rows.append((sequence, label))
    if not rows:
        raise ValueError(f"Empty data: {path}")
    return rows


def canonical(sequence):
    return min(sequence, sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1])


def sample_balanced(rows, seed=42):
    rng = random.Random(seed)
    indices = []
    for label in (0, 1):
        indices.extend(rng.sample([i for i, row in enumerate(rows) if row[1] == label], 50))
    rng.shuffle(indices)
    return indices, [rows[i] for i in indices]


def prepare(output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    # Keep preparation repeatable. Existing completed results require identical inputs/code.
    config = dict(version=1, seed=42, total_folds=4, smoke=smoke, save_checkpoints=False,
        full_parameter_finetuning=True, gradient_accumulation_steps=1,
        real_references={}, synthetic_sources={}, hyperparameters={}, jobs=[],
        model_paths={key: str(value) for key, value in MODEL_PATHS.items()},
        enformer_repo=str(ROOT / "compared_models/models/enformer-pytorch"),
        code_sha256={str(path): digest(path) for path in CODE_PATHS},
        protocol=dict(split="KFold(shuffle=True, random_state=42), all four folds",
            offline="22500 real + same 100 synthetic per fold; 7500 real validation; fixed official test",
            evoaug="legacy online augmentation of every real training row, no offline synthetic data",
            evoaug_max_augs=[1, 2, 3], evoaug_stage1_epochs=100, evoaug_patience=10,
            evoaug_selection="lowest validation loss per fold", evoaug_stage2_epochs=5,
            evoaug_stage2_selection="final epoch, real-only",
            offline_max_epochs=1000, offline_patience=5, offline_selection="highest validation MCC",
            scheduler="ReduceLROnPlateau on validation MCC, max, patience=1, factor=0.5",
            optimizer="AdamW beta=(0.9,0.95), eps=1e-8, weight_decay=0.1, clip=1.0"))
    for model, hp_root in HP_ROOTS.items():
        for task in TASKS:
            path = hp_root / "best" / task / "n100/best_result.json"
            best = json.loads(path.read_text())
            actual = (float(best["learning_rate"]), int(best["batch_size"]), best["precision"])
            if actual != EXPECTED_HP[model][task] or best["quantity"] != 100 or best["status"] != "completed":
                raise ValueError(f"Historical best hyperparameters changed: {path}: {actual}")
            config["hyperparameters"][f"{model}/{task}"] = dict(learning_rate=actual[0], batch_size=actual[1],
                precision=actual[2], reference=str(path), sha256=digest(path),
                selection_metric=best["selection_metric"])
    for task in TASKS:
        paths = {name: REAL_ROOT / task / name for name in ("real_kfold_pool.csv", "test.csv")}
        real, test = (read_rows(paths[name], LENGTHS[task]) for name in paths)
        if len(real) != 30000 or len(test) != (1584 if task == "promoter_all" else 3000):
            raise ValueError(f"Unexpected real dataset size: {task}")
        config["real_references"][task] = dict(path=str(REAL_ROOT / task),
            sha256={name: digest(path) for name, path in paths.items()}, real_rows=len(real), test_rows=len(test))
        protected = {canonical(seq) for seq, _ in real + test}
        for method, sources in SOURCES.items():
            source = ROOT / "data" / sources[task]
            rows = read_rows(source, LENGTHS[task])
            indices, sampled = sample_balanced(rows)
            keys = [canonical(seq) for seq, _ in sampled]
            if len(set(keys)) != 100 or set(keys) & protected:
                raise ValueError(f"Sample duplicates or overlaps real train/test: {source}")
            destination = output / "samples" / method / task / "synthetic_train.csv"
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("sequence", "label"))
                writer.writerows(sampled)
            config["synthetic_sources"][f"{method}/{task}"] = dict(path=str(destination),
                sha256=digest(destination), source=str(source), source_sha256=digest(source),
                source_rows=len(rows), source_label_counts=dict(Counter(label for _, label in rows)),
                sampled_source_indices_zero_based=indices, sampled_label_counts={"0": 50, "1": 50},
                shared_across_models_and_folds=True, real_overlap=0, canonical_unique=100)
    for model, path in MODEL_PATHS.items():
        for name in ("config.json", "pytorch_model.bin"):
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
    # Interleave models/methods so both backends start early, then all folds/tasks.
    for fold in range(1, 5):
        for task in TASKS:
            for method in METHODS:
                for model in MODEL_PATHS:
                    config["jobs"].append(dict(id=f"{method}/{model}/{task}/fold_{fold}",
                        method=method, model=model, task=task, fold=fold,
                        **config["hyperparameters"][f"{model}/{task}"]))
    if smoke:
        chosen = (("DDIM", "dnabert2", "H3K4me1"), ("DDIM", "enformer", "H2AFZ"),
                  ("EvoAug", "dnabert2", "enhancers"), ("EvoAug", "enformer", "enhancers"))
        config["jobs"] = [next(job for job in config["jobs"] if
            (job["method"], job["model"], job["task"]) == key) for key in chosen]
    manifest = output / "experiment.json"
    # Normalize integer keys in label counts before comparing with a JSON read.
    config = json.loads(json.dumps(config))
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(f"Existing output has a different configuration. Use a new output directory: {output}")
    write_json(manifest, config)
    print(f"Prepared {len(config['jobs'])} fold jobs; 15 shared 50+50 samples; checkpoints disabled: {output}", flush=True)
    return config


def aggregate(output, config):
    summaries, rows = [], []
    for method in METHODS:
        for model in MODEL_PATHS:
            for task in TASKS:
                results = []
                for fold in range(1, 5):
                    path = output / "runs" / method / model / task / f"fold_{fold}" / "result.json"
                    if path.exists():
                        results.append(json.loads(path.read_text()))
                record = dict(method=method, model=model, task=task, completed_folds=len(results),
                    status="completed" if len(results) == 4 else "incomplete", smoke=config["smoke"])
                for split in ("validation", "test"):
                    for metric in ("mcc", "accuracy", "loss"):
                        values = [float(result[split][metric]) for result in results]
                        record[f"{split}_{metric}_mean"] = statistics.mean(values) if values else None
                        record[f"{split}_{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
                        record[f"{split}_{metric}_sem"] = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
                rows.append(record)
                summaries.append(dict(**record, folds=results))
    write_json(output / "results.json", summaries)
    temporary = output / "results.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "results.csv")


def gpu_idle(gpu):
    tool = "ppu-smi" if subprocess.run(["which", "ppu-smi"], stdout=subprocess.DEVNULL).returncode == 0 else "nvidia-smi"
    kind = "ppu" if tool == "ppu-smi" else "gpu"
    result = subprocess.run([tool, f"--query-{kind}=memory.used,utilization.{kind}",
        "--format=csv,noheader,nounits", "-i", str(gpu)], capture_output=True, text=True, check=True, timeout=20)
    memory, utilization = [int(value.strip()) for value in result.stdout.strip().split(",")]
    return memory < 512 and utilization == 0


def run_queue(output, config, gpus):
    pending = queue.Queue()
    manifest_sha = digest(output / "experiment.json")
    states = {}
    for job in config["jobs"]:
        result = output / "runs" / job["id"] / "result.json"
        complete = result.exists() and json.loads(result.read_text()).get("experiment_sha256") == manifest_sha
        states[job["id"]] = dict(status="completed" if complete else "pending")
        if not complete:
            pending.put(job)
    lock = threading.Lock()
    stop = threading.Event()
    processes = {}
    def save_status():
        counts = dict(Counter(value["status"] for value in states.values()))
        write_json(output / "queue_status.json", dict(updated_at=time.time(), counts=counts, jobs=states, gpus=gpus))
    def interrupted(signum, _frame):
        stop.set()
        for process in list(processes.values()):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    save_status()
    def worker(gpu):
        # A per-device lock also prevents two copies of this launcher sharing a GPU.
        with open(f"/tmp/comparison100_gpu{gpu}.lock", "w") as gpu_lock:
            while not stop.is_set():
                try:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    stop.wait(10)
            while not stop.is_set() and not pending.empty():
                if not gpu_idle(gpu):
                    print(f"GPU {gpu}: waiting for previous GPU work to finish", flush=True)
                    stop.wait(15)
                    continue
                try:
                    job = pending.get_nowait()
                except queue.Empty:
                    return
                logfile = output / "logs" / (job["id"].replace("/", "__") + ".log")
                logfile.parent.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                    MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
                    TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
                with lock:
                    states[job["id"]] = dict(status="running", gpu=gpu, started_at=time.time(), log=str(logfile))
                    save_status()
                print(f"START gpu={gpu} {job['id']}", flush=True)
                with logfile.open("a") as log:
                    command = [sys.executable, "-u", str(ROOT / "compared_models/scripts/train_comparison_100_cv4.py"),
                               "--experiment", str(output), "--job-id", job["id"]]
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                    processes[gpu] = process
                    if stop.is_set():
                        os.killpg(process.pid, signal.SIGTERM)
                    code = process.wait()
                    processes.pop(gpu, None)
                result = output / "runs" / job["id"] / "result.json"
                success = code == 0 and result.exists()
                with lock:
                    states[job["id"]].update(status="completed" if success else "failed", exit_code=code, finished_at=time.time())
                    save_status()
                    aggregate(output, config)
                print(f"{'DONE' if success else 'FAILED'} gpu={gpu} {job['id']} exit={code}", flush=True)
                pending.task_done()
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(worker, gpu) for gpu in gpus]
        for future in futures:
            future.result()
    aggregate(output, config)
    failed = [key for key, value in states.items() if value["status"] != "completed"]
    print(f"Queue stopped: completed={len(states) - len(failed)} remaining_or_failed={len(failed)}", flush=True)
    return 1 if failed or stop.is_set() else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/comparison_100_cv4_20260912")
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="four isolated short backend checks; not formal results")
    args = parser.parse_args(argv)
    gpus = [int(gpu) for gpu in args.gpu_ids.split(",")]
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0 or max(gpus) > 7:
        parser.error("gpu-ids must be unique indices from 0 through 7")
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".launcher.lock").open("w") as launcher_lock:
        fcntl.flock(launcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.aggregate_only:
            aggregate(output, json.loads((output / "experiment.json").read_text()))
            return 0
        config = prepare(output, args.smoke)
        if args.prepare_only:
            return 0
        return run_queue(output, config, gpus)


if __name__ == "__main__":
    raise SystemExit(main())
