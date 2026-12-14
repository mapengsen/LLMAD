#!/usr/bin/env python3
"""Multi-host, memory-aware queue for the w=0.5 quantity grid (shared /cyk file system).

Run the same worker command on every server. Each GPU has 2 units; a job takes job['gpu_units']
(GROVER H2AFZ/H3K4me1 = 2, i.e. a whole GPU; everything else 1). A job is claimed by creating
outputs/w0p5_folds1234/claims/<job>/ (mkdir is atomic), so two servers never run the same job.

  python run_workers.py status
  setsid nohup python -u run_workers.py worker --gpus 0 1 2 3 4 5 6 > outputs/w0p5_folds1234/hosts/$(hostname).log 2>&1 < /dev/null &
  python run_workers.py worker ... --reclaim-dead     # resume on this host: free claims whose pid died
  python run_workers.py worker ... --retry-failed     # also retry jobs that failed before
  python run_workers.py aggregate                     # tables (analyze.py)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time

from prepare import HERE, OUT, ROOT, digest, write_json
from worker import valid_result

PYTHON = dict(dnabert2=ROOT / ".venv_promoter_flipped_l20/bin/python3",
              enformer=ROOT / ".venv_promoter_flipped_l20/bin/python3",
              grover=Path("/opt/conda/envs/visualdna/bin/python"),
              hyenadna=Path("/opt/conda/envs/visualdna/bin/python"))
ENV = dict(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
           PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="42", TOKENIZERS_PARALLELISM="false",
           TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", USE_TF="0", WANDB_DISABLED="true",
           TF_CPP_MIN_LOG_LEVEL="2")
CLAIMS = OUT / "claims"
HOST = socket.gethostname()
CAPACITY = 2


def claim_dir(job):
    return CLAIMS / job["id"].replace("/", "__")


def result_path(job):
    return OUT / "runs" / job["id"] / "result.json"


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def status(config, sha, quiet=False):
    counts, rows = Counter(), []
    per_model = Counter()
    for job in config["jobs"]:
        if valid_result(result_path(job), job, sha):
            counts["complete"] += 1
            per_model[job["model"]] += 1
        elif claim_dir(job).exists():
            info = claim_dir(job) / "claim.json"
            c = json.loads(info.read_text()) if info.exists() else {}
            state = "failed" if (claim_dir(job) / "failed.json").exists() else "running"
            counts[state] += 1
            rows.append((job["id"], state, c.get("host"), c.get("gpu")))
        else:
            counts["pending"] += 1
    if not quiet:
        print(json.dumps({"total": len(config["jobs"]), **counts, "complete_per_model": dict(per_model)}), flush=True)
        for r in rows:
            print("  ", *r, flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("status", "worker", "aggregate"))
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--reclaim-dead", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    config = json.loads((OUT / "experiment.json").read_text())
    for path, s in config["code_sha256"].items():
        if digest(Path(path)) != s:
            raise ValueError(f"Code changed since prepare.py: {path}")
    sha = digest(OUT / "experiment.json")
    if args.mode == "status":
        status(config, sha)
        return
    if args.mode == "aggregate":
        import analyze
        analyze.main()
        status(config, sha)
        return
    if not args.gpus:
        parser.error("--gpus is required")
    CLAIMS.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "hosts").mkdir(exist_ok=True)
    for job in config["jobs"]:
        path = claim_dir(job)
        if not path.exists() or valid_result(result_path(job), job, sha):
            continue
        info = path / "claim.json"
        c = json.loads(info.read_text()) if info.exists() else {}
        if (path / "failed.json").exists():
            if args.retry_failed:
                shutil.rmtree(path)
        elif args.reclaim_dead and c.get("host") == HOST and c.get("pid") and not pid_alive(c["pid"]):
            shutil.rmtree(path)
    # Longest jobs first; the first job of every model leads so that each backend starts in the first wave.
    order = sorted(config["jobs"], key=lambda j: (-j["estimated_minutes"], j["id"]))
    firsts = [next(j for j in order if j["model"] == m) for m in dict.fromkeys(j["model"] for j in order)]
    order = firsts + [j for j in order if j not in firsts]
    used = {g: 0 for g in args.gpus}
    active = {}
    stop = [False]

    def log(**event):
        event.update(time=time.time(), host=HOST)
        print(json.dumps(event), flush=True)

    def interrupt(signum, frame):
        stop[0] = True
        for proc, *_ in active.values():
            proc.terminate()

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def try_launch(gpu):
        free = CAPACITY - used[gpu]
        for job in order:
            units = job["gpu_units"]
            if units > free or claim_dir(job).exists() or valid_result(result_path(job), job, sha):
                continue
            try:
                os.mkdir(claim_dir(job))
            except FileExistsError:
                continue
            logfile = OUT / "logs" / (job["id"].replace("/", "__") + ".log")
            handle = logfile.open("a", buffering=1)
            command = [str(PYTHON[job["model"]]), "-u", str(HERE / "worker.py"), "--job-id", job["id"]]
            handle.write(json.dumps(dict(event="launch", time=time.time(), host=HOST, gpu=gpu, command=command)) + "\n")
            env = {**os.environ, **ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
            proc = subprocess.Popen(command, cwd=HERE, env=env, stdout=handle, stderr=subprocess.STDOUT)
            write_json(claim_dir(job) / "claim.json", dict(job=job["id"], host=HOST, gpu=gpu, pid=proc.pid,
                                                           units=units, started_at=time.time(), log=str(logfile)))
            active[job["id"]] = (proc, job, gpu, claim_dir(job), handle)
            used[gpu] += units
            log(event="launch", job=job["id"], gpu=gpu, units=units, pid=proc.pid)
            time.sleep(5)  # stagger model loading
            return True
        return False

    while True:
        for key, (proc, job, gpu, path, handle) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            used[gpu] -= job["gpu_units"]
            del active[key]
            if valid_result(result_path(job), job, sha):
                write_json(path / "done.json", dict(finished_at=time.time(), exit_code=code))
                log(event="complete", job=key, gpu=gpu)
            elif stop[0]:
                shutil.rmtree(path, ignore_errors=True)
                log(event="interrupted", job=key, gpu=gpu)
            else:
                write_json(path / "failed.json", dict(finished_at=time.time(), exit_code=code))
                log(event="failed", job=key, gpu=gpu, exit_code=code)
        if stop[0]:
            if not active:
                break
        else:
            launched = True
            while launched and not stop[0]:
                launched = any(try_launch(g) for g in args.gpus if used[g] < CAPACITY)
            if not active:
                break
        time.sleep(10)
    counts = status(config, sha, quiet=True)
    log(event="host_finished", counts=dict(counts))


if __name__ == "__main__":
    main()
