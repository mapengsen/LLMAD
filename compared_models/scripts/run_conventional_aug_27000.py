#!/usr/bin/env python3
"""Reverse-complement (RC) and random-mutation arms of the Fig. 2d method comparison, all four Fig. 2d models.

160 jobs = 4 models (NT-v2, DNABERT-2, Enformer, AlphaGenome) x 2 arms (RC, mutation) x 5 tasks x folds 1, 2, 6, 9.
Protocol: see conventional_aug_common.py (the 27,000-comparison with the generated rows replaced by online
augmentation of the real training rows). Trainers: train_conventional_aug_torch.py (DNABERT-2, Enformer, NT-v2) and
train_conventional_aug_alphagenome.py, copies of the 27,000-comparison trainers with only the augmentation changed.

Multi-host (shared file system): run a worker on every server; a job is claimed by an atomic mkdir under claims/.
Each GPU runs at most --slots-per-gpu jobs; a job starts only if the free GPU memory (nvidia-smi, minus what jobs
started in the last WARMUP seconds on that GPU still have to allocate) covers its footprint. A failed job is retried
(up to MAX_ATTEMPTS; out-of-memory failures after OOM_COOLDOWN). Long jobs first.

  python run_conventional_aug_27000.py prepare [--smoke]
  python run_conventional_aug_27000.py worker --gpus 0 1 2 3 [--slots-per-gpu 2] [--reclaim-dead] [--smoke] [--dry-run]
  python run_conventional_aug_27000.py run-job --job-id <id> [--smoke]       (one job on the visible GPU)
  python run_conventional_aug_27000.py status [--smoke]
  python run_conventional_aug_27000.py aggregate
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from comparison_27000_common import EVO, TASKS, checked, digest, write_json  # noqa: E402
from conventional_aug_common import (AUGMENTATION, FOLDS, METHODS, MODELS, OUT, ROOT, SMOKE_OUT, SOURCE,  # noqa: E402
                                     SOURCE_ROOT, here)

FIG2D = ROOT / 'write_paper/fig2/results/fig2_method_comparison_data.csv'
PYTHON = {'alphagenome': ROOT / '.venv_alphagenome_l20/bin/python'}
DEFAULT_PYTHON = ROOT / '.venv_promoter_flipped_l20/bin/python3'
ENV = dict(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
           PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='42', TOKENIZERS_PARALLELISM='false',
           TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', USE_TF='0', WANDB_DISABLED='true',
           XLA_PYTHON_CLIENT_PREALLOCATE='false', TF_CPP_MIN_LOG_LEVEL='2', NCCL_IB_DISABLE='1', NCCL_SOCKET_IFNAME='lo')
HOST = socket.gethostname()
# MiB per job: the VQ-VAE (prior) run of 2026-11-18 on the same trainers, batch sizes and precisions (its memory table)
MEMORY = {'enformer/*': 6000, 'ntv2/*': 10000, 'ntv2/enhancers': 8700, 'ntv2/promoter_all': 8700,
          'ntv2/splice_sites_donors': 8400, 'dnabert2/*': 17400, 'dnabert2/enhancers': 4500,
          'dnabert2/promoter_all': 4500, 'dnabert2/H2AFZ': 8000, 'dnabert2/H3K4me1': 16500,
          'alphagenome/*': 17400, 'alphagenome/enhancers': 8800, 'alphagenome/H2AFZ': 8800,
          'alphagenome/splice_sites_donors': 8800, 'alphagenome/promoter_all': 13000, 'alphagenome/H3K4me1': 13000}
MARGIN, WARMUP, OOM_COOLDOWN, MAX_ATTEMPTS = 1000, 180, 600, 3
OOM_MARKS = ('out of memory', 'RESOURCE_EXHAUSTED', 'CUDNN_STATUS_ALLOC_FAILED', 'CUBLAS_STATUS_ALLOC_FAILED')
# Median minutes of the VQ-VAE (prior) jobs on L20 (27,000 real + 27,000 generated rows); used only for the order.
EXPECTED_MINUTES = dict(
    ntv2=dict(H3K4me1=718, H2AFZ=486, splice_sites_donors=436, enhancers=288, promoter_all=282),
    alphagenome=dict(splice_sites_donors=262, H2AFZ=155, promoter_all=151, enhancers=139, H3K4me1=128),
    dnabert2=dict(H3K4me1=195, promoter_all=113, H2AFZ=106, splice_sites_donors=98, enhancers=83),
    enformer=dict(splice_sites_donors=138, H3K4me1=103, promoter_all=97, enhancers=83, H2AFZ=45))
CODE = ['comparison_27000_common.py', 'conventional_aug_common.py', 'train_conventional_aug_torch.py',
        'train_conventional_aug_alphagenome.py', 'train_comparison_100_cv4.py', 'run_comparison_100_cv4.py',
        'train_enformer_nt_gb_onefold.py', 'train_alphagenome_nt_kfold_ppu.py']


def output_of(smoke):
    return SMOKE_OUT if smoke else OUT


def prepare(output, smoke):
    manifest = output / 'experiment.json'
    if manifest.exists():
        raise SystemExit('Already prepared; refusing to overwrite the experiment manifest')
    old = json.loads(SOURCE.read_text())
    config = dict(version=1, seed=42, total_folds=10, selected_fold_numbers=list(FOLDS), smoke=smoke,
                  gradient_accumulation_steps=1, save_checkpoints=False, full_parameter_finetuning=True,
                  real_references={}, split_manifests={}, clean_folds=old['clean_folds'], evoaug=EVO,
                  augmentation=AUGMENTATION, enformer_repo=here(old['enformer_repo']),
                  model_paths={k: here(v) for k, v in old['model_paths'].items()},
                  hyperparameters={m: {t: {k: old['hyperparameters'][m][t][k] for k in ('learning_rate', 'batch_size', 'precision')}
                                       for t in TASKS} for m in MODELS},
                  protocol=dict(
                      purpose='Reverse-complement and random-mutation arms of Fig. 2d (TODO item 6, user 2026-11-23: '
                              'all Fig. 2d models, same folds)',
                      source_manifest=str(SOURCE), source_manifest_sha256=digest(SOURCE),
                      training='cleaned real training fold only, augmented online (training rows only); trainers, '
                               'hyperparameters (historical LLM+100 best, as DDIM/WGAN-GP/VQ-VAE), folds, validation and '
                               'test sets of the 27,000-comparison; training seed 42; validation MCC selects the weights',
                      environment='NVIDIA L20, .venv_promoter_flipped_l20 / .venv_alphagenome_l20, no containers '
                                  '(the 27,000-comparison ran in PPU containers)'))
    for path in list(config['model_paths'].values()) + [config['enformer_repo']]:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    for task in TASKS:
        ref = old['real_references'][task]
        base = Path(here(ref['path']))
        for name, sha in ref['sha256'].items():
            checked(base / name, sha)
        config['real_references'][task] = dict(path=str(base), sha256=ref['sha256'])
        split = old['split_manifests'][task]
        checked(here(split['path']), split['sha256'])
        config['split_manifests'][task] = dict(path=here(split['path']), sha256=split['sha256'])
    jobs = []
    for model in MODELS:
        for method in METHODS:
            for fold in FOLDS:
                for task in TASKS:
                    hp = config['hyperparameters'][model][task]
                    jobs.append(dict(id=f'{model}/{method}/{task}/fold_{fold}', model=model, method=method, task=task,
                                     fold=fold, hp_id='historical_llm100_best', learning_rate=hp['learning_rate'],
                                     batch_size=hp['batch_size'], precision=hp['precision'],
                                     gradient_accumulation_steps=1, num_devices=1))
    assert len(jobs) == len({j['id'] for j in jobs}) == 160
    jobs.sort(key=lambda j: -EXPECTED_MINUTES[j['model']][j['task']])          # stable: long jobs first
    if smoke:
        jobs = [j for j in jobs if j['task'] == 'promoter_all' and j['fold'] == 1]
    config['jobs'] = jobs
    files = [SCRIPTS / name for name in CODE] + [ROOT / 'compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py']
    config['code_sha256'] = {str(p): digest(p) for p in files}               # checked again before every job
    config['code_equal_to_source_manifest'] = {str(p): old['code_sha256'].get(str(p).replace(str(ROOT), SOURCE_ROOT)) == digest(p)
                                               for p in files}
    config['runner'] = dict(path=str(Path(__file__).resolve()), sha256_at_prepare=digest(__file__))
    write_json(manifest, config)
    print(json.dumps(dict(output=str(output), jobs=len(jobs), smoke=smoke,
                          not_in_source=[p for p, same in config['code_equal_to_source_manifest'].items() if not same])), flush=True)


def run_job(output, job_id):
    manifest = output / 'experiment.json'
    job = next(j for j in json.loads(manifest.read_text())['jobs'] if j['id'] == job_id)
    if job['model'] == 'alphagenome':
        import train_conventional_aug_alphagenome as core
    else:
        import train_conventional_aug_torch as core
    directory = output / 'runs' / job_id
    try:
        core.run(manifest, job_id)
    except Exception as error:
        write_json(directory / 'failure.json', dict(error_type=type(error).__name__, detail=str(error),
                                                    traceback=traceback.format_exc(), host=HOST))
        raise
    write_json(directory / 'host.json', dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def valid_result(output, job, sha):
    try:
        r = json.loads((output / 'runs' / job['id'] / 'result.json').read_text())
        if r['job'] != job or r['experiment_sha256'] != sha:
            return None
        if not all(math.isfinite(float(r[s]['mcc'])) for s in ('test', 'validation')):
            return None
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None


def claim_dir(output, job):
    return output / 'claims' / job['id'].replace('/', '__')


def attempts_file(output, job):
    return output / 'attempts' / (job['id'].replace('/', '__') + '.json')


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def footprint(job):
    return MEMORY.get(f"{job['model']}/{job['task']}", MEMORY[f"{job['model']}/*"])


def free_memory():
    text = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True, check=True).stdout
    return {int(a): int(b) for a, b in (line.split(',') for line in text.strip().splitlines())}


class Scheduler:
    def __init__(self, output, config, sha, gpus, slots, dry_run):
        self.output, self.config, self.sha, self.gpus, self.slots, self.dry = output, config, sha, gpus, slots, dry_run
        self.lock = threading.Lock()
        self.running = defaultdict(list)       # gpu -> [(job, started_at)]
        self.log_dir = output / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def attempts(self, job):
        path = attempts_file(self.output, job)
        return json.loads(path.read_text()) if path.exists() else []

    def eligible(self, job):
        if valid_result(self.output, job, self.sha) or claim_dir(self.output, job).exists():
            return False
        tries = self.attempts(job)
        if len(tries) >= MAX_ATTEMPTS:
            return False
        if tries and tries[-1].get('oom') and time.time() - tries[-1]['ended_at'] < OOM_COOLDOWN:
            return False
        return True

    def pick(self, gpu):
        """Next job that fits on this GPU now; claims it. None if nothing fits / nothing left."""
        with self.lock:
            if len(self.running[gpu]) >= self.slots:
                return None
            free = free_memory()[gpu]
            now = time.time()
            pending = sum(footprint(j) for j, t in self.running[gpu] if now - t < WARMUP)   # not allocated yet
            for job in self.config['jobs']:
                if not self.eligible(job) or footprint(job) + MARGIN > free - pending:
                    continue
                if self.dry:
                    print(json.dumps(dict(event='would_start', job=job['id'], gpu=gpu, free=free, pending=pending)), flush=True)
                    return None
                try:
                    claim_dir(self.output, job).mkdir(parents=True)
                except FileExistsError:
                    continue
                self.running[gpu].append((job, now))
                return job
            return None

    def left(self):
        return [j for j in self.config['jobs'] if not valid_result(self.output, j, self.sha)
                and len(self.attempts(j)) < MAX_ATTEMPTS]

    def execute(self, gpu, job):
        d = claim_dir(self.output, job)
        log = self.log_dir / (job['id'].replace('/', '__') + '.log')
        python = PYTHON.get(job['model'], DEFAULT_PYTHON)
        command = [str(python), '-u', str(Path(__file__).resolve()), 'run-job', '--job-id', job['id']]
        if self.config['smoke']:
            command.append('--smoke')
        env = {**os.environ, **ENV, 'CUDA_VISIBLE_DEVICES': str(gpu)}
        started = time.time()
        with log.open('a', buffering=1) as handle:
            handle.write(json.dumps(dict(event='launch', time=started, host=HOST, gpu=gpu, job=job['id'])) + '\n')
            process = subprocess.Popen(command, cwd=SCRIPTS, env=env, stdout=handle, stderr=subprocess.STDOUT)
            write_json(d / 'claim.json', dict(host=HOST, pid=process.pid, gpu=gpu, started_at=started))
            print(json.dumps(dict(event='launch', job=job['id'], host=HOST, gpu=gpu)), flush=True)
            code = process.wait()
        ok = code == 0 and valid_result(self.output, job, self.sha) is not None
        if not ok:
            tail = log.read_text(errors='replace')[-20000:]
            oom = any(mark in tail for mark in OOM_MARKS)
            tries = self.attempts(job) + [dict(host=HOST, gpu=gpu, exit_code=code, oom=oom, started_at=started,
                                                ended_at=time.time(), log=str(log))]
            write_json(attempts_file(self.output, job), tries)
            print(json.dumps(dict(event='failed', job=job['id'], exit_code=code, oom=oom, attempt=len(tries))), flush=True)
            failed_run = self.output / 'runs' / job['id']
            if failed_run.exists() and not (failed_run / 'result.json').exists():
                keep = self.output / 'failed_runs' / f"{job['id'].replace('/', '__')}__attempt{len(tries)}"
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(failed_run), str(keep))
            shutil.rmtree(d, ignore_errors=True)
        else:
            print(json.dumps(dict(event='complete', job=job['id'], host=HOST, gpu=gpu,
                                  minutes=round((time.time() - started) / 60, 1))), flush=True)
        with self.lock:
            self.running[gpu] = [(j, t) for j, t in self.running[gpu] if j['id'] != job['id']]

    def slot(self, gpu, number):
        time.sleep(number * 20)
        while True:
            job = self.pick(gpu)
            if job is None:
                if self.dry or not self.left():
                    return
                time.sleep(60)
                continue
            self.execute(gpu, job)

    def run(self):
        threads = [threading.Thread(target=self.slot, args=(gpu, n)) for n in range(self.slots) for gpu in self.gpus]
        for t in threads:
            t.start()
            time.sleep(3)
        for t in threads:
            t.join()
        print(json.dumps(dict(event='worker_finished', host=HOST)), flush=True)


def reclaim_dead(output, config):
    for job in config['jobs']:
        info = claim_dir(output, job) / 'claim.json'
        if info.exists():
            c = json.loads(info.read_text())
            if c['host'] == HOST and not pid_alive(c['pid']):
                shutil.rmtree(claim_dir(output, job))
                print(json.dumps(dict(event='reclaimed', job=job['id'])), flush=True)


def status(output, config, sha):
    counts, groups, rows = Counter(), defaultdict(Counter), []
    for job in config['jobs']:
        if valid_result(output, job, sha):
            state = 'complete'
        elif claim_dir(output, job).exists():
            state = 'running'
            info = claim_dir(output, job) / 'claim.json'
            c = json.loads(info.read_text()) if info.exists() else {}
            rows.append((job['id'], c.get('host'), c.get('gpu'), round((time.time() - c.get('started_at', time.time())) / 60)))
        elif attempts_file(output, job).exists() and len(json.loads(attempts_file(output, job).read_text())) >= MAX_ATTEMPTS:
            state = 'failed'
        else:
            state = 'pending'
        counts[state] += 1
        groups[f"{job['model']}/{job['method']}"][state] += 1
    print(json.dumps({'total': len(config['jobs']), **counts}), flush=True)
    print(json.dumps({k: dict(v) for k, v in sorted(groups.items())}), flush=True)
    for row in rows:
        print('  ', *row, 'min', flush=True)


def mean_sem(values):
    values = list(values)
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None)


def write_csv(path, rows):
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with Path(path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def aggregate(output, config, sha):
    """fold_results.csv; summary.csv per model, task and arm next to the Fig. 2d values; task_summary.csv (four-model
    means, as the Fig. 2d bars)."""
    names = dict(dnabert2='DNABERT-2', enformer='Enformer', ntv2='NT-v2', alphagenome='AlphaGenome')
    fig = defaultdict(dict)
    with FIG2D.open() as stream:
        for r in csv.DictReader(stream):
            fig[(r['model'], r['task'])][r['method']] = float(r['mean_mcc'])
    folds, cells = [], defaultdict(list)
    for job in config['jobs']:
        r = valid_result(output, job, sha)
        if r is None:
            continue
        single = r['test'].get('single_class_prediction')
        folds.append(dict(model=job['model'], method=job['method'], task=job['task'], fold=job['fold'],
                          test_mcc=r['test']['mcc'], validation_mcc=r['validation']['mcc'],
                          selected_epoch=r['final_training'][-1].get('selected_epoch'),
                          epochs_completed=r['final_training'][-1].get('epochs_completed'),
                          minutes=round(r['elapsed_seconds'] / 60, 1), single_class_prediction=single))
        cells[(job['model'], job['method'], job['task'])].append(r['test']['mcc'])
    write_csv(output / 'fold_results.csv', folds)
    summary = []
    for model in MODELS:
        for task in TASKS:
            known = fig.get((names[model], task), {})
            for method in METHODS:
                values = cells.get((model, method, task), [])
                mean, sem = mean_sem(values)
                row = dict(model=names[model], task=task, method=method, folds=len(values), mean_test_mcc=mean, sem=sem)
                for other, value in sorted(known.items()):
                    row[f'fig2d_{other}'] = value
                if mean is not None and 'LLMAD' in known:
                    row['LLMAD_minus_this'] = known['LLMAD'] - mean
                summary.append(row)
    write_csv(output / 'summary.csv', summary)
    task_rows = []
    for task in TASKS:
        for method in METHODS:
            means = [r['mean_test_mcc'] for r in summary if r['task'] == task and r['method'] == method
                     and r['folds'] == len(FOLDS)]
            row = dict(task=task, method=method, models_complete=len(means),
                       four_model_mean=statistics.mean(means) if len(means) == len(MODELS) else None)
            for other in sorted({k for (m, t), d in fig.items() if t == task for k in d}):
                values = [fig[(names[m], task)].get(other) for m in MODELS]
                if all(v is not None for v in values):
                    row[f'fig2d_{other}_four_model_mean'] = statistics.mean(values)
            task_rows.append(row)
    write_csv(output / 'task_summary.csv', task_rows)
    print(json.dumps(dict(fold_results=len(folds), summary=str(output / 'summary.csv'),
                          task_summary=str(output / 'task_summary.csv'))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'status', 'aggregate', 'worker', 'run-job'):
        s = sub.add_parser(name)
        s.add_argument('--smoke', action='store_true')
        if name == 'worker':
            s.add_argument('--gpus', type=int, nargs='+', required=True)
            s.add_argument('--slots-per-gpu', type=int, default=2)
            s.add_argument('--reclaim-dead', action='store_true')
            s.add_argument('--dry-run', action='store_true')
        if name == 'run-job':
            s.add_argument('--job-id', required=True)
    a = p.parse_args()
    output = output_of(a.smoke)
    if a.command == 'prepare':
        output.mkdir(parents=True, exist_ok=True)
        return prepare(output, a.smoke)
    if a.command == 'run-job':
        return run_job(output, a.job_id)
    manifest = output / 'experiment.json'
    config = json.loads(manifest.read_text())
    sha = digest(manifest)
    if a.command == 'status':
        return status(output, config, sha)
    if a.command == 'aggregate':
        return aggregate(output, config, sha)
    for path, value in config['code_sha256'].items():
        checked(path, value)
    if a.reclaim_dead:
        reclaim_dead(output, config)
    Scheduler(output, config, sha, a.gpus, a.slots_per_gpu, a.dry_run).run()


if __name__ == '__main__':
    main()
