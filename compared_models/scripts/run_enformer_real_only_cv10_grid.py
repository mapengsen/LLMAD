#!/usr/bin/env python3
"""Enformer real-data-only baseline matched to the Fig. 2a / Supplementary Table 1 LLM+100 runs.

The LLM+100 Enformer values come from outputs/fixed_cv10_fourfold_grid_20260913 (10-fold split, folds
1/2/6/9, four learning-rate/batch-size pairs, best pair chosen by mean validation MCC). That grid has no
Enformer real-only arm, so the manuscript compares with a published baseline. This script runs the missing
arm with the same trainer (train_fixed_cv10_torch.run -> train_enformer), the same saved fold indices,
the same four pairs, BF16, seed 42 and the same test sets. The only difference from an LLM+100 job is that
no generated rows are appended to the 27,000 real training rows.

5 tasks x 4 pairs x 4 folds = 80 jobs. Multi-host: run the same worker command on every server (shared
filesystem); a job is claimed by an atomic mkdir under claims/.

  python run_enformer_real_only_cv10_grid.py prepare
  python run_enformer_real_only_cv10_grid.py worker --gpus 0 1 2 3 --slots-per-gpu 2 [--reclaim-dead] [--retry-failed]
  python run_enformer_real_only_cv10_grid.py status
  python run_enformer_real_only_cv10_grid.py aggregate
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
OUT = ROOT / 'outputs/enformer_real_only_cv10_fourfold_grid_20261115'
MANIFEST = OUT / 'experiment.json'
CLAIMS = OUT / 'claims'
# Source manifest: the L20 copy of the fixed-CV10 Enformer manifest (paths already mapped to this checkout).
SOURCE = ROOT / 'write_paper/supplement/fig2/excel_original100_shuffled/outputs/original100/enformer_native/experiment.json'
L20_LLM100 = SOURCE.parent / 'runs/original100/enformer'          # LLM+100 rerun on L20, selected pair only
PPU_GRID = ROOT / 'outputs/fixed_cv10_fourfold_grid_20260913'     # LLM+100 grid behind Supplementary Table 1
PYTHON = ROOT / '.venv_promoter_flipped_l20/bin/python3'
TASKS = ['enhancers', 'promoter_all', 'H2AFZ', 'H3K4me1', 'splice_sites_donors']
FOLDS = [1, 2, 6, 9]
METHOD = 'Real-only'
PUBLISHED = dict(enhancers=0.614, promoter_all=0.745, H2AFZ=0.522, H3K4me1=0.504, splice_sites_donors=0.780)
ENV = dict(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
           PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='42', TOKENIZERS_PARALLELISM='false',
           TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', USE_TF='0', WANDB_DISABLED='true',
           NCCL_IB_DISABLE='1', NCCL_SOCKET_IFNAME='lo')
HOST = socket.gethostname()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def mean_sem(values):
    values = list(values)
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None)


def prepare():
    if MANIFEST.exists():
        raise SystemExit('Already prepared; refusing to overwrite the experiment manifest')
    config = json.loads(SOURCE.read_text())
    source_code = dict(config['code_sha256'])
    for path in source_code:                      # the trainer re-checks these before every job
        config['code_sha256'][path] = digest(path)
    config['synthetic_sources'] = {}
    config['jobs'] = [dict(id=f'{METHOD}/enformer/{task}/{hp["hp_id"]}/fold_{fold}', model='enformer', method=METHOD,
                           task=task, fold=fold, precision='bf16', hp_id=hp['hp_id'],
                           learning_rate=hp['learning_rate'], batch_size=hp['batch_size'])
                      for task in TASKS for hp in config['hyperparameters'] for fold in FOLDS]
    config['protocol'] = dict(config.get('protocol', {}), real_only='27000 real training rows per fold, no generated '
                              'rows; 3000 real validation rows; fixed original test set; otherwise the LLM+100 path '
                              '(monitor validation MCC, patience 5, up to 1000 epochs)')
    config['real_only_experiment'] = dict(
        purpose='Protocol-matched Enformer baseline for Fig. 2a / Supplementary Table 1',
        source_manifest=str(SOURCE), source_manifest_sha256=digest(SOURCE),
        code_equal_to_source_manifest={p: source_code[p] == config['code_sha256'][p] for p in source_code},
        runner=str(Path(__file__).resolve()), runner_sha256_at_prepare=digest(__file__),
        environment='NVIDIA L20, .venv_promoter_flipped_l20, no container; the LLM+100 grid ran in PPU containers',
        selection='best pair per task by mean validation MCC over folds 1,2,6,9 (rule of the LLM+100 grid)')
    assert len(config['jobs']) == 80 and len({j['id'] for j in config['jobs']}) == 80
    write_json(MANIFEST, config)
    print(json.dumps(dict(jobs=len(config['jobs']), manifest=str(MANIFEST),
                          code_changed=[p for p, same in config['real_only_experiment']['code_equal_to_source_manifest'].items()
                                        if not same])), flush=True)


def run_job(job_id):
    """One job on the single visible GPU, through the unmodified fixed-CV10 trainer."""
    sys.path.insert(0, str(SCRIPTS))
    import train_fixed_cv10_torch as core
    original = core.load_job_data

    def load_real_only(config, job):
        # The trainer skips the generated-row file only for the method named "EvoAug". Borrow that branch for
        # data loading; training still receives the real job (method "Real-only"), i.e. the LLM+100 settings.
        train, valid, test, synthetic, audit, indices, used = original(config, dict(job, method='EvoAug'))
        if synthetic or len(train) != 27_000 or len(valid) != 3_000 or audit['synthetic_rows'] != 0:
            raise ValueError('Real-only job must have 27,000 real training rows and no generated rows')
        audit['method'] = METHOD
        return train, valid, test, synthetic, audit, indices, used

    core.load_job_data = load_real_only
    directory = OUT / 'runs' / job_id
    try:
        core.run(MANIFEST, job_id)
    except Exception as error:
        write_json(directory / 'failure.json', dict(error_type=type(error).__name__, detail=str(error),
                                                    traceback=traceback.format_exc(), host=HOST))
        raise
    result = json.loads((directory / 'result.json').read_text())
    if result['synthetic_rows'] != 0 or result['real_train_rows'] != 27_000 or result['final_training']['train_rows'] != 27_000:
        raise ValueError('Result does not describe a real-only run')
    write_json(directory / 'host.json', dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def valid_result(job, sha):
    try:
        r = json.loads((OUT / 'runs' / job['id'] / 'result.json').read_text())
        if r['job'] != job or r['experiment_sha256'] != sha or r['synthetic_rows'] != 0:
            return None
        if not all(math.isfinite(float(r[s]['mcc'])) for s in ('test', 'validation')):
            return None
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None


def claim_dir(job):
    return CLAIMS / job['id'].replace('/', '__')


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
    for job in config['jobs']:
        if valid_result(job, sha):
            counts['complete'] += 1
        elif claim_dir(job).exists():
            info = claim_dir(job) / 'claim.json'
            c = json.loads(info.read_text()) if info.exists() else {}
            state = 'failed' if (claim_dir(job) / 'failed.json').exists() else 'running'
            counts[state] += 1
            rows.append((job['id'], state, c.get('host'), c.get('gpu')))
        else:
            counts['pending'] += 1
    if not quiet:
        print(json.dumps({'total': len(config['jobs']), **counts}), flush=True)
        for row in rows:
            print('  ', *row, flush=True)
    return counts


def aggregate(config, sha):
    results = {job['id']: r for job in config['jobs'] if (r := valid_result(job, sha))}
    grid = []
    for task in TASKS:
        for hp in config['hyperparameters']:
            rs = {j['fold']: results[j['id']] for j in config['jobs']
                  if j['task'] == task and j['hp_id'] == hp['hp_id'] and j['id'] in results}
            row = dict(model='enformer', method=METHOD, task=task, hp_id=hp['hp_id'], learning_rate=hp['learning_rate'],
                       batch_size=hp['batch_size'], expected_folds=4, completed_folds=len(rs),
                       status='completed' if len(rs) == 4 else 'incomplete',
                       collapsed_folds=sum(bool(r['validation_collapsed']) for r in rs.values()))
            for split in ('validation', 'test'):
                row[f'{split}_mcc_mean'], row[f'{split}_mcc_sem'] = mean_sem(float(r[split]['mcc']) for r in rs.values())
            row['test_mcc_by_fold'] = ' '.join(f'{f}:{float(rs[f]["test"]["mcc"]):.4f}' for f in sorted(rs))
            row['epochs_by_fold'] = ' '.join(f'{f}:{rs[f]["final_training"]["epochs_completed"]}' for f in sorted(rs))
            grid.append(row)
    write_csv(OUT / 'grid_results.csv', grid)

    def rows_of(path, method):
        if not path.exists():
            return []
        return [r for r in csv.DictReader(path.open()) if r['model'] == 'enformer' and r['method'] == method]
    ppu_grid = {(r['task'], r['hp_id']): r for r in rows_of(PPU_GRID / 'grid_results.csv', 'LLM+100')}
    ppu_best = {r['task']: r for r in rows_of(PPU_GRID / 'best_results.csv', 'LLM+100')}

    best, per_hp = [], []
    for task in TASKS:
        candidates = [r for r in grid if r['task'] == task]
        complete = [r for r in candidates if r['status'] == 'completed']
        chosen = max(complete, key=lambda r: r['validation_mcc_mean']) if complete else None
        llm = ppu_best.get(task)
        row = dict(task=task, status='completed' if len(complete) == 4 else 'incomplete', provisional=len(complete) != 4,
                   completed_hyperparameters=len(complete), published_baseline=PUBLISHED[task],
                   real_only_hp=chosen['hp_id'] if chosen else None,
                   real_only_validation_mcc=chosen['validation_mcc_mean'] if chosen else None,
                   real_only_test_mcc=chosen['test_mcc_mean'] if chosen else None,
                   real_only_test_sem=chosen['test_mcc_sem'] if chosen else None,
                   llm100_table1_hp=llm['hp_id'] if llm else None,
                   llm100_table1_test_mcc=float(llm['test_mcc_mean']) if llm else None,
                   llm100_table1_test_sem=float(llm['test_mcc_sem']) if llm else None)
        if chosen and llm:
            row['real_only_minus_published'] = chosen['test_mcc_mean'] - PUBLISHED[task]
            row['llm100_minus_real_only'] = float(llm['test_mcc_mean']) - chosen['test_mcc_mean']
            row['pooled_sem'] = math.hypot(chosen['test_mcc_sem'], float(llm['test_mcc_sem']))
            row['llm100_minus_published'] = float(llm['test_mcc_mean']) - PUBLISHED[task]
        # Same environment (L20), same pair as the LLM+100 selection, paired by fold.
        if llm:
            same = next(r for r in candidates if r['hp_id'] == llm['hp_id'])
            deltas, l20 = [], []
            for fold in FOLDS:
                path = L20_LLM100 / task / f'fold_{fold}/result.json'
                job_id = f'{METHOD}/enformer/{task}/{llm["hp_id"]}/fold_{fold}'
                if path.exists() and job_id in results:
                    r = json.loads(path.read_text())
                    if r['job']['hp_id'] != llm['hp_id']:
                        raise ValueError(f'L20 LLM+100 rerun used another pair: {path}')
                    l20.append(float(r['test']['mcc']))
                    deltas.append(float(r['test']['mcc']) - float(results[job_id]['test']['mcc']))
            row['same_hp_real_only_test_mcc'] = same['test_mcc_mean']
            row['same_hp_l20_llm100_test_mcc'] = statistics.mean(l20) if l20 else None
            row['same_hp_paired_folds'] = len(deltas)
            row['same_hp_paired_llm100_minus_real_only'], row['same_hp_paired_sem'] = mean_sem(deltas)
        best.append(row)
        for r in candidates:
            p = ppu_grid.get((task, r['hp_id']))
            per_hp.append(dict(task=task, hp_id=r['hp_id'], real_only_folds=r['completed_folds'],
                               real_only_validation_mcc=r['validation_mcc_mean'], real_only_test_mcc=r['test_mcc_mean'],
                               real_only_test_sem=r['test_mcc_sem'],
                               llm100_grid_validation_mcc=float(p['validation_mcc_mean']) if p else None,
                               llm100_grid_test_mcc=float(p['test_mcc_mean']) if p else None,
                               llm100_grid_test_sem=float(p['test_mcc_sem']) if p else None,
                               llm100_minus_real_only=(float(p['test_mcc_mean']) - r['test_mcc_mean'])
                               if p and r['test_mcc_mean'] is not None else None))
    write_csv(OUT / 'best_results.csv', best)
    write_csv(OUT / 'per_hp_vs_llm100_grid.csv', per_hp)
    return best


def worker(config, sha, args):
    CLAIMS.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    for job in config['jobs']:
        path = claim_dir(job)
        if not path.exists() or valid_result(job, sha):
            continue
        info = path / 'claim.json'
        c = json.loads(info.read_text()) if info.exists() else {}
        if (path / 'failed.json').exists():
            if args.retry_failed:
                shutil.rmtree(path)
        elif args.reclaim_dead and c.get('host') == HOST and c.get('pid') and not pid_alive(c['pid']):
            shutil.rmtree(path)
    # Longest first: small batches, then splice donor (most epochs in the LLM+100 runs).
    order = sorted(config['jobs'], key=lambda j: (j['batch_size'], j['task'] != 'splice_sites_donors', j['id']))
    used = {g: 0 for g in args.gpus}
    active, stop = {}, [False]

    def log(**event):
        print(json.dumps(dict(event, time=time.time(), host=HOST)), flush=True)

    def interrupt(signum, frame):
        stop[0] = True
        for proc, *_ in active.values():
            proc.terminate()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def try_launch(gpu):
        for job in order:
            if claim_dir(job).exists() or valid_result(job, sha):
                continue
            try:
                os.mkdir(claim_dir(job))
            except FileExistsError:
                continue
            logfile = OUT / 'logs' / (job['id'].replace('/', '__') + '.log')
            handle = logfile.open('a', buffering=1)
            command = [str(PYTHON), '-u', str(Path(__file__).resolve()), 'job', '--job-id', job['id']]
            handle.write(json.dumps(dict(event='launch', time=time.time(), host=HOST, gpu=gpu, command=command)) + '\n')
            proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **ENV, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                    stdout=handle, stderr=subprocess.STDOUT)
            write_json(claim_dir(job) / 'claim.json', dict(job=job['id'], host=HOST, gpu=gpu, pid=proc.pid,
                                                           started_at=time.time(), log=str(logfile)))
            active[job['id']] = (proc, job, gpu, claim_dir(job), handle)
            used[gpu] += 1
            log(event='launch', job=job['id'], gpu=gpu, pid=proc.pid)
            time.sleep(5)
            return True
        return False

    while True:
        for key, (proc, job, gpu, path, handle) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            used[gpu] -= 1
            del active[key]
            if valid_result(job, sha):
                write_json(path / 'done.json', dict(finished_at=time.time(), exit_code=code))
                log(event='complete', job=key, gpu=gpu)
            elif stop[0]:
                shutil.rmtree(path, ignore_errors=True)
                log(event='interrupted', job=key, gpu=gpu)
            else:
                write_json(path / 'failed.json', dict(finished_at=time.time(), exit_code=code))
                log(event='failed', job=key, gpu=gpu, exit_code=code)
        if stop[0]:
            if not active:
                break
        else:
            launched = True
            while launched and not stop[0]:
                launched = any(try_launch(g) for g in args.gpus if used[g] < args.slots_per_gpu)
            if not active:
                break
        time.sleep(10)
    counts = status(config, sha, quiet=True)
    aggregate(config, sha)
    log(event='host_finished', counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('prepare', 'worker', 'job', 'status', 'aggregate'))
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--slots-per-gpu', type=int, default=2)
    parser.add_argument('--job-id')
    parser.add_argument('--reclaim-dead', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
        return
    if args.mode == 'job':
        run_job(args.job_id)
        return
    config = json.loads(MANIFEST.read_text())
    for path, expected in config['code_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Code changed since preparation: {path}')
    sha = digest(MANIFEST)
    if args.mode == 'status':
        status(config, sha)
    elif args.mode == 'aggregate':
        for row in aggregate(config, sha):
            print(json.dumps(row), flush=True)
        status(config, sha)
    else:
        if not args.gpus:
            parser.error('--gpus is required')
        worker(config, sha, args)


if __name__ == '__main__':
    main()
