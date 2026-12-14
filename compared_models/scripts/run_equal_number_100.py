#!/usr/bin/env python3
"""Equal-number control for the method comparison of Fig. 2d: 100 generated sequences from every generator.

Fig. 2d compares LLMAD (100 LLM sequences) with WGAN-GP, VQ-VAE and DDIM at 27,000 generated sequences each
(outputs/comparison_27000_random90_cv10_20260920). This experiment gives every method the same number:

  LLMAD            the 100 LLM sequences of Fig. 2a (data/NT_real_plus_synthetic_kfold_dnabert2（100）/<task>/synthetic_train.csv)
  DDIM / WGAN / VQ-VAE   100 sequences (50 per class) drawn at random from the 27,000 sequences that the
                   27,000-comparison used for that generator and task; three independent draws, random seeds
                   100, 1000 and 10000 (the seed only decides which 100 sequences are drawn)

Everything else is the 27,000-comparison: the same trainers (train_comparison_27000_torch.py for DNABERT-2,
Enformer and NT-v2, train_comparison_27000_alphagenome.py for AlphaGenome, both unmodified), the same learning
rate / batch size / precision per model and task (the LLM+100 settings), the same 10-fold split and folds
1, 2, 6, 9, the same cleaned real training folds, validation folds and test sets, training seed 42, model
selection on validation MCC, no checkpoints on disk. Only the generated rows differ.

4 models x 5 tasks x 4 folds x (1 + 3 generators x 3 draws) = 800 jobs. The LLMAD arm is rerun here so that all
arms share one code path and one environment (NVIDIA L20, no containers).

Multi-host: run the same worker command on every server (shared file system); a job is claimed by an atomic
mkdir under claims/.

  python run_equal_number_100.py prepare [--smoke]
  python run_equal_number_100.py worker --gpus 0 1 2 3 [--slots-per-gpu 2] [--reclaim-dead] [--retry-failed] [--smoke]
  python run_equal_number_100.py status [--smoke]
  python run_equal_number_100.py aggregate
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import random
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
sys.path.insert(0, str(SCRIPTS))
from comparison_27000_common import EVO, LENGTHS, TASKS, balanced, checked, digest, read_rows, write_json  # noqa: E402

OUT = ROOT / 'outputs/equal_number_100_cv10_20261117'
SMOKE_OUT = ROOT / 'outputs/equal_number_100_cv10_smoke_20261117'
SOURCE = ROOT / 'outputs/comparison_27000_random90_cv10_20260920/experiment.json'   # prepared on another machine
SOURCE_ROOT = '/bmcp_lvm_fs/hun/mps/llm_enhance_downstream'                          # its checkout path
MODELS = ('dnabert2', 'alphagenome', 'enformer', 'ntv2')        # cheapest first (job order inside a draw)
FOLDS = (1, 2, 6, 9)
GENERATORS = ('DDIM', 'WGAN', 'VQ-VAE')
SEEDS = (100, 1000, 10000)
LLM = 'LLMAD'
ROWS = 100
PYTHON = {'alphagenome': ROOT / '.venv_alphagenome_l20/bin/python'}
DEFAULT_PYTHON = ROOT / '.venv_promoter_flipped_l20/bin/python3'
ENV = dict(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
           PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='42', TOKENIZERS_PARALLELISM='false',
           TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', USE_TF='0', WANDB_DISABLED='true',
           XLA_PYTHON_CLIENT_PREALLOCATE='false', TF_CPP_MIN_LOG_LEVEL='2', NCCL_IB_DISABLE='1', NCCL_SOCKET_IFNAME='lo')
HOST = socket.gethostname()
# GPU capacity is 2 units per card (two jobs per GPU). A job listed here takes the whole card because two of
# them do not fit into 46 GB (measured with the smoke jobs, see memory_units()).
WHOLE_GPU = {}


def here(path):
    return str(path).replace(SOURCE_ROOT, str(ROOT))


def arms():
    return [(LLM, LLM, None)] + [(f'{g}_seed{s}', g, s) for s in SEEDS for g in GENERATORS]


def prepare(output, smoke):
    manifest = output / 'experiment.json'
    if manifest.exists():
        raise SystemExit('Already prepared; refusing to overwrite the experiment manifest')
    old = json.loads(SOURCE.read_text())
    config = dict(version=1, seed=42, total_folds=10, selected_fold_numbers=list(FOLDS), smoke=smoke,
                  gradient_accumulation_steps=1, save_checkpoints=False, full_parameter_finetuning=True,
                  real_references={}, split_manifests={}, clean_folds=old['clean_folds'], synthetic_sources={},
                  evoaug=EVO, enformer_repo=here(old['enformer_repo']),
                  model_paths={k: here(v) for k, v in old['model_paths'].items()},
                  hyperparameters={m: {t: {k: old['hyperparameters'][m][t][k] for k in ('learning_rate', 'batch_size', 'precision')}
                                       for t in TASKS} for m in MODELS},
                  protocol=dict(
                      purpose='Equal-number control for Fig. 2d: every method adds 100 generated sequences',
                      source_manifest=str(SOURCE), source_manifest_sha256=digest(SOURCE),
                      rows_per_arm=ROWS, per_label=ROWS // 2, subset_seeds=list(SEEDS),
                      subset_rule='random.Random(seed).sample of 50 per label from the 27,000 rows of the generator and '
                                  'task used in the 27,000-comparison, then one shuffle with the same generator',
                      llm_rows='the 100 LLM sequences of Fig. 2a, one set per task',
                      training='trainers, hyperparameters, folds, cleaned real folds, validation and test sets of the '
                               '27,000-comparison; training seed 42; validation MCC selects the weights',
                      environment='NVIDIA L20, .venv_promoter_flipped_l20 / .venv_alphagenome_l20, no containers '
                                  '(the 27,000-comparison ran in PPU containers)'))
    for path in config['model_paths'].values():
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
        real = read_rows(base / 'real_kfold_pool.csv', LENGTHS[task])
        test = read_rows(base / 'test.csv', LENGTHS[task])
        forbidden = {s for s, y in real} | {s for s, y in test}

        def register(arm, path, extra):
            rows = read_rows(path, LENGTHS[task])
            sequences = {s for s, y in rows}
            if len(rows) != ROWS or len(sequences) != ROWS or sum(y for s, y in rows) != ROWS // 2 or sequences & forbidden:
                raise ValueError(f'Invalid {ROWS}-row set: {path}')
            config['synthetic_sources'][f'{arm}/{task}'] = dict(path=str(path), sha256=digest(path), rows=ROWS,
                                                               label_counts={'0': ROWS // 2, '1': ROWS // 2}, **extra)

        register(LLM, base / 'synthetic_train.csv', dict(kind='LLM sequences of Fig. 2a'))
        for generator in GENERATORS:
            source = old['synthetic_sources'][f'{generator}/{task}']
            pool = read_rows(checked(here(source['path']), source['sha256']), LENGTHS[task])
            assert len(pool) == 27000
            for seed in SEEDS:
                rng = random.Random(seed)
                chosen = [i for label in (0, 1) for i in rng.sample([i for i, (s, y) in enumerate(pool) if y == label], ROWS // 2)]
                rng.shuffle(chosen)
                destination = output / 'data' / generator / task / f'seed_{seed}' / f'synthetic_{ROWS}.csv'
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['sequence', 'label'])
                    writer.writerows(pool[i] for i in chosen)
                register(f'{generator}_seed{seed}', destination,
                         dict(kind='random draw from the 27,000 rows of the 27,000-comparison', pool=here(source['path']),
                              pool_sha256=source['sha256'], subset_seed=seed, sampled_indices=chosen))
    jobs = []
    groups = [[a for a in arms() if a[2] in (None, SEEDS[0])]] + [[a for a in arms() if a[2] == s] for s in SEEDS[1:]]
    for group in groups:                       # LLMAD + first draw of every generator, then the second and third draw
        for model in MODELS:
            for task in TASKS:
                for arm, method, seed in group:
                    for fold in FOLDS:
                        hp = config['hyperparameters'][model][task]
                        jobs.append(dict(id=f'{model}/{arm}/{task}/fold_{fold}', model=model, method=method, arm=arm,
                                         subset_seed=seed, task=task, fold=fold, hp_id='historical_llm100_best',
                                         learning_rate=hp['learning_rate'], batch_size=hp['batch_size'],
                                         precision=hp['precision'], gradient_accumulation_steps=1, num_devices=1))
    assert len(jobs) == len({j['id'] for j in jobs}) == len(MODELS) * len(TASKS) * len(FOLDS) * len(arms()) == 800
    if smoke:                                  # one LLMAD job per model, the task with its largest batch (memory check)
        picked = []
        for model in MODELS:
            task = max(TASKS, key=lambda t: (config['hyperparameters'][model][t]['batch_size'], LENGTHS[t]))
            picked.append(next(j for j in jobs if j['model'] == model and j['task'] == task and j['arm'] == LLM and j['fold'] == 1))
        jobs = picked
    config['jobs'] = jobs
    names = ['comparison_27000_common.py', 'train_comparison_27000_torch.py', 'train_comparison_27000_alphagenome.py',
             'train_comparison_100_cv4.py', 'run_comparison_100_cv4.py', 'train_enformer_nt_gb_onefold.py',
             'train_alphagenome_nt_kfold_ppu.py']
    files = [SCRIPTS / name for name in names] + [ROOT / 'compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py']
    config['code_sha256'] = {str(p): digest(p) for p in files}        # checked again before every job
    config['code_equal_to_source_manifest'] = {str(p): old['code_sha256'].get(str(p).replace(str(ROOT), SOURCE_ROOT)) == digest(p)
                                               for p in files}
    config['runner'] = dict(path=str(Path(__file__).resolve()), sha256_at_prepare=digest(__file__))
    write_json(manifest, config)
    print(json.dumps(dict(output=str(output), jobs=len(jobs), smoke=smoke,
                          code_changed=[p for p, same in config['code_equal_to_source_manifest'].items() if not same])), flush=True)


def load_job(manifest, job_id):
    """Data of one job, as comparison_27000_common.load_job, with 100 generated rows instead of 27,000."""
    c = json.loads(Path(manifest).read_text())
    for path, sha in c['code_sha256'].items():
        checked(path, sha)
    matches = [j for j in c['jobs'] if j['id'] == job_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown/duplicate job {job_id}')
    j = matches[0]
    assert j['model'] in MODELS and j['fold'] in FOLDS and j['method'] != 'EvoAug'
    assert c['gradient_accumulation_steps'] == j['gradient_accumulation_steps'] == 1
    assert j['num_devices'] == 1 and c['save_checkpoints'] is False
    t = j['task']
    ref = c['real_references'][t]
    base = Path(ref['path'])
    for name, sha in ref['sha256'].items():
        checked(base / name, sha)
    real = read_rows(base / 'real_kfold_pool.csv', LENGTHS[t])
    test = read_rows(base / 'test.csv', LENGTHS[t])
    refsplit = c['split_manifests'][t]
    split = json.loads(checked(refsplit['path'], refsplit['sha256']).read_text())['folds'][str(j['fold'])]
    ti, vi = split['train_indices'], split['validation_indices']
    assert len(real) == 30000 and len(ti) == 27000 and len(vi) == 3000 and sorted(ti + vi) == list(range(30000))
    forbidden = {real[i][0] for i in vi} | {s for s, y in test}
    ci = [i for i in ti if real[i][0] not in forbidden]
    assert ci == c['clean_folds'][t][str(j['fold'])]['train_indices']        # the cleaned fold of the 27,000-comparison
    train, valid = [real[i] for i in ci], [real[i] for i in vi]
    source = c['synthetic_sources'][f"{j['arm']}/{t}"]
    synthetic = read_rows(checked(source['path'], source['sha256']), LENGTHS[t])
    sequences = {s for s, y in synthetic}
    assert len(synthetic) == len(sequences) == ROWS and sum(y for s, y in synthetic) == ROWS // 2
    assert not sequences & ({s for s, y in real} | {s for s, y in test})
    audit = dict(real_train_rows=len(train), synthetic_rows=len(synthetic), train_rows=len(train) + len(synthetic),
                 validation_rows=len(valid), test_rows=len(test), nominal_real_train_rows=27000,
                 real_reference=ref, split_reference=refsplit,
                 synthetic_reference={k: v for k, v in source.items() if k != 'sampled_indices'},
                 train_exact_matches_to_valid_test_removed=len(ti) - len(ci),
                 generated_data_in_validation=False, generated_data_in_test=False,
                 total_folds=10, selected_folds=list(FOLDS), fold=j['fold'], arm=j['arm'], smoke=c['smoke'])
    if c['smoke']:
        train, valid, test = balanced(train, 2 * j['batch_size']), balanced(valid, 16), balanced(test, 16)
        synthetic = balanced(synthetic, min(j['batch_size'], ROWS))
        audit.update(real_train_rows=len(train), synthetic_rows=len(synthetic), train_rows=len(train) + len(synthetic),
                     validation_rows=len(valid), test_rows=len(test))
    return c, j, train, valid, test, synthetic, audit


def run_job(output, job_id):
    """One job on the single visible GPU, through the unmodified trainer of the 27,000-comparison."""
    manifest = output / 'experiment.json'
    job = next(j for j in json.loads(manifest.read_text())['jobs'] if j['id'] == job_id)
    if job['model'] == 'alphagenome':
        import train_comparison_27000_alphagenome as core
    else:
        import train_comparison_27000_torch as core
    core.load_job = load_job                    # the only replaced piece: which generated rows are appended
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


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def memory_units(job):
    return 2 if (job['model'], job['task']) in WHOLE_GPU else 1


def status(output, config, sha, quiet=False):
    counts, rows = Counter(), []
    per_model = defaultdict(Counter)
    for job in config['jobs']:
        if valid_result(output, job, sha):
            state = 'complete'
        elif claim_dir(output, job).exists():
            info = claim_dir(output, job) / 'claim.json'
            c = json.loads(info.read_text()) if info.exists() else {}
            state = 'failed' if (claim_dir(output, job) / 'failed.json').exists() else 'running'
            rows.append((job['id'], state, c.get('host'), c.get('gpu')))
        else:
            state = 'pending'
        counts[state] += 1
        per_model[job['model']][state] += 1
    if not quiet:
        print(json.dumps({'total': len(config['jobs']), **counts}), flush=True)
        print(json.dumps({m: dict(c) for m, c in per_model.items()}), flush=True)
        for row in rows:
            if row[1] == 'failed':
                print('  ', *row, flush=True)
    return counts


def mean_sem(values):
    values = list(values)
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None)


def aggregate(output, config, sha):
    """fold_results.csv (every finished job), arm_summary.csv (mean over folds per arm), comparison.csv (per model
    and task: LLMAD against every generator, the generator value being the mean over its three draws)."""
    results = {job['id']: r for job in config['jobs'] if (r := valid_result(output, job, sha))}
    folds = []
    for job in config['jobs']:
        if job['id'] in results:
            r = results[job['id']]
            last = r['final_training'][-1]
            folds.append(dict(model=job['model'], task=job['task'], arm=job['arm'], method=job['method'],
                              subset_seed=job['subset_seed'], fold=job['fold'], test_mcc=r['test']['mcc'],
                              validation_mcc=r['validation']['mcc'], selected_epoch=last.get('selected_epoch'),
                              epochs_completed=last.get('epochs_completed'), minutes=r['elapsed_seconds'] / 60))
    write_csv(output / 'fold_results.csv', folds)
    value = {(f['model'], f['task'], f['arm'], f['fold']): f['test_mcc'] for f in folds}
    summary, comparison = [], []
    for model in MODELS:
        for task in TASKS:
            arm_mean = {}
            for arm, method, seed in arms():
                got = [value[model, task, arm, fold] for fold in FOLDS if (model, task, arm, fold) in value]
                mean, sem = mean_sem(got)
                summary.append(dict(model=model, task=task, arm=arm, method=method, subset_seed=seed, folds=len(got),
                                    complete=len(got) == len(FOLDS), test_mcc_mean=mean, test_mcc_sem=sem))
                if len(got) == len(FOLDS):
                    arm_mean[arm] = mean
            for generator in GENERATORS:
                draws = [f'{generator}_seed{s}' for s in SEEDS]
                done = [a for a in draws if a in arm_mean]
                row = dict(model=model, task=task, generator=generator, draws_complete=len(done),
                           llmad_test_mcc=arm_mean.get(LLM),
                           generator_test_mcc_mean_of_draws=statistics.mean(arm_mean[a] for a in done) if done else None,
                           generator_test_mcc_sd_of_draws=statistics.stdev(arm_mean[a] for a in done) if len(done) > 1 else None,
                           **{f'generator_seed{s}': arm_mean.get(f'{generator}_seed{s}') for s in SEEDS})
                if LLM in arm_mean and done:
                    # paired by fold: LLMAD minus the mean of the finished draws of the same fold
                    deltas = [value[model, task, LLM, fold] - statistics.mean(value[model, task, a, fold] for a in done)
                              for fold in FOLDS]
                    row['llmad_minus_generator'], row['paired_sem_over_folds'] = mean_sem(deltas)
                    row['draws_below_llmad'] = sum(arm_mean[a] < arm_mean[LLM] for a in done)
                comparison.append(row)
    write_csv(output / 'arm_summary.csv', summary)
    write_csv(output / 'comparison.csv', comparison)
    return comparison


def write_csv(path, rows):
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with Path(path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def worker(output, config, sha, args):
    (output / 'claims').mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    (output / 'jax_compilation_cache').mkdir(exist_ok=True)
    for job in config['jobs']:
        path = claim_dir(output, job)
        if not path.exists() or valid_result(output, job, sha):
            continue
        info = path / 'claim.json'
        c = json.loads(info.read_text()) if info.exists() else {}
        if (path / 'failed.json').exists():
            if args.retry_failed:
                shutil.rmtree(path)
        elif args.reclaim_dead and c.get('host') == HOST and c.get('pid') and not pid_alive(c['pid']):
            shutil.rmtree(path)
    order = config['jobs']                     # prepared order: first draw of every arm, cheapest model first
    used = {g: 0 for g in args.gpus}
    capacity = args.slots_per_gpu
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
            units = min(memory_units(job), capacity)
            if used[gpu] + units > capacity or claim_dir(output, job).exists() or valid_result(output, job, sha):
                continue
            try:
                os.mkdir(claim_dir(output, job))
            except FileExistsError:
                continue
            logfile = output / 'logs' / (job['id'].replace('/', '__') + '.log')
            handle = logfile.open('a', buffering=1)
            command = [str(PYTHON.get(job['model'], DEFAULT_PYTHON)), '-u', str(Path(__file__).resolve()), 'job',
                       '--job-id', job['id']] + (['--smoke'] if config['smoke'] else [])
            handle.write(json.dumps(dict(event='launch', time=time.time(), host=HOST, gpu=gpu, command=command)) + '\n')
            proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **ENV, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                    stdout=handle, stderr=subprocess.STDOUT)
            write_json(claim_dir(output, job) / 'claim.json', dict(job=job['id'], host=HOST, gpu=gpu, pid=proc.pid,
                                                                    units=units, started_at=time.time(), log=str(logfile)))
            active[job['id']] = (proc, job, gpu, claim_dir(output, job), handle, units)
            used[gpu] += units
            log(event='launch', job=job['id'], gpu=gpu, pid=proc.pid, units=units)
            time.sleep(5)
            return True
        return False

    last_summary = time.time()
    while True:
        for key, (proc, job, gpu, path, handle, units) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            used[gpu] -= units
            del active[key]
            if valid_result(output, job, sha):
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
                launched = any(try_launch(g) for g in args.gpus if used[g] < capacity)
            if not active:
                break
        if time.time() - last_summary > 1800:
            try:
                aggregate(output, config, sha)
            except Exception as error:          # a summary problem must not stop the queue
                log(event='summary_failed', detail=f'{type(error).__name__}: {error}')
            last_summary = time.time()
        time.sleep(10)
    counts = status(output, config, sha, quiet=True)
    aggregate(output, config, sha)
    log(event='host_finished', counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('prepare', 'worker', 'job', 'status', 'aggregate'))
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--slots-per-gpu', type=int, default=2)
    parser.add_argument('--job-id')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--reclaim-dead', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    output = SMOKE_OUT if args.smoke else OUT
    if args.mode == 'prepare':
        prepare(output, args.smoke)
        return
    if args.mode == 'job':
        run_job(output, args.job_id)
        return
    manifest = output / 'experiment.json'
    config = json.loads(manifest.read_text())
    for path, expected in config['code_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Code changed since preparation: {path}')
    sha = digest(manifest)
    if args.mode == 'status':
        status(output, config, sha)
    elif args.mode == 'aggregate':
        for row in aggregate(output, config, sha):
            print(json.dumps(row), flush=True)
        status(output, config, sha)
    else:
        if not args.gpus:
            parser.error('--gpus is required')
        worker(output, config, sha, args)


if __name__ == '__main__':
    main()
