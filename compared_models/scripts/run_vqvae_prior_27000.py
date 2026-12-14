#!/usr/bin/env python3
"""VQ-VAE arm of the method comparison (Fig. 2d) redone the way the VQ-VAE paper generates samples.

The 27,000-comparison (outputs/comparison_27000_random90_cv10_20260920) used "VQ-VAE" sequences that were decoder
reconstructions of real sequences, from generators trained on a random 27,000-row subset that was not split by fold
(about 80% of every validation fold had a reconstruction in its training set). Here:

  * the generator is vqvae_prior_generator.py: VQ-VAE, then an autoregressive prior on the discrete codes, and new
    sequences by sampling codes from the prior and decoding them (van den Oord et al., 2017);
  * one generator per task, fold and class, trained on the cleaned real training sequences of that fold only
    (10% of them held out to decide when to stop); validation folds and the test set are never seen by a generator;
  * as before: 15,000 candidates per class, 13,500 per class drawn at random = 27,000 sequences added to the real
    training fold.

Downstream training is the 27,000-comparison unchanged: the same trainers (train_comparison_27000_torch.py for DNABERT-2,
Enformer and NT-v2, train_comparison_27000_alphagenome.py for AlphaGenome), the same learning rate / batch size /
precision per model and task, the same 10-fold split and folds 1, 2, 6, 9, cleaned real training folds, validation folds
and test sets, training seed 42, weights selected on validation MCC, no checkpoints of downstream models.

20 generator jobs (5 tasks x 4 folds, both classes in one job) and 80 downstream jobs (4 models x 5 tasks x 4 folds);
a downstream job starts when the generator job of its task and fold is finished.

Multi-host: run the same worker command on every server (shared file system); a job is claimed by an atomic mkdir
under claims/. GPUs are shared with other queues, so a job is started on a GPU only if it fits: memory in use now, the
largest memory the equal-number queue (outputs/equal_number_100_cv10_20261117) can ask for on that GPU while the job
runs, and the memory of this queue's own jobs are added up (see Scheduler). A worker that is started while jobs of an
earlier worker are still running on its host takes them over; `kill -USR1 <worker pid>` stops a worker and leaves its
jobs running (SIGTERM stops the jobs too).

  python run_vqvae_prior_27000.py prepare [--smoke]
  python run_vqvae_prior_27000.py worker --gpus 0 1 2 3 [--slots-per-gpu 2] [--reclaim-dead] [--retry-failed] [--smoke]
  python run_vqvae_prior_27000.py worker --gpus 0 1 2 3 --dry-run      (prints what a worker would start, starts nothing)
  python run_vqvae_prior_27000.py status [--smoke]
  python run_vqvae_prior_27000.py aggregate
"""
import argparse
from collections import Counter, defaultdict, deque
import copy
import csv
import heapq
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
sys.path.insert(0, str(SCRIPTS))
from comparison_27000_common import EVO, LENGTHS, TASKS, balanced, checked, digest, read_rows, write_json  # noqa: E402

OUT = ROOT / 'outputs/vqvae_prior_perfold_27000_cv10_20261118'
SMOKE_OUT = ROOT / 'outputs/vqvae_prior_perfold_27000_cv10_smoke_20261118'
SOURCE = ROOT / 'outputs/comparison_27000_random90_cv10_20260920/experiment.json'   # prepared on another machine
SOURCE_ROOT = '/bmcp_lvm_fs/hun/mps/llm_enhance_downstream'                          # its checkout path
OTHER_QUEUE = ROOT / 'outputs/equal_number_100_cv10_20261117'                        # shares the GPUs, 2 jobs per GPU
FIG2D = ROOT / 'write_paper/fig2/results/fig2_method_comparison_data.csv'
MODELS = ('ntv2', 'dnabert2', 'enformer', 'alphagenome')        # longest jobs first
FOLDS = (1, 2, 6, 9)
METHOD, ARM = 'VQ-VAE', 'VQ-VAE-prior'
PYTHON = {'alphagenome': ROOT / '.venv_alphagenome_l20/bin/python'}
DEFAULT_PYTHON = ROOT / '.venv_promoter_flipped_l20/bin/python3'
ENV = dict(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
           PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='42', TOKENIZERS_PARALLELISM='false',
           TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', USE_TF='0', WANDB_DISABLED='true',
           XLA_PYTHON_CLIENT_PREALLOCATE='false', TF_CPP_MIN_LOG_LEVEL='2', NCCL_IB_DISABLE='1', NCCL_SOCKET_IFNAME='lo')
HOST = socket.gethostname()
# GPU memory per job in MiB: the largest process size seen in nvidia-smi for that model and task on 2026-11-18, with
# headroom (both queues use the same batch size and precision per model and task; the memory differs a lot between
# tasks, e.g. DNABERT-2 3 GB on enhancers and 16.8 GB on splice donors). 'model/*' stands for a task without a
# measurement and is the largest value of the model. Read off: NT-v2 8,238 (splice donors), 9,840 (H2AFZ), 9,855
# (H3K4me1), 8,436 (promoter, first minutes); DNABERT-2 2,970 (enhancers), 2,760 (promoter), 5,900 (H2AFZ), 15,200
# (H3K4me1), 16,760 (splice donors); Enformer 4,555-5,011; AlphaGenome 8,556 (enhancers), 16.7 GB in a smoke job;
# generator 3,470 reserved by PyTorch on a 1,000-bp task plus the CUDA context.
# <output>/memory_table.json ({"model/task": MiB}) overrides entries while the workers run.
MEMORY = {
    'generator/*': 4500,
    'enformer/*': 6000,
    'ntv2/*': 10000, 'ntv2/splice_sites_donors': 8400,
    'dnabert2/*': 17400, 'dnabert2/enhancers': 4500, 'dnabert2/promoter_all': 4500, 'dnabert2/H2AFZ': 8000,
    'dnabert2/H3K4me1': 16500, 'dnabert2/splice_sites_donors': 17400,
    'alphagenome/*': 17400, 'alphagenome/enhancers': 8800,
}
MARGIN = 1000
FOREIGN_WINDOW = 900        # seconds over which the largest memory of unknown processes on a GPU is remembered
WARMUP = 120                # seconds of observation before the first launch
OTHER_SLOTS = 22            # the equal-number queue: two jobs on each of the 11 GPUs
OTHER_FASTEST = 0.85        # its jobs are taken to need at least this fraction of the shortest finished run (model, task)
HORIZON_FACTOR = 2.5        # a job of this queue is taken to run at most this many times its expected minutes
GUARD_MINUTES = 30          # a job that no longer fits beside what the equal-number queue can start this soon is stopped
GUARD_MARGIN = 300
LARGE_JOB = 10300          # MiB: GPU memory - MARGIN - two of the largest equal-number jobs (2 x 17,400)
OOM_COOLDOWN = 900          # seconds before a job that ran out of memory is started again
# Median minutes of the VQ-VAE jobs of the 27,000-comparison (PPU hardware); only used to start long jobs first.
EXPECTED_MINUTES = dict(
    ntv2=dict(splice_sites_donors=700, H3K4me1=277, H2AFZ=196, promoter_all=134, enhancers=88),
    alphagenome=dict(H2AFZ=165, splice_sites_donors=121, H3K4me1=86, promoter_all=67, enhancers=62),
    enformer=dict(splice_sites_donors=103, enhancers=98, H3K4me1=74, promoter_all=58, H2AFZ=38),
    dnabert2=dict(H2AFZ=96, enhancers=85, H3K4me1=72, splice_sites_donors=62, promoter_all=46))
OOM_MARKS = ('out of memory', 'RESOURCE_EXHAUSTED', 'CUDNN_STATUS_ALLOC_FAILED', 'CUBLAS_STATUS_ALLOC_FAILED')
MAX_ATTEMPTS = 3


def here(path):
    return str(path).replace(SOURCE_ROOT, str(ROOT))


def generator_dir(output, task, fold):
    return output / 'generators' / task / f'fold_{fold}'


def prepare(output, smoke):
    import vqvae_prior_generator as generator
    manifest = output / 'experiment.json'
    if manifest.exists():
        raise SystemExit('Already prepared; refusing to overwrite the experiment manifest')
    old = json.loads(SOURCE.read_text())
    generator_config = copy.deepcopy(generator.CONFIG)
    if smoke:
        generator_config['vqvae'].update(max_steps=1000)
        generator_config['prior'].update(max_epochs=3)
        generator_config['sampling'].update(candidates_per_label=400, sample_batch=400)
        generator_config['selection'].update(rows=600, per_label=300)
    config = dict(version=1, seed=42, total_folds=10, selected_fold_numbers=list(FOLDS), smoke=smoke,
                  gradient_accumulation_steps=1, save_checkpoints=False, full_parameter_finetuning=True,
                  real_references={}, split_manifests={}, clean_folds=old['clean_folds'], evoaug=EVO,
                  enformer_repo=here(old['enformer_repo']),
                  model_paths={k: here(v) for k, v in old['model_paths'].items()},
                  hyperparameters={m: {t: {k: old['hyperparameters'][m][t][k] for k in ('learning_rate', 'batch_size', 'precision')}
                                       for t in TASKS} for m in MODELS},
                  generator=generator_config,
                  protocol=dict(
                      purpose='VQ-VAE arm of Fig. 2d with sequences sampled from a learned prior (VQ-VAE paper), '
                              'generators trained per fold',
                      source_manifest=str(SOURCE), source_manifest_sha256=digest(SOURCE),
                      generator='vqvae_prior_generator.py: one VQ-VAE and one autoregressive prior per task, fold and class, '
                                'trained on the cleaned real training rows of that fold; 10% of them held out for stopping',
                      generator_sees_validation_fold=False, generator_sees_test_set=False,
                      synthetic='15,000 candidates per class, 13,500 per class drawn with random.Random(42) = 27,000 rows',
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
    generators = [dict(id=f'generator/{task}/fold_{fold}', stage='generator', task=task, fold=fold,
                       seed=42 + 1000 * fold + 10000 * number)
                  for fold in FOLDS for number, task in enumerate(TASKS)]
    jobs = []
    for model in MODELS:
        for fold in FOLDS:
            for task in TASKS:
                hp = config['hyperparameters'][model][task]
                jobs.append(dict(id=f'{model}/{ARM}/{task}/fold_{fold}', stage='downstream', model=model, method=METHOD,
                                 arm=ARM, task=task, fold=fold, hp_id='historical_llm100_best',
                                 learning_rate=hp['learning_rate'], batch_size=hp['batch_size'],
                                 precision=hp['precision'], gradient_accumulation_steps=1, num_devices=1))
    assert len(jobs) == len({j['id'] for j in jobs}) == 80 and len(generators) == 20
    jobs.sort(key=lambda j: -EXPECTED_MINUTES[j['model']][j['task']])          # stable: long jobs first
    generators.sort(key=lambda g: -LENGTHS[g['task']])                        # long sequences take longest
    if smoke:                                  # one generator and one downstream job per model on it
        generators = [g for g in generators if g['task'] == 'promoter_all' and g['fold'] == 1]
        jobs = [j for j in jobs if j['task'] == 'promoter_all' and j['fold'] == 1]
    config['generator_jobs'], config['jobs'] = generators, jobs
    names = ['comparison_27000_common.py', 'train_comparison_27000_torch.py', 'train_comparison_27000_alphagenome.py',
             'train_comparison_100_cv4.py', 'run_comparison_100_cv4.py', 'train_enformer_nt_gb_onefold.py',
             'train_alphagenome_nt_kfold_ppu.py', 'vqvae_prior_generator.py']
    files = [SCRIPTS / name for name in names] + [ROOT / 'compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py']
    config['code_sha256'] = {str(p): digest(p) for p in files}        # checked again before every job
    config['code_equal_to_source_manifest'] = {str(p): old['code_sha256'].get(str(p).replace(str(ROOT), SOURCE_ROOT)) == digest(p)
                                               for p in files if p.name != 'vqvae_prior_generator.py'}
    config['runner'] = dict(path=str(Path(__file__).resolve()), sha256_at_prepare=digest(__file__))
    write_json(manifest, config)
    print(json.dumps(dict(output=str(output), generator_jobs=len(generators), jobs=len(jobs), smoke=smoke,
                          code_changed=[p for p, same in config['code_equal_to_source_manifest'].items() if not same])), flush=True)


def fold_data(c, task, fold):
    """Real pool, test set, cleaned training indices and validation indices of one task and fold."""
    ref = c['real_references'][task]
    base = Path(ref['path'])
    for name, sha in ref['sha256'].items():
        checked(base / name, sha)
    real = read_rows(base / 'real_kfold_pool.csv', LENGTHS[task])
    test = read_rows(base / 'test.csv', LENGTHS[task])
    refsplit = c['split_manifests'][task]
    split = json.loads(checked(refsplit['path'], refsplit['sha256']).read_text())['folds'][str(fold)]
    ti, vi = split['train_indices'], split['validation_indices']
    assert len(real) == 30000 and len(ti) == 27000 and len(vi) == 3000 and sorted(ti + vi) == list(range(30000))
    forbidden = {real[i][0] for i in vi} | {s for s, y in test}
    ci = [i for i in ti if real[i][0] not in forbidden]
    assert ci == c['clean_folds'][task][str(fold)]['train_indices']          # the cleaned fold of the 27,000-comparison
    return real, test, ti, ci, vi, ref, refsplit


def load_manifest(manifest, job_id, key):
    c = json.loads(Path(manifest).read_text())
    for path, sha in c['code_sha256'].items():
        checked(path, sha)
    matches = [j for j in c[key] if j['id'] == job_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown/duplicate job {job_id}')
    return c, matches[0]


def run_generator(output, job_id):
    """Train the two class generators of one task and fold on that fold's real training rows and write 27,000 rows."""
    import torch
    import vqvae_prior_generator as generator
    manifest = output / 'experiment.json'
    c, job = load_manifest(manifest, job_id, 'generator_jobs')
    directory = generator_dir(output, job['task'], job['fold'])
    if (directory / 'result.json').exists():
        raise FileExistsError('Completed generator result exists')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU is required')
    real, test, ti, ci, vi, ref, refsplit = fold_data(c, job['task'], job['fold'])
    train_rows = [real[i] for i in ci]
    validation = {real[i][0] for i in vi}
    assert not validation & {s for s, y in train_rows}                       # the generator never sees the validation fold
    if c['smoke']:
        train_rows = balanced(train_rows, 2000)
    started = time.time()

    def log(**event):
        print(json.dumps(dict(event, job=job_id, elapsed_seconds=round(time.time() - started, 1))), flush=True)
    info = generator.generate_fold(train_rows, {s for s, y in real} | {s for s, y in test}, directory, c['generator'],
                                   torch.device('cuda', 0), job['seed'], log)
    synthetic = read_rows(directory / 'synthetic_27000.csv', LENGTHS[job['task']])
    rows = c['generator']['selection']['rows']
    sequences = {s for s, y in synthetic}
    assert len(synthetic) == len(sequences) == rows and sum(y for s, y in synthetic) == rows // 2
    assert not sequences & ({s for s, y in real} | {s for s, y in test})
    write_json(directory / 'result.json', dict(
        job=job, experiment_sha256=digest(manifest), generator_training_rows=len(train_rows),
        generator_training_label_counts=dict(Counter(str(y) for s, y in train_rows)),
        validation_rows_in_generator_training=0, test_rows_in_generator_training=0,
        synthetic=dict(path=str(directory / 'synthetic_27000.csv'), sha256=digest(directory / 'synthetic_27000.csv'),
                       rows=rows, label_counts={'0': rows // 2, '1': rows // 2}),
        candidates=dict(path=str(directory / 'candidates_30000.csv'), sha256=digest(directory / 'candidates_30000.csv')),
        elapsed_seconds=time.time() - started, completed_at=time.time(), host=HOST,
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), smoke=c['smoke'], **info))
    log(event='generator_complete')


def load_job(manifest, job_id):
    """Data of one downstream job, as comparison_27000_common.load_job, with the generated rows of this job's fold."""
    c, j = load_manifest(manifest, job_id, 'jobs')
    assert j['model'] in MODELS and j['fold'] in FOLDS and j['method'] == METHOD
    assert c['gradient_accumulation_steps'] == j['gradient_accumulation_steps'] == 1
    assert j['num_devices'] == 1 and c['save_checkpoints'] is False
    t = j['task']
    real, test, ti, ci, vi, ref, refsplit = fold_data(c, t, j['fold'])
    train, valid = [real[i] for i in ci], [real[i] for i in vi]
    produced = json.loads((generator_dir(Path(manifest).parent, t, j['fold']) / 'result.json').read_text())
    assert produced['experiment_sha256'] == digest(manifest) and produced['job']['task'] == t and produced['job']['fold'] == j['fold']
    source = produced['synthetic']
    synthetic = read_rows(checked(source['path'], source['sha256']), LENGTHS[t])
    rows = c['generator']['selection']['rows']
    sequences = {s for s, y in synthetic}
    assert len(synthetic) == len(sequences) == rows and sum(y for s, y in synthetic) == rows // 2
    assert not sequences & ({s for s, y in real} | {s for s, y in test})
    audit = dict(real_train_rows=len(train), synthetic_rows=len(synthetic), train_rows=len(train) + len(synthetic),
                 validation_rows=len(valid), test_rows=len(test), nominal_real_train_rows=27000,
                 real_reference=ref, split_reference=refsplit, synthetic_reference=source,
                 train_exact_matches_to_valid_test_removed=len(ti) - len(ci),
                 generated_data_in_validation=False, generated_data_in_test=False,
                 generator_scope='per fold: VQ-VAE and prior trained on the cleaned real training rows of this fold only',
                 total_folds=10, selected_folds=list(FOLDS), fold=j['fold'], arm=j['arm'], smoke=c['smoke'])
    if c['smoke']:
        train, valid, test = balanced(train, 2 * j['batch_size']), balanced(valid, 16), balanced(test, 16)
        synthetic = balanced(synthetic, min(j['batch_size'], rows))
        audit.update(real_train_rows=len(train), synthetic_rows=len(synthetic), train_rows=len(train) + len(synthetic),
                     validation_rows=len(valid), test_rows=len(test))
    return c, j, train, valid, test, synthetic, audit


def run_job(output, job_id):
    """One job on the single visible GPU; downstream jobs go through the unmodified trainer of the 27,000-comparison."""
    manifest = output / 'experiment.json'
    if job_id.startswith('generator/'):
        directory = output / 'generators' / Path(*job_id.split('/')[1:])
        try:
            run_generator(output, job_id)
        except Exception as error:
            write_json(directory / 'failure.json', dict(error_type=type(error).__name__, detail=str(error),
                                                        traceback=traceback.format_exc(), host=HOST))
            raise
        return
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
        if job['stage'] == 'generator':
            directory = generator_dir(output, job['task'], job['fold'])
            r = json.loads((directory / 'result.json').read_text())
            if r['job'] != job or r['experiment_sha256'] != sha or not (directory / 'synthetic_27000.csv').exists():
                return None
            return r
        r = json.loads((output / 'runs' / job['id'] / 'result.json').read_text())
        if r['job'] != job or r['experiment_sha256'] != sha:
            return None
        if not all(math.isfinite(float(r[s]['mcc'])) for s in ('test', 'validation')):
            return None
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None


def all_jobs(config):
    return config['generator_jobs'] + config['jobs']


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


def footprint(model, task):
    return MEMORY.get(f'{model}/{task}', MEMORY[f'{model}/*'])


def job_memory(job):
    return footprint('generator' if job['stage'] == 'generator' else job['model'], job['task'])


def load_memory_overrides(output):
    path = output / 'memory_table.json'
    if path.exists():
        try:
            MEMORY.update({key: int(value) for key, value in json.loads(path.read_text()).items()})
        except (OSError, ValueError, AttributeError):
            pass


def status(output, config, sha, quiet=False):
    counts, rows = Counter(), []
    groups = defaultdict(Counter)
    finished_generators = {(j['task'], j['fold']) for j in config['generator_jobs'] if valid_result(output, j, sha)}
    for job in all_jobs(config):
        if valid_result(output, job, sha):
            state = 'complete'
        elif claim_dir(output, job).exists():
            info = claim_dir(output, job) / 'claim.json'
            c = json.loads(info.read_text()) if info.exists() else {}
            state = 'failed' if (claim_dir(output, job) / 'failed.json').exists() else 'running'
            rows.append((job['id'], state, c.get('host'), c.get('gpu')))
        elif job['stage'] == 'downstream' and (job['task'], job['fold']) not in finished_generators:
            state = 'waiting_for_generator'
        else:
            state = 'pending'
        counts[state] += 1
        groups['generator' if job['stage'] == 'generator' else job['model']][state] += 1
    if not quiet:
        print(json.dumps({'total': len(all_jobs(config)), **counts}), flush=True)
        print(json.dumps({m: dict(c) for m, c in groups.items()}), flush=True)
        for row in rows:
            print('  ', *row, flush=True)
    return counts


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
    """fold_results.csv, summary.csv (per model and task, next to the earlier reconstruction-based VQ-VAE of the
    27,000-comparison and the LLMAD value of Fig. 2d), task_summary.csv (four-model means) and generator_summary.csv."""
    folds, value = [], {}
    for job in config['jobs']:
        r = valid_result(output, job, sha)
        if r:
            last = r['final_training'][-1]
            value[job['model'], job['task'], job['fold']] = r['test']['mcc']
            folds.append(dict(model=job['model'], task=job['task'], fold=job['fold'], test_mcc=r['test']['mcc'],
                              validation_mcc=r['validation']['mcc'], selected_epoch=last.get('selected_epoch'),
                              epochs_completed=last.get('epochs_completed'), minutes=r['elapsed_seconds'] / 60))
    write_csv(output / 'fold_results.csv', folds)
    old = {}
    for model in MODELS:
        for task in TASKS:
            for method in ('VQ-VAE', 'DDIM', 'WGAN'):
                for fold in FOLDS:
                    path = SOURCE.parent / 'runs' / model / method / task / f'fold_{fold}' / 'result.json'
                    if path.exists():
                        old[model, task, method, fold] = json.loads(path.read_text())['test']['mcc']
    names = dict(dnabert2='DNABERT-2', enformer='Enformer', ntv2='NT-v2', alphagenome='AlphaGenome')
    llmad = {}
    if FIG2D.exists():
        with FIG2D.open() as stream:
            for row in csv.DictReader(stream):
                if row['method'] == 'Real + LLM':
                    llmad[row['model'], row['task']] = float(row['mean_mcc'])
    summary, tasks = [], []
    for task in TASKS:
        cell = {}
        for model in MODELS:
            got = [value[model, task, f] for f in FOLDS if (model, task, f) in value]
            mean, sem = mean_sem(got)
            row = dict(model=model, task=task, folds=len(got), complete=len(got) == len(FOLDS),
                       vqvae_prior_test_mcc_mean=mean, vqvae_prior_test_mcc_sem=sem)
            for method in ('VQ-VAE', 'DDIM', 'WGAN'):
                previous = [old[model, task, method, f] for f in FOLDS if (model, task, method, f) in old]
                row[f'comparison_27000_{method}_mean'] = statistics.mean(previous) if len(previous) == len(FOLDS) else None
            row['llmad_fig2d'] = llmad.get((names[model], task))
            if len(got) == len(FOLDS):
                deltas = [value[model, task, f] - old[model, task, 'VQ-VAE', f] for f in FOLDS if (model, task, 'VQ-VAE', f) in old]
                row['new_minus_reconstruction_vqvae'], row['paired_sem_over_folds'] = mean_sem(deltas)
                if row['llmad_fig2d'] is not None:
                    row['llmad_minus_new_vqvae'] = row['llmad_fig2d'] - mean
                cell[model] = row
            summary.append(row)
        if len(cell) == len(MODELS):
            entry = dict(task=task, vqvae_prior=statistics.mean(r['vqvae_prior_test_mcc_mean'] for r in cell.values()))
            for method in ('VQ-VAE', 'DDIM', 'WGAN'):
                entry[f'comparison_27000_{method}'] = statistics.mean(r[f'comparison_27000_{method}_mean'] for r in cell.values())
            if all(r['llmad_fig2d'] is not None for r in cell.values()):
                entry['llmad_fig2d'] = statistics.mean(r['llmad_fig2d'] for r in cell.values())
            tasks.append(entry)
    write_csv(output / 'summary.csv', summary)
    write_csv(output / 'task_summary.csv', tasks)
    generators = []
    for job in config['generator_jobs']:
        r = valid_result(output, job, sha)
        if r:
            for label, info in r['labels'].items():
                generators.append(dict(
                    task=job['task'], fold=job['fold'], label=label, training_rows=info['train_rows'],
                    heldout_rows=info['heldout_rows'], vqvae_steps=info['vqvae']['steps'],
                    vqvae_selected_step=info['vqvae']['selected_step'],
                    heldout_reconstruction_accuracy=info['vqvae']['heldout']['accuracy'],
                    codes_used=info['vqvae']['heldout']['codes_used'], code_perplexity=info['vqvae']['heldout']['perplexity'],
                    prior_epochs=info['prior']['epochs'], prior_selected_epoch=info['prior']['selected_epoch'],
                    prior_heldout_nll=info['prior']['heldout_nll'], sampled=info['sampling']['sampled'],
                    rejected=info['sampling']['rejected_training_or_duplicate'],
                    generated_identity_median=info['identity']['generated_vs_generator_training']['median'],
                    generated_identity_max=info['identity']['generated_vs_generator_training']['max'],
                    real_heldout_identity_median=info['identity']['heldout_real_vs_generator_training']['median'],
                    minutes=r['elapsed_seconds'] / 60))
    write_csv(output / 'generator_summary.csv', generators)
    return summary


class Adopted:
    """A job that an earlier worker process on this host started; it is watched through /proc."""

    def __init__(self, pid, job_id):
        self.pid, self.job_id = pid, job_id

    def poll(self):
        try:
            if Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                return -1
            command = Path(f'/proc/{self.pid}/cmdline').read_bytes().decode(errors='replace')
            return None if self.job_id in command else -1
        except (OSError, IndexError):
            return -1

    def terminate(self):
        try:
            os.kill(self.pid, signal.SIGTERM)
        except OSError:
            pass


class Scheduler:
    """Decides whether a job fits on a GPU that other queues also use.

    Per GPU: memory in use now (nvidia-smi) = this queue's jobs + the equal-number queue's jobs + unknown processes.
    nvidia-smi does not show process ids of this container, so the split uses the table values (MEMORY): unknown =
    used - own table - equal-number table, and its largest value in the last FOREIGN_WINDOW seconds is kept (a job
    that is still loading uses less than its table value).

    The equal-number queue runs two jobs per GPU on OTHER_SLOTS slots and takes its jobs in a fixed order. For every
    job it has not started yet, a lower bound of the minutes until it can start is computed: every job is taken as
    OTHER_FASTEST times the shortest finished run of the same model and task, a running job as the rest of that
    time (zero if it already ran longer), and a slot without a running job as free now. Within
    the next m minutes the equal-number queue can therefore put on one GPU at most
        reserve(m) = 2 x the largest table memory among its jobs that can start within m minutes.
    A job of this queue with horizon h (HORIZON_FACTOR x its expected minutes) is started on a GPU if
        unknown + max(equal-number jobs on the GPU now, reserve(h)) + own jobs + new job + MARGIN <= GPU memory.
    """

    def __init__(self, gpus, ignore_other_queue=False):
        self.gpus, self.ignore, self.started = gpus, ignore_other_queue, time.time()
        self.history = {g: deque() for g in gpus}
        self.manifest, self.finished, self.shortest = None, set(), {}
        self.checked, self.running, self.schedule = 0.0, {g: 0 for g in gpus}, []
        self.state, self.total = {}, {}

    def smi(self):
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=60).stdout
        table = {}
        for line in out.strip().splitlines():
            index, used, total = (int(x) for x in line.split(','))
            table[index] = (used, total)
        return table

    def other_queue(self):
        """Table memory of the equal-number jobs running on each GPU of this host, and for its jobs that have not
        started: [(lower bound of the minutes until the job can start, table memory)]."""
        if self.ignore or not (OTHER_QUEUE / 'experiment.json').exists():
            return {g: 0 for g in self.gpus}, []
        if time.time() - self.checked < 60:
            return self.running, self.schedule
        if self.manifest is None:
            self.manifest = json.loads((OTHER_QUEUE / 'experiment.json').read_text())['jobs']
        running, pending, started = {g: 0 for g in self.gpus}, [], []
        for job in self.manifest:
            if job['id'] in self.finished:
                continue
            result = OTHER_QUEUE / 'runs' / job['id'] / 'result.json'
            if result.exists():
                try:
                    minutes = json.loads(result.read_text())['elapsed_seconds'] / 60
                except (OSError, ValueError, KeyError):
                    continue                    # being written; a finished job does not come back
                key = (job['model'], job['task'])
                self.shortest[key] = min(minutes, self.shortest.get(key, minutes))
                self.finished.add(job['id'])
                continue
            claim = OTHER_QUEUE / 'claims' / job['id'].replace('/', '__')
            if not claim.exists():
                pending.append(job)
            elif (claim / 'failed.json').exists() or (claim / 'done.json').exists():
                continue                        # a failed job is not started again by that queue's running workers
            elif not (claim / 'claim.json').exists():
                pending.append(job)             # being started right now, GPU not known yet
            else:
                try:
                    c = json.loads((claim / 'claim.json').read_text())
                except (OSError, ValueError):
                    pending.append(job)
                    continue
                if c.get('host') == HOST and c.get('pid') and not pid_alive(c['pid']):
                    continue                    # ended without a result
                started.append((job, c.get('started_at')))
                if c.get('host') == HOST and c.get('gpu') in running:
                    running[c['gpu']] += footprint(job['model'], job['task'])
        busy = []                               # lower bound of the minutes each running job still holds its slot
        for job, since in started:
            shortest = self.shortest.get((job['model'], job['task']))
            busy.append(max(0.0, OTHER_FASTEST * shortest - (time.time() - since) / 60) if shortest and since else 0.0)
        slots = sorted(busy)[:OTHER_SLOTS] + [0.0] * max(0, OTHER_SLOTS - len(busy))
        heapq.heapify(slots)
        schedule, fallback = [], {}
        for (model, _), minutes in self.shortest.items():
            fallback[model] = min(minutes, fallback.get(model, minutes))
        for job in pending:
            start = heapq.heappop(slots)
            schedule.append((start, footprint(job['model'], job['task'])))
            shortest = self.shortest.get((job['model'], job['task']), fallback.get(job['model'], 5.0))
            heapq.heappush(slots, start + OTHER_FASTEST * shortest)
        self.checked, self.running, self.schedule = time.time(), running, schedule
        return running, schedule

    def reserve(self, minutes):
        """Largest memory the equal-number queue can put on one GPU with jobs that can start within `minutes`."""
        return 2 * max((memory for start, memory in self.schedule if start <= minutes), default=0)

    def first_start(self, memory):
        """Lower bound of the minutes until the equal-number queue can start a job of at least `memory` MiB."""
        return min((start for start, need in self.schedule if need >= memory), default=None)

    def observe(self, own):
        """own: {gpu: table memory of this queue's running jobs}. Returns {gpu: memory left for this queue's jobs
        before the equal-number queue is counted} and {gpu: table memory of the equal-number jobs on it now}."""
        table, (running, _), now = self.smi(), self.other_queue(), time.time()
        free = {}
        for g in self.gpus:
            used, total = table[g]
            self.total[g] = total
            history = self.history[g]
            history.append((now, max(0, used - own[g] - running[g])))
            while history[0][0] < now - FOREIGN_WINDOW:
                history.popleft()
            unknown = max(v for _, v in history)
            free[g] = total - MARGIN - unknown - own[g]
            self.state[g] = dict(used=used, own=own[g], other_now=running[g], unknown=unknown, free=free[g])
        return free, running

    def summary(self):
        big = self.first_start(15000)
        return dict(other_pending=len(self.schedule), reserve={str(m): self.reserve(m) for m in (GUARD_MINUTES, 120, 240, 480, 100000)},
                    minutes_to_first_job_over_15000=None if big is None else round(big))

    def ready(self):
        return time.time() - self.started >= WARMUP


def horizon_minutes(job):
    """How long a job of this queue is assumed to run at most; the equal-number jobs that can start in this time are
    counted when the job is placed."""
    if job['stage'] == 'generator':
        return 120.0
    return HORIZON_FACTOR * EXPECTED_MINUTES[job['model']][job['task']]


def worker(output, config, sha, args):
    dry = args.dry_run
    if not dry:
        (output / 'claims').mkdir(parents=True, exist_ok=True)
        (output / 'logs').mkdir(exist_ok=True)
        (output / 'attempts').mkdir(exist_ok=True)
        (output / 'jax_compilation_cache').mkdir(exist_ok=True)
    load_memory_overrides(output)
    active, stop, planned = {}, [False], set()

    def log(**event):
        print(json.dumps(dict(event, time=time.time(), host=HOST)), flush=True)

    # Claims left by an earlier worker: failed ones are released on request, dead ones too, and jobs that are still
    # running on this host are taken over (the earlier worker may have been stopped without stopping its jobs).
    for job in all_jobs(config):
        path = claim_dir(output, job)
        if not path.exists() or valid_result(output, job, sha):
            continue
        info = path / 'claim.json'
        c = json.loads(info.read_text()) if info.exists() else {}
        if (path / 'failed.json').exists():
            if args.retry_failed and not dry:
                shutil.rmtree(path)
        elif c.get('host') == HOST and c.get('pid'):
            proc = Adopted(c['pid'], job['id'])
            if proc.poll() is None:
                if c.get('gpu') in args.gpus:
                    active[job['id']] = dict(proc=proc, job=job, gpu=c['gpu'], path=path, handle=None, adopted=True,
                                             logfile=Path(c.get('log') or output / 'logs' / (job['id'].replace('/', '__') + '.log')),
                                             launched=c.get('started_at', time.time()), preemptible='horizon_minutes' in c)
                    log(event='adopted', job=job['id'], gpu=c['gpu'], pid=c['pid'], preemptible='horizon_minutes' in c)
            elif args.reclaim_dead and not dry:
                shutil.rmtree(path)
    order = all_jobs(config)                   # generators first, then downstream jobs, longest expected first
    # NT-v2 on H3K4me1 goes last: its learning rate (5e-4, as in the 27,000-comparison) is being checked in
    # write_paper/supplement/fig2/ntv2_h3k4me1_lr_check and these four jobs may have to be repeated.
    order = sorted(order, key=lambda j: j.get('model') == 'ntv2' and j['task'] == 'H3K4me1')
    # A job above LARGE_JOB only fits while the equal-number queue is in a phase of small jobs, so it goes first when
    # there is room for it; the other jobs fit beside any pair of equal-number jobs and can run at any time.
    order = sorted(order, key=lambda j: job_memory(j) <= LARGE_JOB)
    scheduler = Scheduler(args.gpus, args.ignore_other_queue)
    generators_done = set()

    def own_memory(gpu, staying_only=False):
        return sum(job_memory(a['job']) for a in active.values()
                   if a['gpu'] == gpu and not (staying_only and a.get('preempted')))

    def count(gpu):
        return sum(1 for a in active.values() if a['gpu'] == gpu)

    def interrupt(signum, frame):
        stop[0] = True
        for a in active.values():
            a['proc'].terminate()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    detach = [False]

    def release(signum, frame):                # stop this worker, leave its jobs running for the next worker
        detach[0] = True
    signal.signal(signal.SIGUSR1, release)

    def generator_ready(job):
        key = (job['task'], job['fold'])
        if key not in generators_done:
            source = next(g for g in config['generator_jobs'] if (g['task'], g['fold']) == key)
            if valid_result(output, source, sha):
                generators_done.add(key)
        return key in generators_done

    def try_launch(gpu, free, other_now):
        for job in order:
            if job['id'] in planned or claim_dir(output, job).exists():
                continue
            need, horizon = job_memory(job), horizon_minutes(job)
            reserved = max(other_now, scheduler.reserve(horizon))
            if need > free - reserved:
                continue
            record = output / 'attempts' / (job['id'].replace('/', '__') + '.json')
            if record.exists() and time.time() - json.loads(record.read_text())['time'] < OOM_COOLDOWN:
                continue
            if job['stage'] == 'downstream' and not generator_ready(job):
                continue
            if valid_result(output, job, sha):
                continue
            state = dict(scheduler.state.get(gpu, {}), free=free, reserved=reserved, horizon_minutes=round(horizon))
            if dry:
                planned.add(job['id'])
                active[job['id']] = dict(proc=None, job=job, gpu=gpu, path=None, handle=None, adopted=False, logfile=None,
                                         launched=time.time(), preemptible=True)
                log(event='would_launch', job=job['id'], gpu=gpu, memory=need, gpu_state=state)
                return need
            try:
                os.mkdir(claim_dir(output, job))
            except FileExistsError:
                continue
            logfile = output / 'logs' / (job['id'].replace('/', '__') + '.log')
            handle = logfile.open('a', buffering=1)
            python = DEFAULT_PYTHON if job['stage'] == 'generator' else PYTHON.get(job['model'], DEFAULT_PYTHON)
            command = [str(python), '-u', str(Path(__file__).resolve()), 'job', '--job-id', job['id']] + (['--smoke'] if config['smoke'] else [])
            handle.write(json.dumps(dict(event='launch', time=time.time(), host=HOST, gpu=gpu, command=command, gpu_state=state)) + '\n')
            proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **ENV, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                    stdout=handle, stderr=subprocess.STDOUT)
            started = time.time()
            write_json(claim_dir(output, job) / 'claim.json', dict(job=job['id'], host=HOST, gpu=gpu, pid=proc.pid, memory=need,
                                                                    horizon_minutes=horizon, started_at=started, log=str(logfile)))
            active[job['id']] = dict(proc=proc, job=job, gpu=gpu, path=claim_dir(output, job), handle=handle, adopted=False,
                                     logfile=logfile, launched=started, preemptible=True)
            log(event='launch', job=job['id'], gpu=gpu, pid=proc.pid, memory=need, gpu_state=state)
            return need
        return 0

    def out_of_memory(logfile):
        try:
            with logfile.open('rb') as stream:
                stream.seek(max(0, logfile.stat().st_size - 20000))
                tail = stream.read().decode(errors='replace')
            return any(mark in tail for mark in OOM_MARKS)
        except OSError:
            return False

    last_summary = last_state = time.time()
    while True:
        if detach[0]:
            log(event='detached', jobs=sorted(active))
            return
        for key, a in list(active.items()):
            code = a['proc'].poll()
            if code is None:
                continue
            job, gpu, path = a['job'], a['gpu'], a['path']
            if a['handle']:
                a['handle'].close()
            del active[key]
            if valid_result(output, job, sha):
                write_json(path / 'done.json', dict(finished_at=time.time(), exit_code=code))
                log(event='complete', job=key, gpu=gpu)
            elif stop[0]:
                shutil.rmtree(path, ignore_errors=True)
                log(event='interrupted', job=key, gpu=gpu)
            elif a.get('preempted'):
                shutil.rmtree(path, ignore_errors=True)            # back to pending
                log(event='preempted', job=key, gpu=gpu, minutes=round((time.time() - a['launched']) / 60))
            else:
                record = output / 'attempts' / (job['id'].replace('/', '__') + '.json')
                attempts = (json.loads(record.read_text())['attempts'] if record.exists() else 0) + 1
                write_json(record, dict(attempts=attempts, last_exit_code=code, last_host=HOST, last_gpu=gpu, time=time.time()))
                if out_of_memory(a['logfile']) and attempts < MAX_ATTEMPTS:
                    shutil.rmtree(path, ignore_errors=True)        # back to pending; it is started again when it fits
                    log(event='out_of_memory_requeued', job=key, gpu=gpu, attempts=attempts)
                else:
                    write_json(path / 'failed.json', dict(finished_at=time.time(), exit_code=code, attempts=attempts))
                    log(event='failed', job=key, gpu=gpu, exit_code=code)
        if stop[0]:
            if not active:
                break
        else:
            load_memory_overrides(output)
            free, other_now = scheduler.observe({g: own_memory(g) for g in args.gpus})
            # A job of this queue that is still running when the equal-number queue is about to start jobs that no
            # longer fit beside it (it ran longer than its horizon, or that queue went faster than its lower bound) is
            # stopped and put back, so that the other queue's job is not the one that runs out of memory.
            soon = scheduler.reserve(GUARD_MINUTES)
            for gpu in args.gpus:
                while own_memory(gpu, staying_only=True) + max(other_now[gpu], soon) + GUARD_MARGIN > scheduler.total[gpu]:
                    victims = [(a['launched'], key) for key, a in active.items()
                               if a['gpu'] == gpu and a['preemptible'] and not a.get('preempted')]
                    if not victims:
                        break
                    key = max(victims)[1]
                    active[key]['preempted'] = True
                    log(event='would_preempt' if dry else 'preempt', job=key, gpu=gpu, own=own_memory(gpu), other_now=other_now[gpu],
                        other_soon=soon, total=scheduler.total[gpu])
                    if not dry:
                        active[key]['proc'].terminate()
            if scheduler.ready() or dry:
                for gpu in args.gpus:
                    while count(gpu) < args.slots_per_gpu and not stop[0]:
                        need = try_launch(gpu, free[gpu], other_now[gpu])
                        if not need:
                            break
                        free[gpu] -= need
                        if not dry:
                            time.sleep(5)
            if dry:
                log(event='gpu_state', active=len(active), other=scheduler.summary(), state=scheduler.state)
                return
            if not active:
                counts = status(output, config, sha, quiet=True)
                if not counts['pending'] and not counts['waiting_for_generator'] and not counts['running']:
                    break
        if time.time() - last_state > 600:
            log(event='gpu_state', active=len(active), other=scheduler.summary(), state=scheduler.state)
            last_state = time.time()
        if time.time() - last_summary > 1800:
            try:
                aggregate(output, config, sha)
            except Exception as error:          # a summary problem must not stop the queue
                log(event='summary_failed', detail=f'{type(error).__name__}: {error}')
            last_summary = time.time()
        time.sleep(15)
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
    parser.add_argument('--dry-run', action='store_true', help='worker: print what would be started and stop')
    parser.add_argument('--ignore-other-queue', action='store_true',
                        help='do not reserve memory for the equal-number queue (only the memory in use now counts)')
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
