#!/usr/bin/env python3
"""Version 1: compare fold-local generators with one random-90% generator.

Freeze inputs before training. Two independent GPU queues run generator jobs
and their dependent +100 full-finetuning grids; no checkpoints are written.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time

from run_comparison_100_cv4 import ROOT, REAL_ROOT, TASKS, LENGTHS, MODEL_PATHS, canonical, digest, read_rows, write_json
from run_fixed_cv10_grid import aggregate, container_command, validate_result

DEFAULT_OUTPUT = ROOT / 'outputs/generator_scope_comparison_cv10_20260915'
SCRIPTS = ROOT / 'compared_models/scripts'
FOLDS = (1, 2, 6, 9)
METHODS = ('WGAN', 'VQ-VAE', 'DDIM')
HPS = (('lr1e-4_bs16', 1e-4, 16), ('lr1e-4_bs32', 1e-4, 32),
       ('lr1e-4_bs64', 1e-4, 64), ('lr2e-5_bs16', 2e-5, 16))
GENERATOR_CONFIG = {
    'WGAN': dict(epochs=100, batch_size=128, learning_rate=0.01, latent_dim=128,
                 hidden_channels=32, residual_blocks=5, critic_steps=5,
                 betas=[0.9, 0.99], epsilon=0.01, weight_decay=0.0,
                 gradient_penalty=10.0, gradient_clip=0.1),
    'VQ-VAE': dict(epochs=200, batch_size=128, learning_rate=0.01,
                   hidden=256, embedding_dim=64, num_embeddings=512, residual_hidden=64,
                   commitment_cost=0.25, ema_decay=0.999, betas=[0.9, 0.99],
                   epsilon=0.01, weight_decay=0.01, gradient_clip=0.2),
    'DDIM': dict(epochs=150, batch_size=128, learning_rate=1e-4, dimension=100,
                timesteps=100, sampling_steps=100, ema_decay=0.999,
                betas=[0.99, 0.99], epsilon=1e-8, weight_decay=0.01,
                gradient_clip=0.2),
}
CODE_FILES = [SCRIPTS / name for name in (
    'run_generator_scope_comparison.py', 'train_generator_scope_comparison.py',
    'bash/run_generator_scope_queue_1.bash', 'bash/run_generator_scope_queue_2.bash',
    'run_fixed_cv10_grid.py', 'run_comparison_100_cv4.py', 'train_comparison_100_cv4.py',
    'train_enformer_nt_gb_onefold.py', 'wgan_gp_nt_enhancers.py',
)] + [ROOT / name for name in (
    'experiments/run_vqvae_dnabert2_enhancers.py',
    'compared_models/compared_dataAug/run_ddim_dnabert2_promoter_all.py',
    'compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py',
    'compared_models/models/DNABERT_2/finetune/train.py',
)]


def freeze_json(path, value):
    value = json.loads(json.dumps(value))
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Existing immutable configuration differs: {path}; use a new output directory')
    else:
        write_json(path, value)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'label'])
        writer.writerows(rows)
    if path.exists():
        same = digest(temp) == digest(path)
        temp.unlink()
        if not same:
            raise ValueError(f'Frozen CSV differs: {path}')
    else:
        temp.replace(path)


def make_jobs():
    generators, jobs = [], []
    loads = {1: 0, 2: 0}
    # Assign whole dependency groups to one queue. Both queues get 480 fits.
    for scope in ('random90', 'per_fold'):
        for fold in ((None,) if scope == 'random90' else FOLDS):
            for task in TASKS:
                for method in METHODS:
                    folds = FOLDS if fold is None else (fold,)
                    queue_id = min(loads, key=lambda q: (loads[q], q))
                    loads[queue_id] += len(folds) * 8
                    part = 'shared' if fold is None else f'fold_{fold}'
                    gen_id = f'{scope}/{method}/{task}/{part}'
                    source_id = f'{scope}/{task}/{part}'
                    generator = dict(id=gen_id, stage='generator', queue_id=queue_id,
                        scope=scope, method=method, task=task, fold=fold, source_id=source_id,
                        downstream_folds=list(folds), training_seed=42 + 100 * (fold or 0),
                        sampling_seed=1000042 + 100 * (fold or 0), selection_seed=2000042 + 100 * (fold or 0))
                    generators.append(generator)
                    for selected_fold in folds:
                        for hp_id, lr, batch_size in HPS:
                            for model in ('dnabert2', 'enformer'):
                                experiment_method = f'{method}-{scope}'
                                jobs.append(dict(id=f'{experiment_method}/{model}/{task}/{hp_id}/fold_{selected_fold}',
                                    stage='downstream', queue_id=queue_id, method=experiment_method,
                                    generator_method=method, scope=scope, generator_id=gen_id,
                                    task=task, model=model, fold=selected_fold, hp_id=hp_id,
                                    learning_rate=lr, batch_size=batch_size,
                                    precision='fp32' if model == 'dnabert2' and task in ('H3K4me1', 'splice_sites_donors') else 'bf16'))
    assert len(generators) == 75 and len(jobs) == 960
    assert loads == {1: 480, 2: 480}
    assert len({j['id'] for j in jobs}) == len(jobs)
    return generators, jobs


def prepare(output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        references, split_refs, sources, clean_folds, audits = {}, {}, {}, {}, {}
        for task_no, task in enumerate(TASKS):
            directory = REAL_ROOT / task
            real = read_rows(directory / 'real_kfold_pool.csv', LENGTHS[task])
            test = read_rows(directory / 'test.csv', LENGTHS[task])
            assert len(real) == 30000
            reference = dict(path=str(directory), sha256={name: digest(directory / name)
                for name in ('real_kfold_pool.csv', 'test.csv')})
            references[task] = reference
            split_path = ROOT / 'data/shared_cv10_seed42_folds_1_2_6_9' / task / 'split_manifest.json'
            split = json.loads(split_path.read_text())
            assert split['pool_sha256'] == reference['sha256']['real_kfold_pool.csv']
            assert (split['total_folds'], split['seed'], tuple(split['selected_fold_numbers'])) == (10, 42, FOLDS)
            split_refs[task] = dict(path=str(split_path), sha256=digest(split_path))
            keys = [canonical(s) for s, _ in real]
            test_keys = {canonical(s) for s, _ in test}
            eligible = [i for i, (s, _) in enumerate(real) if keys[i] not in test_keys and not set(s) - set('ACGT')]
            if len(eligible) < 27000:
                raise ValueError(f'Too few eligible real training rows: {task}')
            # Independent of KFold's NumPy permutation; the exact indices are frozen.
            random_seed = 42090 + task_no
            random_indices = sorted(random.Random(random_seed).sample(eligible, 27000))
            task_sources = {'random90': random_indices}
            clean_folds[task], audits[task] = {}, {}
            for fold in FOLDS:
                fold_data = split['folds'][str(fold)]
                train_idx, valid_idx = fold_data['train_indices'], fold_data['validation_indices']
                assert len(train_idx) == 27000 and len(valid_idx) == 3000
                assert sorted(train_idx + valid_idx) == list(range(30000))
                valid_keys = {keys[i] for i in valid_idx}
                excluded_keys = valid_keys | test_keys
                clean = [i for i in train_idx if keys[i] not in excluded_keys and not set(real[i][0]) - set('ACGT')]
                clean_folds[task][str(fold)] = dict(train_indices=clean, validation_indices=valid_idx,
                    original_real_train_rows=27000, used_real_train_rows=len(clean),
                    removed_train_rows=27000-len(clean), training_validation_canonical_overlap=0)
                task_sources[f'fold_{fold}'] = clean
                audits[task][str(fold)] = dict(
                    downstream_real_train_rows=len(clean), validation_rows=3000,
                    per_fold_generator_real_rows=len(clean),
                    per_fold_generator_validation_overlap_rows=0,
                    random90_generator_real_rows=27000,
                    random90_generator_validation_overlap_rows=sum(keys[i] in valid_keys for i in random_indices))
            for part, indices in task_sources.items():
                scope = 'random90' if part == 'random90' else 'per_fold'
                leaf = 'shared' if scope == 'random90' else part
                source_id = f'{scope}/{task}/{leaf}'
                used = indices
                if smoke:
                    used = [i for label in (0, 1) for i in [j for j in indices if real[j][1] == label][:64]]
                path = output / 'inputs' / source_id / 'generator_train.csv'
                write_rows(path, [real[i] for i in used])
                info = dict(path=str(path), sha256=digest(path), pool_sha256=reference['sha256']['real_kfold_pool.csv'],
                    indices=indices, used_indices=used, real_rows=len(indices), used_real_rows=len(used),
                    label_counts=dict(Counter(str(real[i][1]) for i in used)),
                    sampling_seed=random_seed if scope == 'random90' else None,
                    independent_of_downstream_fold=scope == 'random90')
                sources[source_id] = info
                freeze_json(path.parent / 'source.json', info)
        generators, jobs = make_jobs()
        config = dict(version=1, seed=42, total_folds=10, selected_fold_numbers=list(FOLDS), smoke=smoke,
            save_checkpoints=False, gradient_accumulation_steps=1, gpus_per_job=1,
            full_parameter_finetuning=True, candidate_rows=100 if smoke else 30000,
            sampled_rows=100, generation_batch_size=128, generator_configuration=GENERATOR_CONFIG,
            generator_config_source='Project unified generator backends; identical settings in both arms. DDIM batch128, accumulation1.',
            real_references=references, split_manifests=split_refs, clean_folds=clean_folds,
            generator_sources=sources, generator_jobs=generators, jobs=jobs,
            model_paths={name: str(path) for name, path in MODEL_PATHS.items()},
            enformer_repo=str(ROOT / 'compared_models/models/enformer-pytorch'),
            code_sha256={str(path): digest(path) for path in CODE_FILES},
            hyperparameters=[dict(hp_id=h, learning_rate=lr, batch_size=bs) for h, lr, bs in HPS],
            data_audit=audits,
            protocol=dict(
                per_fold='Generator uses the current downstream training partition; exclude validation/test canonical overlaps.',
                random90='One independent fixed random sample of 27000 real pool rows per task, shared by all generator methods.',
                random90_validation_exposure='Expected and explicitly audited; this arm is not fold-independent augmentation.',
                downstream='Same cleaned historical train/validation split in both arms; +100 only in train.',
                candidates='15000 unique sequences per label, then fixed random 50 per label; same selected CSV across models/HPs.',
                selection='Maximum mean validation MCC over the four selected folds; report corresponding test mean and SEM.',
                generation_filter='Training-source and within-candidate canonical de-duplication only; heldout/test audited after generation.',
                checkpoints='None. Completed labels/results resume from CSV+metadata; interrupted label training restarts.',
                scheduling='Two independent queues, one worker per GPU0-7 in each; generator dependencies stay within their queue.'))
        config = json.loads(json.dumps(config))
        freeze_json(output / 'experiment.json', config)
        freeze_json(output / 'data_audit.json', audits)
        for queue_id in (1, 2):
            freeze_json(output / f'queue_{queue_id}_jobs.json', dict(
                generators=[j for j in generators if j['queue_id'] == queue_id],
                downstream=[j for j in jobs if j['queue_id'] == queue_id]))
        aggregate(output, config)
        print(json.dumps(dict(event='prepared', output=str(output), generator_sets=len(generators),
            label_generators=len(generators)*2, downstream_jobs=len(jobs), smoke=smoke,
            generator_queue_counts=dict(Counter(j['queue_id'] for j in generators)))), flush=True)
        return config


def validate_generator(output, config, job, deep=False):
    path = output / 'generators' / job['id'] / 'result.json'
    try:
        result = json.loads(path.read_text())
        if result['job'] != job or result['experiment_sha256'] != digest(output / 'experiment.json'):
            return None
        if result['checkpoint_saved'] is not False or result['candidate_rows'] != config['candidate_rows']:
            return None
        for name in ('synthetic', 'candidates') if deep else ('synthetic',):
            source = result[name]
            if digest(source['path']) != source['sha256']:
                return None
        if result['synthetic_rows'] != 100 or result['sampled_label_counts'] != {'0': 50, '1': 50}:
            return None
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return None


def check_config(config):
    for path, expected in config['code_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Code changed after preparation: {path}')
    for ref in config['split_manifests'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Historical fold manifest changed')


def ready_job(generators, downstream, states):
    # Prioritize available fits. Other workers continue preparing more datasets.
    for job in downstream:
        if states[job['id']]['status'] == 'pending' and states[job['generator_id']]['status'] == 'completed':
            return job
    return next((j for j in generators if states[j['id']]['status'] == 'pending'), None)


def run_queue(output, config, queue_id, gpus):
    check_config(config)
    manifest_sha = digest(output / 'experiment.json')
    generators = [j for j in config['generator_jobs'] if j['queue_id'] == queue_id]
    downstream = [j for j in config['jobs'] if j['queue_id'] == queue_id]
    states, active = {}, {}
    for job in generators:
        states[job['id']] = dict(stage='generator', status='completed' if validate_generator(output, config, job, deep=True) else 'pending')
    for job in downstream:
        valid = states[job['generator_id']]['status'] == 'completed' and validate_result(output/'runs'/job['id']/'result.json', manifest_sha, job)
        states[job['id']] = dict(stage='downstream', status='completed' if valid else 'pending')
    condition = threading.Condition(threading.RLock())
    stopped = threading.Event()

    def save():
        write_json(output / f'queue_{queue_id}_status.json', dict(queue_id=queue_id, pid=os.getpid(),
            updated_at=time.time(), gpus=gpus, jobs=states,
            generator_counts=dict(Counter(s['status'] for s in states.values() if s['stage']=='generator')),
            downstream_counts=dict(Counter(s['status'] for s in states.values() if s['stage']=='downstream')),
            single_gpu_per_job=True, gradient_accumulation_steps=1, independent_of_other_queue=True))

    def interrupt(signum, frame):
        stopped.set()
        with condition:
            processes = list(active.values())
            condition.notify_all()
        for process, container in processes:
            try:
                subprocess.run(['nerdctl', '--namespace', 'k8s.io', 'kill', container],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    save()
    summary_stop = threading.Event()

    def refresh():
        while not summary_stop.wait(30):
            try:
                aggregate(output, config)
            except Exception as error:
                print(f'Aggregation error: {error}', flush=True)

    summary_thread = threading.Thread(target=refresh, daemon=True)
    summary_thread.start()

    def worker(gpu):
        while not stopped.is_set():
            with condition:
                for job in downstream:
                    if states[job['id']]['status']=='pending' and states[job['generator_id']]['status'] in ('failed', 'blocked'):
                        states[job['id']].update(status='blocked', reason='generator_failed')
                job = ready_job(generators, downstream, states)
                if job is None:
                    save()
                    if not any(s['status']=='running' for s in states.values()):
                        return
                    condition.wait(timeout=10)
                    continue
                log_path = output / 'logs' / f'queue_{queue_id}' / (job['id'].replace('/', '__')+'.log')
                log_path.parent.mkdir(parents=True, exist_ok=True)
                container = f'genscope-q{queue_id}-g{gpu}-{os.getpid()}-{hashlib.sha256(job["id"].encode()).hexdigest()[:10]}'
                states[job['id']].update(status='running', gpu=gpu, started_at=time.time(), log=str(log_path), container=container)
                save()
            command = container_command(container, 'torch', SCRIPTS / 'train_generator_scope_comparison.py',
                ['--manifest', str(output / 'experiment.json'), '--stage', job['stage'], '--job-id', job['id']], gpu)
            print(f'START queue={queue_id} gpu={gpu} {job["stage"]} {job["id"]}', flush=True)
            code, detail = -1, None
            try:
                with log_path.open('a') as log:
                    log.write(json.dumps(dict(event='launcher', job=job, command=command, started_at=time.time()))+'\n')
                    log.flush()
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    with condition:
                        active[gpu] = (process, container)
                        states[job['id']]['process_pid'] = process.pid
                        save()
                    if stopped.is_set():
                        interrupt(signal.SIGTERM, None)
                    code = process.wait()
            except Exception as error:
                detail = f'{type(error).__name__}: {error}'
            if job['stage'] == 'generator':
                result = validate_generator(output, config, job)
            else:
                result = validate_result(output/'runs'/job['id']/'result.json', manifest_sha, job)
            success = code == 0 and result is not None
            with condition:
                active.pop(gpu, None)
                states[job['id']].update(status='completed' if success else 'failed', exit_code=code,
                    detail=detail, finished_at=time.time())
                save()
                condition.notify_all()
            print(f'{"DONE" if success else "FAILED"} queue={queue_id} gpu={gpu} {job["id"]} exit={code}', flush=True)
    try:
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = [executor.submit(worker, gpu) for gpu in gpus]
            for future in futures:
                future.result()
    finally:
        summary_stop.set()
        summary_thread.join(timeout=10)
        aggregate(output, config)
        with condition:
            save()
    complete = all(s['status']=='completed' for s in states.values())
    print(json.dumps(dict(event='queue_complete', queue_id=queue_id, success=complete,
        finished_at=time.time(), counts=dict(Counter(s['status'] for s in states.values())))), flush=True)
    return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--queue-id', type=int, choices=(1, 2))
    parser.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    if args.smoke and output == DEFAULT_OUTPUT:
        parser.error('Smoke runs require a separate --output-root')
    if args.aggregate_only:
        aggregate(output, json.loads((output/'experiment.json').read_text()))
        return 0
    if not args.prepare_only and args.queue_id is None:
        parser.error('--queue-id is required for execution')
    gpus = [int(s) for s in args.gpu_ids.split(',')]
    if not gpus or len(set(gpus)) != len(gpus) or any(g not in range(8) for g in gpus):
        parser.error('Use unique GPU IDs from 0 through 7')
    if (output/'experiment.json').exists():
        config = json.loads((output/'experiment.json').read_text())
        check_config(config)
        if config['smoke'] != args.smoke:
            parser.error('Smoke/formal configuration mismatch')
    else:
        config = prepare(output, args.smoke)
    if args.prepare_only:
        return 0
    with (output/f'.queue_{args.queue_id}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_queue(output, config, args.queue_id, gpus)


if __name__ == '__main__':
    raise SystemExit(main())

# Version 1 adds immutable per-fold/random90 data manifests and two dependency-aware
# single-GPU queues, preserving four-fold validation-based hyperparameter selection.
