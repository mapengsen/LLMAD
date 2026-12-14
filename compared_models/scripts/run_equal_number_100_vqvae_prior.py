#!/usr/bin/env python3
"""Equal-number control, VQ-VAE (prior) arm: 100 sequences from the prior-sampling VQ-VAE of Fig. 2d.

Companion of run_equal_number_100.py (outputs/equal_number_100_cv10_20261117), which compared LLMAD with 100
sequences from DDIM, WGAN-GP and the reconstruction VQ-VAE. Since 2026-11-20 Fig. 2d also shows the VQ-VAE that
samples codes from a learned prior, with one generator per fold (outputs/vqvae_prior_perfold_27000_cv10_20261118).
This experiment adds that arm at 100 sequences:

  VQ-VAE prior     100 sequences (50 per class) drawn at random from the 27,000 rows that the prior-sampling VQ-VAE
                   of this task and fold produced; three independent draws, random seeds 100, 1000 and 10000 (the
                   seed only decides which 100 rows are drawn; one draw per task, fold and seed)

Everything else is identical to run_equal_number_100.py: the same manifest fields (real folds, cleaned folds,
split, hyperparameters, model paths, trainer hashes), the same unmodified trainers, training seed 42, folds 1, 2, 6, 9,
validation MCC selects the weights. LLMAD is not rerun: aggregate pairs every fold with the LLMAD run of
run_equal_number_100.py (same code, same environment).

4 models x 5 tasks x 4 folds x 3 draws = 240 jobs.

The worker also checks free GPU memory before every launch (other queues share the cards): a job starts only if the
card's free memory, minus what its own jobs started in the last 15 minutes may still allocate, leaves the job's
measured size plus a reserve.

  python run_equal_number_100_vqvae_prior.py prepare
  python run_equal_number_100_vqvae_prior.py worker --gpus 0 1 2 3 [--slots-per-gpu 2] [--reclaim-dead] [--retry-failed]
  python run_equal_number_100_vqvae_prior.py status
  python run_equal_number_100_vqvae_prior.py aggregate
"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(SCRIPTS))
from comparison_27000_common import LENGTHS, TASKS, balanced, checked, digest, read_rows, write_json  # noqa: E402
import run_equal_number_100 as base  # noqa: E402

OUT = ROOT / 'outputs/equal_number_100_vqvae_prior_cv10_20261120'
BASE_OUT = base.OUT                                                       # LLMAD and the other generators
BASE_MANIFEST = BASE_OUT / 'experiment.json'
PRIOR = ROOT / 'outputs/vqvae_prior_perfold_27000_cv10_20261118'
MODELS, FOLDS, SEEDS, ROWS, LLM = base.MODELS, base.FOLDS, base.SEEDS, base.ROWS, base.LLM
GENERATOR = 'VQ-VAE prior'
ARM = 'VQ-VAE-prior'
HOST = base.HOST
# Peak GPU memory per job in MiB (nvidia-smi process size on L20 with the settings of the 27,000-comparison,
# measured 2026-11-17/18, rounded up; AlphaGenome promoter / H3K4me1 from the smoke job with batch 64).
MEMORY = {('dnabert2', 'enhancers'): 3500, ('dnabert2', 'promoter_all'): 3500, ('dnabert2', 'H2AFZ'): 6500,
          ('dnabert2', 'H3K4me1'): 15600, ('dnabert2', 'splice_sites_donors'): 17200,
          **{('enformer', t): 5500 for t in TASKS},
          ('ntv2', 'enhancers'): 9000, ('ntv2', 'promoter_all'): 9000, ('ntv2', 'H2AFZ'): 10000,
          ('ntv2', 'H3K4me1'): 10000, ('ntv2', 'splice_sites_donors'): 9000,
          ('alphagenome', 'enhancers'): 9000, ('alphagenome', 'promoter_all'): 17000, ('alphagenome', 'H2AFZ'): 9000,
          ('alphagenome', 'H3K4me1'): 17000, ('alphagenome', 'splice_sites_donors'): 9000}
RESERVE_MIB = 2500
YOUNG_SECONDS = 900


def arms():
    return [(f'{ARM}_seed{s}', GENERATOR, s) for s in SEEDS]


def source_key(arm, task, fold):
    return f'{arm}/{task}/fold_{fold}'


def prepare(output):
    manifest = output / 'experiment.json'
    if manifest.exists():
        raise SystemExit('Already prepared; refusing to overwrite the experiment manifest')
    old = json.loads(BASE_MANIFEST.read_text())
    for path, sha in old['code_sha256'].items():                 # trainers unchanged since the base run
        checked(path, sha)
    prior_manifest = PRIOR / 'experiment.json'
    prior_sha = digest(prior_manifest)
    keep = ('version', 'seed', 'total_folds', 'selected_fold_numbers', 'smoke', 'gradient_accumulation_steps',
            'save_checkpoints', 'full_parameter_finetuning', 'real_references', 'split_manifests', 'clean_folds',
            'evoaug', 'enformer_repo', 'model_paths', 'hyperparameters', 'code_sha256')
    config = {k: old[k] for k in keep}
    assert config['smoke'] is False
    config['synthetic_sources'] = {}
    config['protocol'] = dict(
        purpose='Equal-number control for Fig. 2d, VQ-VAE (prior) arm: 100 generated sequences per method',
        base_manifest=str(BASE_MANIFEST), base_manifest_sha256=digest(BASE_MANIFEST),
        prior_manifest=str(prior_manifest), prior_manifest_sha256=prior_sha,
        rows_per_arm=ROWS, per_label=ROWS // 2, subset_seeds=list(SEEDS),
        subset_rule='per task and fold: random.Random(seed).sample of 50 per label from the 27,000 rows of the '
                    'prior-sampling VQ-VAE of that fold, then one shuffle with the same generator',
        llm_rows='not rerun; LLMAD folds are taken from the base run',
        training='manifest fields, trainers and hyperparameters of the base run; training seed 42',
        environment='NVIDIA L20, .venv_promoter_flipped_l20 / .venv_alphagenome_l20, no containers')
    for task in TASKS:
        ref = config['real_references'][task]
        base_dir = Path(ref['path'])
        for name, sha in ref['sha256'].items():
            checked(base_dir / name, sha)
        real = read_rows(base_dir / 'real_kfold_pool.csv', LENGTHS[task])
        test = read_rows(base_dir / 'test.csv', LENGTHS[task])
        forbidden = {s for s, y in real} | {s for s, y in test}
        for fold in FOLDS:
            produced = json.loads((PRIOR / 'generators' / task / f'fold_{fold}' / 'result.json').read_text())
            assert produced['experiment_sha256'] == prior_sha
            assert produced['job']['task'] == task and produced['job']['fold'] == fold
            source = produced['synthetic']
            pool = read_rows(checked(source['path'], source['sha256']), LENGTHS[task])
            assert len(pool) == 27000
            for seed in SEEDS:
                rng = random.Random(seed)
                chosen = [i for label in (0, 1)
                          for i in rng.sample([i for i, (s, y) in enumerate(pool) if y == label], ROWS // 2)]
                rng.shuffle(chosen)
                arm = f'{ARM}_seed{seed}'
                destination = output / 'data' / ARM / task / f'fold_{fold}' / f'seed_{seed}' / f'synthetic_{ROWS}.csv'
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['sequence', 'label'])
                    writer.writerows(pool[i] for i in chosen)
                rows = read_rows(destination, LENGTHS[task])
                sequences = {s for s, y in rows}
                if len(rows) != ROWS or len(sequences) != ROWS or sum(y for s, y in rows) != ROWS // 2 or sequences & forbidden:
                    raise ValueError(f'Invalid {ROWS}-row set: {destination}')
                config['synthetic_sources'][source_key(arm, task, fold)] = dict(
                    path=str(destination), sha256=digest(destination), rows=ROWS,
                    label_counts={'0': ROWS // 2, '1': ROWS // 2},
                    kind='random draw from the 27,000 rows of the prior-sampling VQ-VAE of this fold',
                    pool=source['path'], pool_sha256=source['sha256'], subset_seed=seed, sampled_indices=chosen)
    jobs = []
    for seed in SEEDS:                         # first draw for every model (cheapest first), then the second and third
        arm = f'{ARM}_seed{seed}'
        for model in MODELS:
            for task in TASKS:
                for fold in FOLDS:
                    hp = config['hyperparameters'][model][task]
                    jobs.append(dict(id=f'{model}/{arm}/{task}/fold_{fold}', model=model, method=GENERATOR, arm=arm,
                                     subset_seed=seed, task=task, fold=fold, hp_id='historical_llm100_best',
                                     learning_rate=hp['learning_rate'], batch_size=hp['batch_size'],
                                     precision=hp['precision'], gradient_accumulation_steps=1, num_devices=1))
    assert len(jobs) == len({j['id'] for j in jobs}) == len(MODELS) * len(TASKS) * len(FOLDS) * len(SEEDS) == 240
    config['jobs'] = jobs
    config['runner'] = dict(path=str(Path(__file__).resolve()), sha256_at_prepare=digest(__file__))
    write_json(manifest, config)
    print(json.dumps(dict(output=str(output), jobs=len(jobs))), flush=True)


def load_job(manifest, job_id):
    """As run_equal_number_100.load_job, with the 100 rows drawn from this fold's prior-sampling VQ-VAE."""
    c = json.loads(Path(manifest).read_text())
    for path, sha in c['code_sha256'].items():
        checked(path, sha)
    matches = [j for j in c['jobs'] if j['id'] == job_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown/duplicate job {job_id}')
    j = matches[0]
    assert j['model'] in MODELS and j['fold'] in FOLDS and j['method'] == GENERATOR
    assert c['gradient_accumulation_steps'] == j['gradient_accumulation_steps'] == 1
    assert j['num_devices'] == 1 and c['save_checkpoints'] is False and c['smoke'] is False
    t = j['task']
    ref = c['real_references'][t]
    base_dir = Path(ref['path'])
    for name, sha in ref['sha256'].items():
        checked(base_dir / name, sha)
    real = read_rows(base_dir / 'real_kfold_pool.csv', LENGTHS[t])
    test = read_rows(base_dir / 'test.csv', LENGTHS[t])
    refsplit = c['split_manifests'][t]
    split = json.loads(checked(refsplit['path'], refsplit['sha256']).read_text())['folds'][str(j['fold'])]
    ti, vi = split['train_indices'], split['validation_indices']
    assert len(real) == 30000 and len(ti) == 27000 and len(vi) == 3000 and sorted(ti + vi) == list(range(30000))
    forbidden = {real[i][0] for i in vi} | {s for s, y in test}
    ci = [i for i in ti if real[i][0] not in forbidden]
    assert ci == c['clean_folds'][t][str(j['fold'])]['train_indices']
    train, valid = [real[i] for i in ci], [real[i] for i in vi]
    source = c['synthetic_sources'][source_key(j['arm'], t, j['fold'])]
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
                 generator_scope='per fold: VQ-VAE and prior trained on the cleaned real training rows of this fold only',
                 total_folds=10, selected_folds=list(FOLDS), fold=j['fold'], arm=j['arm'], smoke=False)
    return c, j, train, valid, test, synthetic, audit


def run_job(output, job_id):
    manifest = output / 'experiment.json'
    job = next(j for j in json.loads(manifest.read_text())['jobs'] if j['id'] == job_id)
    if job['model'] == 'alphagenome':
        import train_comparison_27000_alphagenome as core
    else:
        import train_comparison_27000_torch as core
    core.load_job = load_job
    directory = output / 'runs' / job_id
    try:
        core.run(manifest, job_id)
    except Exception as error:
        write_json(directory / 'failure.json', dict(error_type=type(error).__name__, detail=str(error),
                                                    traceback=traceback.format_exc(), host=HOST))
        raise
    write_json(directory / 'host.json', dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


def free_mib(gpu):
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', str(gpu)],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def worker(output, config, sha, args):
    (output / 'claims').mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    (output / 'jax_compilation_cache').mkdir(exist_ok=True)
    for job in config['jobs']:
        path = base.claim_dir(output, job)
        if not path.exists() or base.valid_result(output, job, sha):
            continue
        info = path / 'claim.json'
        c = json.loads(info.read_text()) if info.exists() else {}
        if (path / 'failed.json').exists():
            if args.retry_failed:
                shutil.rmtree(path)
        elif args.reclaim_dead and c.get('host') == HOST and c.get('pid') and not base.pid_alive(c['pid']):
            shutil.rmtree(path)
    used = {g: 0 for g in args.gpus}
    capacity = args.slots_per_gpu
    active, stop = {}, [False]
    last_wait = {}

    def log(**event):
        print(json.dumps(dict(event, time=time.time(), host=HOST)), flush=True)

    def interrupt(signum, frame):
        stop[0] = True
        for proc, *_ in active.values():
            proc.terminate()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def young(gpu):
        now = time.time()
        return sum(MEMORY[(job['model'], job['task'])] for _, job, g, _, _, started in active.values()
                   if g == gpu and now - started < YOUNG_SECONDS)

    def try_launch(gpu):
        free = free_mib(gpu) - young(gpu)
        for job in config['jobs']:
            if base.claim_dir(output, job).exists() or base.valid_result(output, job, sha):
                continue
            need = MEMORY[(job['model'], job['task'])] + RESERVE_MIB
            if need > free:
                if last_wait.get(gpu) != job['id']:
                    log(event='memory_wait', gpu=gpu, job=job['id'], need_mib=need, free_mib=free)
                    last_wait[gpu] = job['id']
                return False                  # keep the prepared order: wait for memory instead of skipping ahead
            try:
                os.mkdir(base.claim_dir(output, job))
            except FileExistsError:
                continue
            logfile = output / 'logs' / (job['id'].replace('/', '__') + '.log')
            handle = logfile.open('a', buffering=1)
            command = [str(base.PYTHON.get(job['model'], base.DEFAULT_PYTHON)), '-u', str(Path(__file__).resolve()),
                       'job', '--job-id', job['id']]
            handle.write(json.dumps(dict(event='launch', time=time.time(), host=HOST, gpu=gpu, command=command)) + '\n')
            proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **base.ENV, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                    stdout=handle, stderr=subprocess.STDOUT)
            started = time.time()
            write_json(base.claim_dir(output, job) / 'claim.json',
                       dict(job=job['id'], host=HOST, gpu=gpu, pid=proc.pid, started_at=started, log=str(logfile),
                            free_mib_at_launch=free, need_mib=need))
            active[job['id']] = (proc, job, gpu, base.claim_dir(output, job), handle, started)
            used[gpu] += 1
            log(event='launch', job=job['id'], gpu=gpu, pid=proc.pid, free_mib=free, need_mib=need)
            time.sleep(5)
            return True
        return False

    last_summary = time.time()
    while True:
        for key, (proc, job, gpu, path, handle, started) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            used[gpu] -= 1
            del active[key]
            if base.valid_result(output, job, sha):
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
            remaining = [j for j in config['jobs']
                         if not base.claim_dir(output, j).exists() and not base.valid_result(output, j, sha)]
            if not active and not remaining:
                break
        if time.time() - last_summary > 1800:
            try:
                aggregate(output, config, sha)
            except Exception as error:
                log(event='summary_failed', detail=f'{type(error).__name__}: {error}')
            last_summary = time.time()
        time.sleep(20)
    counts = base.status(output, config, sha, quiet=True)
    aggregate(output, config, sha)
    log(event='host_finished', counts=dict(counts))


def aggregate(output, config, sha):
    """fold_results.csv, arm_summary.csv and comparison.csv (LLMAD of the base run minus the mean of the three
    VQ-VAE (prior) draws, paired by fold), in the format of run_equal_number_100.aggregate."""
    results = {job['id']: r for job in config['jobs'] if (r := base.valid_result(output, job, sha))}
    folds = []
    for job in config['jobs']:
        if job['id'] in results:
            r = results[job['id']]
            last = r['final_training'][-1]
            folds.append(dict(model=job['model'], task=job['task'], arm=job['arm'], method=job['method'],
                              subset_seed=job['subset_seed'], fold=job['fold'], test_mcc=r['test']['mcc'],
                              validation_mcc=r['validation']['mcc'], selected_epoch=last.get('selected_epoch'),
                              epochs_completed=last.get('epochs_completed'), minutes=r['elapsed_seconds'] / 60))
    base.write_csv(output / 'fold_results.csv', folds)
    value = {(f['model'], f['task'], f['arm'], f['fold']): f['test_mcc'] for f in folds}
    with (BASE_OUT / 'fold_results.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['arm'] == LLM:
                value[row['model'], row['task'], LLM, int(row['fold'])] = float(row['test_mcc'])
    summary, comparison = [], []
    for model in MODELS:
        for task in TASKS:
            arm_mean = {}
            for arm, method, seed in arms():
                got = [value[model, task, arm, fold] for fold in FOLDS if (model, task, arm, fold) in value]
                mean, sem = base.mean_sem(got)
                summary.append(dict(model=model, task=task, arm=arm, method=method, subset_seed=seed, folds=len(got),
                                    complete=len(got) == len(FOLDS), test_mcc_mean=mean, test_mcc_sem=sem))
                if len(got) == len(FOLDS):
                    arm_mean[arm] = mean
            llm = [value[model, task, LLM, fold] for fold in FOLDS if (model, task, LLM, fold) in value]
            done = [a for a, _, _ in arms() if a in arm_mean]
            row = dict(model=model, task=task, generator=GENERATOR, draws_complete=len(done),
                       llmad_test_mcc=statistics.mean(llm) if len(llm) == len(FOLDS) else None,
                       generator_test_mcc_mean_of_draws=statistics.mean(arm_mean[a] for a in done) if done else None,
                       generator_test_mcc_sd_of_draws=statistics.stdev(arm_mean[a] for a in done) if len(done) > 1 else None,
                       **{f'generator_seed{s}': arm_mean.get(f'{ARM}_seed{s}') for s in SEEDS})
            if len(llm) == len(FOLDS) and done:
                deltas = [value[model, task, LLM, fold] - statistics.mean(value[model, task, a, fold] for a in done)
                          for fold in FOLDS]
                row['llmad_minus_generator'], row['paired_sem_over_folds'] = base.mean_sem(deltas)
                row['draws_below_llmad'] = sum(arm_mean[a] < row['llmad_test_mcc'] for a in done)
            comparison.append(row)
    base.write_csv(output / 'arm_summary.csv', summary)
    base.write_csv(output / 'comparison.csv', comparison)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('prepare', 'worker', 'job', 'status', 'aggregate'))
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--slots-per-gpu', type=int, default=2)
    parser.add_argument('--job-id')
    parser.add_argument('--reclaim-dead', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    output = OUT
    if args.mode == 'prepare':
        prepare(output)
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
        base.status(output, config, sha)
    elif args.mode == 'aggregate':
        for row in aggregate(output, config, sha):
            print(json.dumps(row), flush=True)
        base.status(output, config, sha)
    else:
        if not args.gpus:
            parser.error('--gpus is required')
        worker(output, config, sha, args)


if __name__ == '__main__':
    main()
