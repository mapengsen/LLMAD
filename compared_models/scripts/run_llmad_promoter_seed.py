#!/usr/bin/env python3
"""Rerun of the LLMAD arm of the equal-number control (Fig. 2e preview) on promoter_all with another training seed.

The original run (outputs/equal_number_100_cv10_20261117) trained every job with seed 42. This reruns exactly the
16 LLMAD promoter_all jobs (DNABERT-2, AlphaGenome, Enformer, NT-v2 x folds 1, 2, 6, 9) with training seed 3407:
same 100 LLM sequences, same cleaned real folds, validation and test sets, same hyperparameters, same unmodified
code except that the literal seed 42 of the two trainers is read from the manifest ('seed'):

  train_comparison_27000_torch_seed.py        evo.set_global_seed(c['seed']), DataLoader generator seed c['seed']
                                              (Enformer batch order already used config['seed'])
  train_comparison_27000_alphagenome_seed.py  classifier init seed and batch-order RandomState use c['seed']

Everything is written to outputs/llmad_promoter_seed3407_20261122; the original run is only read.

Another task: LLMAD_SEED_TASK=H2AFZ python run_llmad_promoter_seed.py <mode> (output llmad_H2AFZ_seed3407_20261122).

  python run_llmad_promoter_seed.py prepare
  python run_llmad_promoter_seed.py worker --gpus 0 1 2 [--slots-per-gpu 2] [--reclaim-dead] [--retry-failed]
  python run_llmad_promoter_seed.py status
  python run_llmad_promoter_seed.py aggregate
"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import traceback

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(SCRIPTS))
from comparison_27000_common import digest, write_json  # noqa: E402
import run_equal_number_100 as base  # noqa: E402

SEED = 3407
BASE_OUT = base.OUT
TASK = os.environ.get('LLMAD_SEED_TASK', 'promoter_all')          # job subprocesses inherit it; set it for every mode
OUT = ROOT / 'outputs' / ('llmad_promoter_seed3407_20261122' if TASK == 'promoter_all'
                          else f'llmad_{TASK}_seed3407_20261122')
ORDER = ('ntv2', 'alphagenome', 'enformer', 'dnabert2')          # slowest model first
SEEDED = ('train_comparison_27000_torch_seed.py', 'train_comparison_27000_alphagenome_seed.py')

base.ENV['PYTHONHASHSEED'] = str(SEED)
base.__file__ = str(Path(__file__).resolve())                      # base.worker launches this file in 'job' mode


def prepare():
    manifest = OUT / 'experiment.json'
    if manifest.exists():
        raise SystemExit('Already prepared; refusing to overwrite the experiment manifest')
    old = json.loads((BASE_OUT / 'experiment.json').read_text())
    changed = [p for p, sha in old['code_sha256'].items() if digest(p) != sha]
    if changed:
        raise SystemExit(f'Code changed since the original run: {changed}')
    config = copy.deepcopy(old)
    config['seed'] = SEED
    jobs = [j for j in old['jobs'] if j['arm'] == base.LLM and j['task'] == TASK]
    jobs.sort(key=lambda j: (ORDER.index(j['model']), j['fold']))
    assert len(jobs) == 16
    config['jobs'] = jobs
    config['protocol'] = dict(old['protocol'], purpose=f'Rerun of the LLMAD arm on {TASK} with training seed {SEED} '
                              f'(original run: seed 42)', training_seed=SEED, original_manifest=str(BASE_OUT / 'experiment.json'),
                              original_manifest_sha256=digest(BASE_OUT / 'experiment.json'),
                              seed_change='the literal 42 of evo.set_global_seed, the DataLoader generator, the AlphaGenome '
                                          'classifier initialisation and batch order is read from the manifest seed; '
                                          'Enformer batch order already used it; PYTHONHASHSEED set to the same value')
    for name in SEEDED:
        config['code_sha256'][str(SCRIPTS / name)] = digest(SCRIPTS / name)
    config['code_equal_to_source_manifest'] = {p: True for p in old['code_sha256']}
    config['runner'] = dict(path=str(Path(__file__).resolve()), sha256_at_prepare=digest(__file__))
    write_json(manifest, config)
    print(json.dumps(dict(output=str(OUT), jobs=len(jobs), seed=SEED)), flush=True)


def run_job(job_id):
    manifest = OUT / 'experiment.json'
    job = next(j for j in json.loads(manifest.read_text())['jobs'] if j['id'] == job_id)
    if job['model'] == 'alphagenome':
        import train_comparison_27000_alphagenome_seed as core
    else:
        import train_comparison_27000_torch_seed as core
    core.load_job = base.load_job                # the same replaced piece as in the original run
    directory = OUT / 'runs' / job_id
    try:
        core.run(manifest, job_id)
    except Exception as error:
        write_json(directory / 'failure.json', dict(error_type=type(error).__name__, detail=str(error),
                                                    traceback=traceback.format_exc(), host=base.HOST))
        raise
    write_json(directory / 'host.json', dict(host=base.HOST, gpu=base.os.environ.get('CUDA_VISIBLE_DEVICES')))


def old_result(job):
    try:
        return json.loads((BASE_OUT / 'runs' / job['id'] / 'result.json').read_text())
    except OSError:
        return None


def aggregate(config, sha):
    rows = []
    for job in config['jobs']:
        new, old = base.valid_result(OUT, job, sha), old_result(job)
        if new is None:
            continue
        rows.append(dict(model=job['model'], fold=job['fold'], test_mcc_seed3407=new['test']['mcc'],
                         test_mcc_seed42=old['test']['mcc'] if old else '',
                         validation_mcc_seed3407=new['validation']['mcc'],
                         validation_mcc_seed42=old['validation']['mcc'] if old else '',
                         minutes=new['elapsed_seconds'] / 60))
    with (OUT / 'fold_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['model'])
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for model in ORDER:
        part = [r for r in rows if r['model'] == model]
        if part:
            summary.append(dict(model=model, folds=len(part),
                                mean_seed3407=statistics.mean(r['test_mcc_seed3407'] for r in part),
                                mean_seed42=statistics.mean(r['test_mcc_seed42'] for r in part)))
    if len(summary) == len(ORDER) and all(s['folds'] == 4 for s in summary):
        summary.append(dict(model='four-model mean', folds=16,
                            mean_seed3407=statistics.mean(s['mean_seed3407'] for s in summary),
                            mean_seed42=statistics.mean(s['mean_seed42'] for s in summary)))
    with (OUT / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', 'folds', 'mean_seed3407', 'mean_seed42'])
        writer.writeheader()
        writer.writerows(summary)
    return rows, summary


base.aggregate = lambda output, config, sha: aggregate(config, sha)   # base.worker's summary hook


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
    manifest = OUT / 'experiment.json'
    config = json.loads(manifest.read_text())
    for path, expected in config['code_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Code changed since preparation: {path}')
    sha = digest(manifest)
    if args.mode == 'status':
        base.status(OUT, config, sha)
    elif args.mode == 'aggregate':
        rows, summary = aggregate(config, sha)
        for row in rows:
            print(json.dumps(row), flush=True)
        for row in summary:
            print(json.dumps(row), flush=True)
        base.status(OUT, config, sha)
    else:
        if not args.gpus:
            parser.error('--gpus is required')
        base.worker(OUT, config, sha, args)
        aggregate(config, sha)


if __name__ == '__main__':
    main()
