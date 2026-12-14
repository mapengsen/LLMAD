#!/usr/bin/env python3
"""RC / mutation arms next to the Fig. 2d values (LLMAD = 'Real + LLM' in the Fig. 2d data files).

Writes <out>/comparison_per_model.csv (model x task: LLMAD, RC, mutation, the Fig. 2d controls, LLMAD - RC,
LLMAD - mutation) and <out>/comparison_four_model.csv (task: four-model means as the Fig. 2d bars, with RC and
mutation added, best non-LLMAD method and LLMAD - best). Fold-level test MCC of the new arms: <out>/fold_results.csv.
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/conventional_aug_27000_cv10_20261123'
FIG = ROOT / 'write_paper/fig2/results'
NAMES = dict(dnabert2='DNABERT-2', enformer='Enformer', ntv2='NT-v2', alphagenome='AlphaGenome')
TASKS = ('enhancers', 'promoter_all', 'H2AFZ', 'H3K4me1', 'splice_sites_donors')


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    per_model = defaultdict(dict)
    for r in csv.DictReader((FIG / 'fig2_method_comparison_data.csv').open()):
        per_model[(r['model'], r['task'])][r['method']] = float(r['mean_mcc'])
    bars = defaultdict(dict)
    for r in csv.DictReader((FIG / 'fig2_method_average_bar_data.csv').open()):
        bars[r['task']][r['method']] = (float(r['mean_mcc']), int(r['n_models']))
    folds = defaultdict(list)
    for r in csv.DictReader((OUT / 'fold_results.csv').open()):
        folds[(NAMES[r['model']], r['method'], r['task'])].append(float(r['test_mcc']))
    assert all(len(v) == 4 for v in folds.values()) and len(folds) == 40
    rows = []
    for task in TASKS:
        for model in NAMES.values():
            known = per_model[(model, task)]
            rc, mu = (statistics.mean(folds[(model, m, task)]) for m in ('RC', 'mutation'))
            rows.append(dict(task=task, model=model, LLMAD=known['Real + LLM'], RC=rc, mutation=mu,
                             DDIM=known['DDIM'], WGAN=known['WGAN'], VQVAE=known['VQ-VAE'], EvoAug=known['EvoAug'],
                             LLMAD_minus_RC=known['Real + LLM'] - rc, LLMAD_minus_mutation=known['Real + LLM'] - mu))
    write(OUT / 'comparison_per_model.csv', rows)
    four = []
    for task in TASKS:
        means = {m: v for m, (v, n) in bars[task].items()}
        for arm in ('RC', 'mutation'):
            means[arm] = statistics.mean(r[arm] for r in rows if r['task'] == task)
        others = {m: v for m, v in means.items() if m != 'Real + LLM'}
        best = max(others, key=others.get)
        four.append(dict(task=task, LLMAD=means['Real + LLM'], RC=means['RC'], mutation=means['mutation'],
                         DDIM=means['DDIM'], WGAN=means['WGAN'], VQVAE=means['VQ-VAE'], EvoAug=means['EvoAug'],
                         EvoAug_models=bars[task]['EvoAug'][1], best_other=best,
                         LLMAD_minus_best_other=means['Real + LLM'] - others[best]))
    write(OUT / 'comparison_four_model.csv', four)
    for r in four:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    wins = sum(r['LLMAD_minus_RC'] > 0 for r in rows), sum(r['LLMAD_minus_mutation'] > 0 for r in rows)
    print('LLMAD > RC', wins[0], '/ 20;  LLMAD > mutation', wins[1], '/ 20')


if __name__ == '__main__':
    main()
