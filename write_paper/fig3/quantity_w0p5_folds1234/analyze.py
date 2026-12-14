#!/usr/bin/env python3
"""Tables of the w=0.5 quantity grid, scored like the current Fig. 3a,b.

Per model-task cell the four fold test MCCs are averaged; within each cell the seven quantity means are
turned into z-scores (sample SD, ddof 1) and ranks (1 = highest MCC, ties averaged); the 19 cells without
HyenaDNA splice donor are averaged; 95% bootstrap interval over cells (10,000 resamples, seed 0), as in
plot_fig3_quantity_plateau.py. Output in outputs/w0p5_folds1234/analysis/:
  fold_results.csv, cell_means.csv, cell_scores.csv, quantity_summary.csv (with the current Fig. 3a values)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

from prepare import HERE, OUT, QUANTITIES, digest
from worker import valid_result

ANALYSIS = OUT / "analysis"
EXCLUDED = ("hyenadna", "splice_sites_donors")
N_BOOT, SEED = 10000, 0
CURRENT = HERE.parents[1] / "paper_assets/main/figures/fig3_quantity_datasize_generator_source_data.csv"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def current_fig3a() -> dict[int, dict]:
    out = {}
    if CURRENT.exists():
        with CURRENT.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["panel"] == "a" and row["item"] == "mean over cells":
                    out[int(row["column"])] = dict(mean_z=float(row["value"]), note=row["note"])
    return out


def main() -> None:
    config = json.loads((OUT / "experiment.json").read_text())
    sha = digest(OUT / "experiment.json")
    folds, cells = [], {}
    for job in config["jobs"]:
        r = valid_result(OUT / "runs" / job["id"] / "result.json", job, sha)
        if not r:
            continue
        folds.append(dict(model=job["model"], task=job["task"], quantity=job["quantity"], fold=job["fold"],
                          learning_rate=job["learning_rate"], batch_size=job["batch_size"],
                          validation_mcc=float(r["validation"]["mcc"]), test_mcc=float(r["test"]["mcc"]),
                          minutes=round(r["wall_seconds"] / 60, 1), host=r["host"]))
        cells.setdefault((job["model"], job["task"]), {}).setdefault(job["quantity"], []).append(float(r["test"]["mcc"]))
    write_csv(ANALYSIS / "fold_results.csv", folds)
    means = []
    for (model, task), by_q in sorted(cells.items()):
        for q in QUANTITIES:
            v = by_q.get(q, [])
            means.append(dict(model=model, task=task, quantity=q, folds=len(v),
                              test_mcc_mean=statistics.mean(v) if v else None,
                              test_mcc_sd=statistics.stdev(v) if len(v) > 1 else None))
    write_csv(ANALYSIS / "cell_means.csv", means)
    complete = {key: [statistics.mean(by_q[q]) for q in QUANTITIES] for key, by_q in cells.items()
                if all(len(by_q.get(q, [])) == len(config["folds"]) for q in QUANTITIES)}
    scored = {key: v for key, v in complete.items() if key != EXCLUDED}
    if not scored:
        print(json.dumps(dict(folds_done=len(folds), complete_cells=0)))
        return
    keys = sorted(scored)
    mcc = np.array([scored[k] for k in keys])
    z = (mcc - mcc.mean(axis=1, keepdims=True)) / mcc.std(axis=1, ddof=1, keepdims=True)
    ranks = np.array([[1 + sum(o > x for o in row) + 0.5 * (sum(o == x for o in row) - 1) for x in row] for row in mcc])
    write_csv(ANALYSIS / "cell_scores.csv",
              [dict(model=m, task=t, quantity=q, test_mcc=mcc[i, j], z=z[i, j], rank=ranks[i, j])
               for i, (m, t) in enumerate(keys) for j, q in enumerate(QUANTITIES)])
    rng = np.random.default_rng(SEED)
    boot = z[rng.integers(0, len(keys), size=(N_BOOT, len(keys)))].mean(axis=1)
    current = current_fig3a()
    summary = []
    for j, q in enumerate(QUANTITIES):
        summary.append(dict(quantity=q, n_cells=len(keys), mean_z=z[:, j].mean(),
                            z_ci_low=np.percentile(boot[:, j], 2.5), z_ci_high=np.percentile(boot[:, j], 97.5),
                            mean_rank=ranks[:, j].mean(), n_rank1=int((ranks[:, j] == 1).sum()),
                            n_top3=int((ranks[:, j] <= 3).sum()), mean_test_mcc=mcc[:, j].mean(),
                            current_fig3a_mean_z=current.get(q, {}).get("mean_z"),
                            current_fig3a_top3=current.get(q, {}).get("note")))
    write_csv(ANALYSIS / "quantity_summary.csv", summary)
    print(json.dumps(dict(folds_done=len(folds), complete_cells=len(complete), scored_cells=len(keys),
                          mean_z={s["quantity"]: round(s["mean_z"], 3) for s in summary},
                          top3={s["quantity"]: s["n_top3"] for s in summary})))


if __name__ == "__main__":
    main()
