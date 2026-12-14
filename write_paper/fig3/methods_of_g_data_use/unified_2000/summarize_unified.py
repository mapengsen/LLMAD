#!/usr/bin/env python3
"""Tables for the unified Fig. 4a-d runs (2,000 sequences, folds 1/2/5/7/10).  Reads finished runs only.

Writes into outputs/unified_2000_20261115/:
  fold_results.csv           every finished run (model, arm, task, fold, test MCC, AUROC, kept sequences)
  summary_strategies.csv     Fig. 4a,b: each strategy minus joint training, paired by fold (DNABERT-2; the stored
                             GROVER runs are listed beside it)
  summary_thresholds.csv     Fig. 4d: each threshold minus "all 2,000" (= joint training), paired by fold, three models
All differences are computed on folds finished in both arms; a five-task mean is given only when all tasks are complete.
"""
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "outputs" / "unified_2000_20261115"
GROVER_AB = HERE.parent / "outputs" / "grover_synthetic_usage_seed42"
GROVER_JOINT = HERE.parent / "outputs" / "grover_joint_w1p0_paired_baseline_20261114" / "weighted_joint_w1p0"
HYENA = ROOT / "outputs" / "threshold_20261115_hyenadna_2000_cv5"
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
FOLDS = (1, 2, 5, 7, 10)
THRESHOLDS = tuple(f"t0.{i}" for i in range(1, 10))
STRATEGIES = ("t0.5", "confidence_weight", "weighted_joint_w0p2", "weighted_joint_w0p5", "curriculum_mixing",
              "synthetic_to_real", "real_to_synthetic_to_real", "representation_pretrain")
NAMES = {"t0.5": "confidence_filter"}


def runner_result(path):
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    audit = result.get("teacher_audit") or {}
    return {"mcc": result["test"]["mcc"], "auroc": result["test"]["auroc"], "kept": audit.get("kept_rows")}


def collect():
    table = {}
    for task in TASKS:
        for fold in FOLDS:
            for arm in ("joint",) + STRATEGIES + THRESHOLDS:
                table["dnabert2", arm, task, fold] = runner_result(OUT / "dnabert2" / arm / task / f"fold_{fold}" / "run_result.json")
            table["grover", "joint", task, fold] = runner_result(GROVER_JOINT / task / f"fold_{fold}" / "run_result.json")
            for arm in STRATEGIES:
                stored = NAMES.get(arm, arm)
                table["grover", arm, task, fold] = runner_result(GROVER_AB / stored / task / f"fold_{fold}" / "run_result.json")
            for arm in THRESHOLDS:
                if arm != "t0.5":
                    table["grover", arm, task, fold] = runner_result(OUT / "grover" / arm / task / f"fold_{fold}" / "run_result.json")
            for arm in ("all",) + THRESHOLDS:
                path = HYENA / "downstream" / task / arm / f"fold_{fold}" / f"fold_{fold}" / "fold_result.json"
                entry = None
                if path.is_file():
                    result = json.loads(path.read_text())
                    entry = {"mcc": result["test"]["mcc"], "auroc": result["test"].get("auroc"), "kept": result.get("synthetic_rows")}
                table["hyenadna", "joint" if arm == "all" else arm, task, fold] = entry
    return {key: value for key, value in table.items() if value is not None}


def paired(table, model, arm):
    """Per-task mean of fold differences against joint training, and the pooled fold differences."""
    per_task, pooled, complete = {}, [], True
    for task in TASKS:
        diffs = [table[model, arm, task, fold]["mcc"] - table[model, "joint", task, fold]["mcc"] for fold in FOLDS
                 if (model, arm, task, fold) in table and (model, "joint", task, fold) in table]
        complete = complete and len(diffs) == len(FOLDS)
        if diffs:
            per_task[task] = statistics.mean(diffs)
            pooled += diffs
    return per_task, pooled, complete


def row_for(table, model, arm, strategy_names=False):
    per_task, pooled, complete = paired(table, model, arm)
    kept = [table[model, arm, task, FOLDS[0]]["kept"] for task in TASKS
            if (model, arm, task, FOLDS[0]) in table and table[model, arm, task, FOLDS[0]]["kept"] is not None]
    joint = [statistics.mean(table[model, "joint", task, fold]["mcc"] for fold in FOLDS) for task in TASKS
             if all((model, "joint", task, fold) in table for fold in FOLDS)]
    mean = statistics.mean(per_task.values()) if complete else None
    return {"model": model, "arm": NAMES.get(arm, arm) if strategy_names else arm, "complete": complete,
            "runs_paired": len(pooled),
            "mean_delta_five_tasks": mean,
            "relative_gain_percent": 100 * mean / statistics.mean(joint) if complete and len(joint) == len(TASKS) else None,
            "joint_mean_mcc": statistics.mean(joint) if len(joint) == len(TASKS) else None,
            "tasks_positive": sum(value > 0 for value in per_task.values()),
            "folds_positive": sum(value > 0 for value in pooled),
            "sem_over_fold_deltas": statistics.stdev(pooled) / len(pooled) ** 0.5 if len(pooled) > 1 else None,
            "mean_kept": statistics.mean(kept) if kept else None,
            **{f"delta_{task}": per_task.get(task) for task in TASKS}}


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def show(rows, title):
    print(f"\n== {title}")
    for row in rows:
        def fmt(value, pattern="{:+.4f}"):
            return "   n/a " if value is None else pattern.format(value)
        print(f"{row['model']:9s} {row['arm']:26s} n={row['runs_paired']:2d} mean {fmt(row['mean_delta_five_tasks'])} "
              f"rel {fmt(row['relative_gain_percent'], '{:+.2f}%')} tasks+ {row['tasks_positive']} folds+ {row['folds_positive']:2d} "
              f"sem {fmt(row['sem_over_fold_deltas'], '{:.4f}')} kept {fmt(row['mean_kept'], '{:6.0f}')} | "
              + " ".join(fmt(row[f'delta_{task}']) for task in TASKS))


def main():
    table = collect()
    write(OUT / "fold_results.csv", [{"model": m, "arm": a, "task": t, "fold": f, "test_mcc": v["mcc"],
                                      "test_auroc": v["auroc"], "kept_sequences": v["kept"]}
                                     for (m, a, t, f), v in sorted(table.items())])
    strategies = [row_for(table, model, arm, True) for model in ("dnabert2", "grover") for arm in STRATEGIES]
    write(OUT / "summary_strategies.csv", strategies)
    show(strategies, "Fig. 4a,b: strategy minus joint training (paired by fold); tasks = " + ", ".join(TASKS))
    thresholds = [row_for(table, model, arm) for model in ("dnabert2", "grover", "hyenadna") for arm in THRESHOLDS]
    write(OUT / "summary_thresholds.csv", thresholds)
    show(thresholds, "Fig. 4d: threshold minus all 2,000 sequences (paired by fold)")
    check = OUT / "grover" / "t0.5" / "enhancers" / "fold_1" / "run_result.json"
    if check.is_file() and ("grover", "t0.5", "enhancers", 1) in table:
        new = json.loads(check.read_text())["test"]["mcc"]
        print(f"\ncheck run GROVER t0.5 enhancers fold 1: new {new:.6f}, stored confidence filtering "
              f"{table['grover', 't0.5', 'enhancers', 1]['mcc']:.6f}")
    for model in ("dnabert2", "grover", "hyenadna"):
        print(model, "finished runs:", sum(key[0] == model for key in table))


if __name__ == "__main__":
    main()
