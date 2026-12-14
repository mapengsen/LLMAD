#!/usr/bin/env python3
"""Teacher scores of the 2,000 generated sequences per task, for run_unified.py.

All teachers were trained on real data only and already exist; nothing is trained here.
  grover    scores computed for the earlier Fig. 4a,b runs (outputs/grover_synthetic_usage_seed42/
            teacher_predictions_2000), copied in the row order of the generated file.
  dnabert2  enhancers: the stored probabilities of the Fig. 4e-i teacher (selection_2000, threshold 0.5
            decisions file, which lists all 2,000 rows).  Other four tasks: the 30,000-row real-only teachers
            used for the earlier Fig. 4d runs, scored with the same function as then
            (compared_models/scripts/prepare_dnabert2_threshold_1000.py: BF16, batch 32).
Run with .venv_promoter_flipped_l20/bin/python on one GPU.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUTPUT = HERE.parent / "outputs" / "unified_2000_20261115"
SOURCE = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（2000）"
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
GROVER_SCORES = HERE.parent / "outputs/grover_synthetic_usage_seed42/teacher_predictions_2000"
ENHANCER_DECISIONS = ROOT / "write_paper/fig4/selection_2000/outputs/label_consistency_thresholds_full_teacher/threshold_0p50/decisions.csv"
THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 10)]


def synthetic(task):
    frame = pd.read_csv(SOURCE / task / "synthetic_train.csv", dtype={"sequence": str})[["sequence", "label"]]
    frame["sequence"] = frame["sequence"].str.strip().str.upper()
    if len(frame) != 2000 or frame["sequence"].duplicated().any():
        raise ValueError(f"unexpected generated file for {task}")
    return frame


def save(model, task, frame, teacher):
    target = OUTPUT / "teacher_scores" / model
    target.mkdir(parents=True, exist_ok=True)
    frame[["sequence", "label", "prob_0", "prob_1"]].to_csv(target / f"{task}.csv", index=False)
    opposite = frame["prob_1"].where(frame["label"] == 0, frame["prob_0"])
    kept = {}
    for threshold in THRESHOLDS:
        labels = frame.loc[opposite < threshold, "label"]
        kept[f"t{threshold:.1f}"] = {"rows": int(len(labels)), "label_0": int((labels == 0).sum()),
                                     "label_1": int((labels == 1).sum()),
                                     "usable": bool((labels == 0).any() and (labels == 1).any())}
    info = {"teacher": str(teacher), "rows": len(frame), "thresholds": kept}
    (target / f"{task}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(model, task, {key: value["rows"] for key, value in kept.items()}, flush=True)
    return opposite


def main():
    for task in TASKS:
        base = synthetic(task)
        old = pd.read_csv(GROVER_SCORES / task / "teacher_scores.csv", dtype={"sequence": str})
        old["sequence"] = old["sequence"].str.strip().str.upper()
        merged = base.merge(old, on="sequence", how="left", suffixes=("", "_old"))
        if merged["prob_0"].isna().any() or (merged["label"] != merged["label_old"]).any():
            raise ValueError(f"GROVER scores do not cover {task}")
        teacher = json.loads((GROVER_SCORES / task / "teacher_scores.json").read_text())["signature"]["model"]
        opposite = save("grover", task, merged, teacher)
        # the Fig. 4a,b confidence filtering rule must select the same rows as threshold 0.5 here
        earlier = (merged["prob_assigned_label"] >= 0.5) & (merged["teacher_predicted_label"] == merged["label"])
        print("  grover", task, "threshold 0.5 equals the Fig. 4a,b confidence filtering set:",
              bool(((opposite < 0.5) == earlier).all()), int(earlier.sum()), flush=True)

    base = synthetic("enhancers")
    stored = pd.read_csv(ENHANCER_DECISIONS, dtype={"sequence": str})
    if ((stored["sequence"].str.upper().to_numpy() != base["sequence"].to_numpy()).any()
            or (stored["original_label"].to_numpy() != base["label"].to_numpy()).any()):
        raise ValueError("stored enhancer teacher probabilities do not match the generated file")
    base["prob_0"], base["prob_1"] = stored["probability_0"].to_numpy(), stored["probability_1"].to_numpy()
    save("dnabert2", "enhancers", base,
         ROOT / "write_paper/fig4/outputs/pseudolabel_heldout_test_cv10_5fold_seed42/teacher_model")

    sys.path.insert(0, str(ROOT / "compared_models/scripts"))
    import prepare_dnabert2_threshold_1000 as earlier_d
    for task in TASKS[1:]:
        base = synthetic(task)
        scored, info = earlier_d.score(task, base.to_dict("records"))
        if [row["sequence"] for row in scored] != base["sequence"].tolist():
            raise ValueError(f"row order changed for {task}")
        base["prob_0"] = [row["probability_0"] for row in scored]
        base["prob_1"] = [row["probability_1"] for row in scored]
        save("dnabert2", task, base, info["teacher"])


if __name__ == "__main__":
    main()
