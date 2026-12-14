#!/usr/bin/env python3
"""Score the 1000 NT synthetic rows with the existing real-only DNABERT-2 teachers
and build one verified data directory per threshold for the DNABERT-2 grid engine.

Rule (same as the GROVER/HyenaDNA threshold experiment): keep a synthetic row iff
the teacher probability for the opposite label is < threshold; labels are kept.
The real files are symlinked from the n1000 source directory, so the folds and the
fixed test set are byte-identical to the DNABERT-2 quantity grid.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（1000）"
OUTPUT = ROOT / "outputs/dnabert2_threshold_1000_20261014"
TEACHERS = {
    "enhancers": ROOT / "write_paper/fig4/outputs/pseudolabel_heldout_test_cv10_5fold_seed42/teacher_model",
    **{task: ROOT / f"write_paper/supplement/fig2/real_only_teachers_100/outputs/seed42_lr5e-5_bs32/{task}/teacher_model"
       for task in ("promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")},
}
THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 10)]
REAL_FILES = ("train.csv", "dev.csv", "real_kfold_pool.csv", "test.csv")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows, fields):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def score(task, rows):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT / "compared_models/models/DNABERT_2/finetune"))
    import train_nt_evoaug_kfold as evo

    teacher = TEACHERS[task]
    result = json.loads((teacher.parent / "teacher_result.json").read_text())
    if result["real_train_rows"] != 30000 or result["pseudo_labeled_train_rows"] != 0:
        raise ValueError(f"Not a real-only teacher: {teacher}")
    if digest(teacher / "model.safetensors") != result["model_weights_sha256"]:
        raise ValueError(f"Teacher weights changed: {teacher}")
    evo.set_global_seed(42)
    tokenizer = evo.load_tokenizer(teacher)
    model = evo.load_model(teacher).float().cuda().eval()
    sequences = [r["sequence"] for r in rows]
    loader = DataLoader(evo.RawSequenceDataset(sequences, np.zeros(len(rows), dtype=np.int64)),
                        batch_size=32, shuffle=False, collate_fn=evo.TokenizeCollator(tokenizer))
    probabilities = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.cuda() for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch)
            logits = output.logits if hasattr(output, "logits") else output[1]
            probabilities.extend(torch.softmax(logits.float(), dim=-1).cpu().tolist())
    del model
    torch.cuda.empty_cache()
    scored = []
    for row, (p0, p1) in zip(rows, probabilities):
        label = int(row["label"])
        scored.append(dict(sequence=row["sequence"], label=label, probability_0=p0, probability_1=p1,
                           predicted_label=int(p1 > p0), opposite_probability=p1 if label == 0 else p0))
    return scored, dict(teacher=str(teacher), teacher_weights_sha256=result["model_weights_sha256"],
                        teacher_selected_epoch=result.get("selected_epoch"))


def build_threshold_dir(task, source, kept, target):
    target.mkdir(parents=True, exist_ok=True)
    for name in REAL_FILES:
        link = target / name
        if not link.exists():
            link.symlink_to(source / name)
    write_rows(target / "synthetic_train.csv", kept, ["sequence", "label"])
    real = read_rows(source / "real_kfold_pool.csv")
    write_rows(target / "combined_train.csv", real + kept, ["sequence", "label"])
    summary = json.loads((source / "conversion_summary.json").read_text())
    labels = Counter(str(r["label"]) for r in kept)
    summary["splits"]["synthetic_train"].update(rows=len(kept), labels=dict(sorted(labels.items())))
    summary["splits"]["combined_train"].update(rows=len(real) + len(kept))
    summary["integrity"]["synthetic_balanced_binary_labels"] = labels.get("0", 0) == labels.get("1", 0)
    summary["sha256"]["synthetic_train.csv"] = digest(target / "synthetic_train.csv")
    summary["sha256"]["combined_train.csv"] = digest(target / "combined_train.csv")
    summary.pop("training_profile", None)
    summary["threshold_filter"] = dict(source=str(source), rule="keep iff teacher opposite-label probability < threshold")
    (target / "conversion_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TEACHERS))
    args = parser.parse_args()
    selection = {}
    for task in args.tasks:
        source = SOURCE / task
        rows = read_rows(source / "synthetic_train.csv")
        if len(rows) != 1000:
            raise ValueError(f"Expected 1000 synthetic rows: {source}")
        scored, teacher_info = score(task, rows)
        score_dir = OUTPUT / "teacher_scores"
        score_dir.mkdir(parents=True, exist_ok=True)
        write_rows(score_dir / f"{task}.csv", scored, list(scored[0]))
        selection[task] = dict(teacher_info, agreement=sum(r["predicted_label"] == r["label"] for r in scored) / 1000,
                               thresholds={})
        for threshold in THRESHOLDS:
            kept = [r for r in scored if r["opposite_probability"] < threshold]
            labels = Counter(r["label"] for r in kept)
            usable = labels.get(0, 0) > 0 and labels.get(1, 0) > 0
            key = f"t{threshold:.1f}"
            if usable:
                build_threshold_dir(task, source, kept, OUTPUT / "data" / task / key)
            selection[task]["thresholds"][key] = dict(rows=len(kept), label_0=labels.get(0, 0),
                                                      label_1=labels.get(1, 0), usable=usable)
        selection[task]["thresholds"]["all"] = dict(rows=1000, label_0=500, label_1=500, usable=True,
                                                    data_path=str(source))
        print(json.dumps({task: selection[task]["thresholds"]}, ensure_ascii=False), flush=True)
    path = OUTPUT / "selection_summary.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**previous, **selection}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
