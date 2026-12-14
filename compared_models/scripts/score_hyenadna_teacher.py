#!/usr/bin/env python3
"""Score one HyenaDNA teacher on its 1,000 synthetic candidates.

The threshold protocol keeps the candidate's original label and removes a row
when the teacher's probability for the opposite label is at least the given
threshold.  This script freezes the score cache and the resulting CSV files so
the downstream queue can be resumed safely.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import transformers

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "compared_models/models/hyena-dna/weights/hyenadna-large-1m-seqlen-hf"
THRESHOLDS = tuple(round(value, 1) for value in np.arange(0.1, 1.0, 0.1))


class Rows(Dataset):
    def __init__(self, rows: list[dict[str, str]]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {"sequence": row["sequence"], "label": int(row["label"])}


def read_rows(path: Path) -> tuple[list[dict[str, str]], int]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"sequence", "label"}.issubset(rows[0]):
        raise ValueError(f"invalid candidate CSV: {path}")
    lengths = {len(row["sequence"]) for row in rows}
    if len(lengths) != 1 or not next(iter(lengths)):
        raise ValueError(f"candidate sequences must have one positive, consistent length: {path}")
    sequence_length = next(iter(lengths))
    for row in rows:
        if set(row["sequence"]) - set("ACGT"):
            raise ValueError(f"candidate sequence contains a non A/C/G/T base: {path}")
        if row["label"] not in ("0", "1"):
            raise ValueError(f"candidate label is not 0/1: {path}")
    return rows, sequence_length


def score(args: argparse.Namespace) -> list[dict[str, object]]:
    from downstream_hf import load_model, load_tokenizer

    teacher = args.teacher_output / f"fold_{args.fold}" / "training" / "model"
    if not teacher.is_dir():
        raise FileNotFoundError(f"teacher model is missing: {teacher}")
    rows, sequence_length = read_rows(args.synthetic_file)
    if len(rows) != args.expected_rows:
        raise ValueError(f"expected {args.expected_rows} synthetic candidates, got {len(rows)}")
    # Benchmark tasks use different sequence lengths (1000 bp for H2AFZ and
    # H3K4me1, 600 bp for splice donors).  Match the teacher's downstream
    # length instead of truncating every candidate to 400 bp.
    options = SimpleNamespace(model="hyenadna", model_path=MODEL_PATH, max_length=sequence_length + 1)
    tokenizer = load_tokenizer(options)
    model = load_model(options, teacher, tokenizer).float().cuda().eval()

    def collate(batch):
        tokens = tokenizer([row["sequence"] for row in batch], add_special_tokens=True,
                           padding=True, truncation=True, max_length=sequence_length + 1, return_tensors="pt")
        result = {key: value for key, value in tokens.items() if key in ("input_ids", "attention_mask")}
        result["labels"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
        return result

    loader = DataLoader(Rows(rows), batch_size=args.batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate)
    probabilities: list[list[float]] = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            logits = model(**batch).logits.float()
            probabilities.extend(torch.softmax(logits, dim=-1).cpu().tolist())
    if len(probabilities) != len(rows):
        raise ValueError("teacher returned the wrong number of predictions")
    result = []
    for row, (p0, p1) in zip(rows, probabilities):
        label = int(row["label"])
        opposite = p1 if label == 0 else p0
        result.append({"sequence": row["sequence"], "label": label,
                       "probability_0": float(p0), "probability_1": float(p1),
                       "predicted_label": int(p1 > p0),
                       "opposite_probability": float(opposite)})
    del model, tokenizer
    torch.cuda.empty_cache()
    return result


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-output", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--synthetic-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--expected-rows", type=int, default=1000)
    args = parser.parse_args()
    args.teacher_output = args.teacher_output.resolve()
    args.synthetic_file = args.synthetic_file.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "score_manifest.json"
    scores_path = args.output_dir / "teacher_scores.csv"
    if manifest.is_file() and scores_path.is_file():
        print(json.dumps(json.loads(manifest.read_text()), ensure_ascii=False), flush=True)
        return 0
    scored = score(args)
    columns = ["sequence", "label", "probability_0", "probability_1", "predicted_label", "opposite_probability"]
    write_csv(scores_path, scored, columns)
    counts = {}
    for threshold in THRESHOLDS:
        kept = [row for row in scored if row["opposite_probability"] < threshold]
        target = args.output_dir / f"t{threshold:.1f}" / "synthetic_train.csv"
        write_csv(target, [{"sequence": row["sequence"], "label": row["label"]} for row in kept],
                  ["sequence", "label"])
        counts[f"t{threshold:.1f}"] = len(kept)
    target = args.output_dir / "all" / "synthetic_train.csv"
    write_csv(target, [{"sequence": row["sequence"], "label": row["label"]} for row in scored],
              ["sequence", "label"])
    counts["all"] = len(scored)
    payload = {"status": "complete", "teacher_output": str(args.teacher_output), "teacher_fold": args.fold,
               "synthetic_file": str(args.synthetic_file), "candidate_rows": len(scored),
               "sequence_length": len(scored[0]["sequence"]),
               "rule": "keep iff opposite-label probability < threshold; preserve original label",
               "retained_rows": counts}
    manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
