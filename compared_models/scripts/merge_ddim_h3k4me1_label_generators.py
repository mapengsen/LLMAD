#!/usr/bin/env python3
"""Audit and merge two label-specific H3K4me1 DDIM outputs at 1:1."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from tqdm.auto import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_ddim_h3k4me1 as base  # noqa: E402


EXPECTED_REAL_TRAIN_ROWS = 30_000
EXPECTED_REAL_TEST_ROWS = 3_000
EXPECTED_PER_LABEL = 15_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label0-dir", type=Path, required=True)
    parser.add_argument("--label1-dir", type=Path, required=True)
    parser.add_argument("--raw-train-parquet", type=Path, required=True)
    parser.add_argument("--raw-test-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count-per-label", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def canonical_keys(sequences: Iterable[str], description: str) -> set[str]:
    return {
        base.canonical_key(str(sequence).strip().upper())
        for sequence in tqdm(sequences, desc=description, unit="seq", leave=False)
    }


def load_real(path: Path, expected_rows: int | None) -> pd.DataFrame:
    frame = base.load_training_frame(path, -1)
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"{path} 应有 {expected_rows} 行，实际 {len(frame)}。")
    return frame


def load_generator(
    generator_dir: Path, label: int, expected_count: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    generator_dir = generator_dir.expanduser().resolve()
    required = {
        "SUCCESS": generator_dir / "SUCCESS",
        "manifest": generator_dir / "generation_manifest.json",
        "synthetic": generator_dir / "synthetic_train.csv",
        "model": generator_dir / "diffusion_ema.pt",
        "checkpoint": generator_dir / "checkpoint_last.pt",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"label {label} 生成器产物不完整，缺少 {missing}：{generator_dir}"
        )
    manifest = json.loads(required["manifest"].read_text(encoding="utf-8"))
    expected_manifest = {
        "status": "complete",
        "generator_label": label,
        "generator_training_fold_zero_based": 0,
        "generator_training_fold_one_based": 1,
        "num_folds": 4,
        "fold_seed": 42,
        "synthetic_rows": expected_count,
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in expected_manifest.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"label {label} manifest 不兼容：{mismatches}")

    frame = pd.read_csv(required["synthetic"])
    if set(frame.columns) < {"sequence", "label"}:
        raise ValueError(f"label {label} synthetic 缺少 sequence/label 列。")
    frame = frame.loc[:, ["sequence", "label"]].copy()
    frame["sequence"] = frame["sequence"].astype(str).str.strip().str.upper()
    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype(int)
    if len(frame) != expected_count or set(frame["label"].unique()) != {label}:
        raise ValueError(
            f"label {label} synthetic 应为 {expected_count} 条单标签数据。"
        )
    if not frame["sequence"].str.len().eq(base.SEQUENCE_LENGTH).all():
        raise ValueError(f"label {label} synthetic 序列长度不是 1000。")
    if not frame["sequence"].str.fullmatch(r"[ACGT]+").all():
        raise ValueError(f"label {label} synthetic 含非法 DNA 字符。")
    keys = canonical_keys(frame["sequence"], f"审计 label{label} synthetic")
    if len(keys) != len(frame):
        raise ValueError(f"label {label} synthetic 存在重复或反向互补重复。")
    if base.sha256_file(required["model"]) != manifest.get("model_sha256"):
        raise RuntimeError(f"label {label} model SHA256 与 manifest 不一致。")
    return frame.reset_index(drop=True), manifest


def atomic_csv_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_json_write(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.expected_count_per_label <= 0:
        raise ValueError("expected-count-per-label 必须为正数。")
    if not args.smoke_test and args.expected_count_per_label != EXPECTED_PER_LABEL:
        raise ValueError("正式运行每个标签固定为 15,000 条。")
    expected_train_rows = None if args.smoke_test else EXPECTED_REAL_TRAIN_ROWS
    expected_test_rows = None if args.smoke_test else EXPECTED_REAL_TEST_ROWS
    real_train = load_real(args.raw_train_parquet, expected_train_rows)
    real_test = load_real(args.raw_test_parquet, expected_test_rows)
    label0, manifest0 = load_generator(
        args.label0_dir, 0, args.expected_count_per_label
    )
    label1, manifest1 = load_generator(
        args.label1_dir, 1, args.expected_count_per_label
    )

    label0_keys = canonical_keys(label0["sequence"], "构建 label0 canonical keys")
    label1_keys = canonical_keys(label1["sequence"], "构建 label1 canonical keys")
    cross_label_overlap = len(label0_keys & label1_keys)
    if cross_label_overlap:
        raise RuntimeError(
            f"label0 与 label1 synthetic 有 {cross_label_overlap} 条 canonical 重合。"
        )
    real_train_keys = canonical_keys(real_train["sequence"], "审计 real train")
    real_test_keys = canonical_keys(real_test["sequence"], "审计 fixed test")
    synthetic_keys = label0_keys | label1_keys
    train_overlap = len(synthetic_keys & real_train_keys)
    test_overlap = len(synthetic_keys & real_test_keys)
    if train_overlap or test_overlap:
        raise RuntimeError(
            f"synthetic 与真实数据重叠：train={train_overlap}, test={test_overlap}。"
        )
    if manifest0["model_sha256"] == manifest1["model_sha256"]:
        raise RuntimeError("label0/label1 的 DDIM 模型完全相同，独立性校验失败。")
    split_fields = (
        "fold_training_indices_sha256",
        "fold_validation_indices_sha256",
        "fold_training_rows",
        "fold_validation_rows_excluded",
    )
    if any(manifest0.get(field) != manifest1.get(field) for field in split_fields):
        raise RuntimeError("两个生成器没有使用同一个 Fold 1 划分。")

    combined = pd.concat([label0, label1], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    counts = combined["label"].value_counts().sort_index().to_dict()
    expected_counts = {
        0: args.expected_count_per_label,
        1: args.expected_count_per_label,
    }
    if counts != expected_counts:
        raise RuntimeError(f"合并后的标签比例不是 1:1：{counts}")

    task_dir = args.output_dir.expanduser().resolve() / "H3K4me1"
    label0_path = task_dir / "synthetic_label0.csv"
    label1_path = task_dir / "synthetic_label1.csv"
    combined_path = task_dir / "synthetic_train.csv"
    atomic_csv_write(label0, label0_path)
    atomic_csv_write(label1, label1_path)
    atomic_csv_write(combined, combined_path)
    manifest = {
        "status": "complete",
        "experiment": "revised NT H3K4me1 two label-specific Fold-1 DDIM generators",
        "generator_count": 2,
        "generator_training_fold_zero_based": 0,
        "generator_training_fold_one_based": 1,
        "num_folds": 4,
        "fold_seed": 42,
        "real_training_pool_rows": int(len(real_train)),
        "fixed_real_test_rows": int(len(real_test)),
        "fold_training_rows": int(manifest0["fold_training_rows"]),
        "fold_validation_rows_excluded": int(
            manifest0["fold_validation_rows_excluded"]
        ),
        "fold_training_indices_sha256": manifest0[
            "fold_training_indices_sha256"
        ],
        "generators": {
            "0": {
                "directory": str(args.label0_dir.expanduser().resolve()),
                "training_rows": int(manifest0["label_training_rows"]),
                "synthetic_rows": int(len(label0)),
                "model_sha256": manifest0["model_sha256"],
            },
            "1": {
                "directory": str(args.label1_dir.expanduser().resolve()),
                "training_rows": int(manifest1["label_training_rows"]),
                "synthetic_rows": int(len(label1)),
                "model_sha256": manifest1["model_sha256"],
            },
        },
        "published_synthetic": {
            "path": str(combined_path),
            "rows": int(len(combined)),
            "label_counts": {str(key): int(value) for key, value in counts.items()},
            "label0_to_label1_ratio": "1:1",
            "sha256": base.sha256_file(combined_path),
        },
        "reuse_policy": (
            "the exact same Fold 1 synthetic pool is appended only to the "
            "training partition of all four DNABERT-2 folds"
        ),
        "validation_and_fixed_test_rows_real_only": True,
        "protocol_limitation": (
            "Fold 1 generator source is isolated from Fold 1 validation and the "
            "fixed test. When its synthetic pool is reused in folds 2-4, those "
            "generators were trained on the real rows used as validation by folds 2-4."
        ),
        "audits": {
            "cross_label_synthetic_overlap": cross_label_overlap,
            "synthetic_vs_real_train_overlap": train_overlap,
            "synthetic_vs_fixed_test_overlap": test_overlap,
            "generator_models_distinct": True,
            "synthetic_unique_or_reverse_complement_unique": True,
        },
        "smoke_test": bool(args.smoke_test),
    }
    manifest_path = task_dir / "two_label_ddim_generators_manifest.json"
    atomic_json_write(manifest, manifest_path)
    (task_dir / "SUCCESS").write_text("completed\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "synthetic_rows": int(len(combined)),
                "label_counts": manifest["published_synthetic"]["label_counts"],
                "output": str(combined_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
