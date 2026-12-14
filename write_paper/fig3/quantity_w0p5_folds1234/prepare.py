#!/usr/bin/env python3
"""Fig. 3a quantity grid rerun with weighted joint training (generated-row loss weight 0.5).

Design (user decisions 2026-12-01):
  * models DNABERT-2, Enformer, GROVER, HyenaDNA (large-1m); five NT tasks; +50 ... +5,000 generated rows
  * generated rows weight 0.5, real rows 1 (batch loss = sum w*CE / sum w, Methods eq. 1)
  * folds 1, 2, 3, 4 of ONE 10-fold split: sklearn KFold(10, shuffle=True, random_state=42) over
    real_kfold_pool.csv of the +100 data folder (the order used by all quantities except enhancers +50)
  * hyperparameters = the ones of the current Fig. 3a runs: DNABERT-2 and Enformer the configuration
    selected per task AND quantity in their grids (best_results.csv); GROVER per task; HyenaDNA 5e-4/64
  * every run in BF16
  * no weight-1 baseline (user: 不跑)

  python prepare.py          # build/verify outputs/w0p5_folds1234/{data,experiment.json}; idempotent
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "outputs" / "w0p5_folds1234"
DATA = OUT / "data"

TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
QUANTITIES = (50, 100, 200, 500, 1000, 2000, 5000)
MODELS = ("dnabert2", "enformer", "grover", "hyenadna")
FOLDS = (1, 2, 3, 4)
TOTAL_FOLDS = 10
SEED = 42
SYNTHETIC_WEIGHT = 0.5
PRECISION = "bf16"
CANONICAL_QUANTITY = 100
LENGTHS = dict(enhancers=400, promoter_all=300, H2AFZ=1000, H3K4me1=1000, splice_sites_donors=600)
TEST_ROWS = dict(enhancers=3000, promoter_all=1584, H2AFZ=3000, H3K4me1=3000, splice_sites_donors=3000)


def source_dir(quantity: int) -> Path:
    return ROOT / "data" / f"NT_real_plus_synthetic_kfold_dnabert2（{quantity}）"


DNABERT2_BEST = ROOT / "outputs/dnabert2_llm_quantity_grid_fp32_20260906/best_results.csv"
ENFORMER_BEST = ROOT / "outputs/enformer_llm_quantity_grid_bf16_5fold_20260907/best_results.csv"
# GROVER quantity runs (completed_training_results_20261012.md, also llm-enhanced-DNA.xlsx header).
GROVER_HP = dict(enhancers=(5e-5, 32), promoter_all=(1e-5, 128), H2AFZ=(1e-5, 64), H3K4me1=(5e-5, 128),
                 splice_sites_donors=(5e-5, 16))
HYENA_HP = (5e-4, 64)  # run_hyenadna_quantity_resume.py, every task
MODEL_PATHS = dict(
    dnabert2=ROOT / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M",
    enformer=ROOT / "compared_models/models/enformer-pytorch/weights/enformer-official-rough",
    grover=ROOT / "compared_models/models/GROVER/model",
    hyenadna=ROOT / "compared_models/models/hyena-dna/weights/hyenadna-large-1m-seqlen-hf",
)
ENFORMER_REPO = ROOT / "compared_models/models/enformer-pytorch"
# Settings of the original runs that are not hyperparameters of the grid.
EPOCHS = dict(grover=1000, hyenadna=10000, enformer=1000)  # early stopping (patience 5) ends every run
MAX_LENGTH = dict(grover=512, hyenadna=None)  # hyenadna: sequence length + 1 (run_downstream default)
DNABERT2_MAX_FOLD_RESTARTS = 2  # protocol of the BF16 DNABERT-2 grid (collapsed fold -> new seed)
# Enformer batches: "appended" = original order (generated rows end up in batches of their own, where the
# per-batch weighted mean cancels w); "mixed" = one fixed random order of the training rows. Pending the
# user's decision (asked 2026-12-01); worker.run_enformer explains it.
ENFORMER_TRAIN_ORDER = "mixed"
MINUTES = dict(dnabert2=dict(enhancers=10, promoter_all=8, H2AFZ=12, H3K4me1=25, splice_sites_donors=25),
               enformer=dict(enhancers=19, promoter_all=18, H2AFZ=17, H3K4me1=15, splice_sites_donors=31),
               grover=dict(enhancers=15, promoter_all=15, H2AFZ=25, H3K4me1=25, splice_sites_donors=20),
               hyenadna=dict(enhancers=15, promoter_all=15, H2AFZ=25, H3K4me1=25, splice_sites_donors=20))
CODE_FILES = ("prepare.py", "weighting.py", "worker.py", "code/dnabert2/train_nt_kfold.py", "code/dnabert2/train.py",
              "code/enformer/train_enformer_nt_gb_onefold.py")
EXTERNAL_CODE = ("compared_models/scripts/downstream_hf.py", "compared_models/scripts/downstream_runtime.py",
                 "compared_models/scripts/run_downstream.py", "compared_models/scripts/run_generator_augmentation.py",
                 "compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{__import__('os').getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_rows(path: Path) -> list[tuple[str, int]]:
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        return [(row["sequence"], int(row["label"])) for row in reader]


def kfold_indices(size: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import KFold
    return [(tr.astype(np.int64), va.astype(np.int64))
            for tr, va in KFold(n_splits=TOTAL_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(size))]


def best_table(path: Path) -> dict[tuple[str, int], dict]:
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    table = {}
    for row in rows:
        key = (row["task"], int(row["quantity"]))
        if key in table:
            raise ValueError(f"duplicate best row {key} in {path}")
        table[key] = row
    return table


def copy_if_needed(source: Path, target: Path) -> None:
    if target.exists():
        if digest(target) != digest(source):
            raise ValueError(f"{target} exists with different content")
        return
    tmp = target.with_suffix(target.suffix + ".tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(target)


def build_task_data(task: str) -> dict:
    """Per-quantity folders for the DNABERT-2 engine (also read by the other adapters)."""
    canonical = source_dir(CANONICAL_QUANTITY) / task
    pool_rows = read_rows(canonical / "real_kfold_pool.csv")
    test_rows = read_rows(canonical / "test.csv")
    if len(pool_rows) != 30000 or len(test_rows) != TEST_ROWS[task]:
        raise ValueError(f"{task}: unexpected real pool/test size {len(pool_rows)}/{len(test_rows)}")
    canonical_sha = {name: digest(canonical / name) for name in ("real_kfold_pool.csv", "train.csv", "dev.csv", "test.csv")}
    pool_set = sorted(pool_rows)
    folders = {}
    for quantity in QUANTITIES:
        source = source_dir(quantity) / task
        summary = json.loads((source / "conversion_summary.json").read_text())
        for name in ("train.csv", "dev.csv", "test.csv"):
            if digest(source / name) != canonical_sha[name]:
                raise ValueError(f"{task} n{quantity}: {name} differs from the +{CANONICAL_QUANTITY} folder")
        source_pool_sha = digest(source / "real_kfold_pool.csv")
        if source_pool_sha != canonical_sha["real_kfold_pool.csv"]:
            if sorted(read_rows(source / "real_kfold_pool.csv")) != pool_set:
                raise ValueError(f"{task} n{quantity}: real pool is not the same rows as the canonical pool")
        synthetic = read_rows(source / "synthetic_train.csv")
        counts = [sum(1 for _, y in synthetic if y == label) for label in (0, 1)]
        if len(synthetic) != quantity or counts != [quantity // 2, quantity // 2]:
            raise ValueError(f"{task} n{quantity}: synthetic rows {len(synthetic)} labels {counts}")
        if any(len(s) != LENGTHS[task] for s, _ in synthetic):
            raise ValueError(f"{task} n{quantity}: synthetic sequence length")
        target = DATA / task / f"n{quantity}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("real_kfold_pool.csv", "train.csv", "dev.csv", "test.csv"):
            copy_if_needed(canonical / name, target / name)
        copy_if_needed(source / "synthetic_train.csv", target / "synthetic_train.csv")
        combined = target / "combined_train.csv"  # audit artifact: real pool followed by the generated rows
        content = (canonical / "real_kfold_pool.csv").read_bytes()
        synthetic_lines = (source / "synthetic_train.csv").read_bytes().splitlines(keepends=True)
        if synthetic_lines[0].strip() != b"sequence,label" or content.splitlines()[0].strip() != b"sequence,label":
            raise ValueError(f"{task} n{quantity}: unexpected CSV header")
        if not content.endswith(b"\n"):
            content += b"\n"
        content += b"".join(synthetic_lines[1:])
        if not combined.exists() or combined.read_bytes() != content:
            tmp = combined.with_suffix(".csv.tmp")
            tmp.write_bytes(content)
            tmp.replace(combined)
        summary["sha256"] = {name: digest(target / name) for name in
                             ("train.csv", "dev.csv", "test.csv", "real_kfold_pool.csv", "synthetic_train.csv",
                              "combined_train.csv")}
        summary["w0p5_folds1234_rebuild"] = {
            "note": "copy of the original folder; real_kfold_pool.csv/test.csv/train.csv/dev.csv taken from the +100 "
                    "folder so that every quantity uses the same pool order; combined_train.csv rebuilt as pool + "
                    "synthetic rows (audit only)",
            "source_folder": str(source.relative_to(ROOT)),
            "source_real_kfold_pool_sha256": source_pool_sha,
            "pool_order_replaced": source_pool_sha != canonical_sha["real_kfold_pool.csv"],
        }
        write_json(target / "conversion_summary.json", summary)
        folders[quantity] = dict(path=str(target), source=str(source),
                                 pool_order_replaced=source_pool_sha != canonical_sha["real_kfold_pool.csv"],
                                 sha256=summary["sha256"])
    # One fold plan per task (same real pool for every quantity).
    splits = kfold_indices(len(pool_rows))
    arrays = {}
    for fold in FOLDS:
        tr, va = splits[fold - 1]
        arrays[f"fold_{fold}_train_indices"], arrays[f"fold_{fold}_validation_indices"] = tr, va
    np.savez_compressed(DATA / task / "fold_indices.npz", **arrays)
    # The new folds 1 and 2 must be the historical DNABERT-2 grid folds 1 and 2 (same pool order and KFold).
    historical = best_table(DNABERT2_BEST)[(task, CANONICAL_QUANTITY)]["result_dir"].replace(
        "/bmcp_lvm_fs/hun/mps/llm_enhance_downstream", str(ROOT))
    old = np.load(Path(historical) / "selected_fold_indices.npz")
    for fold in (1, 2):
        for part in ("train", "validation"):
            key = f"fold_{fold}_{part}_indices"
            if not np.array_equal(np.sort(old[key]), np.sort(arrays[key])):
                raise ValueError(f"{task}: fold {fold} {part} indices differ from the historical DNABERT-2 grid")
    # downstream_runtime.real_folds (GROVER/HyenaDNA) must give the same folds.
    shuffled = np.random.RandomState(SEED).permutation(len(pool_rows))
    sizes = np.full(TOTAL_FOLDS, len(pool_rows) // TOTAL_FOLDS)
    sizes[:len(pool_rows) % TOTAL_FOLDS] += 1
    cursor = 0
    for fold, size in enumerate(sizes, 1):
        valid = np.sort(shuffled[cursor:cursor + size])
        cursor += size
        if fold in FOLDS and not np.array_equal(valid, np.sort(arrays[f"fold_{fold}_validation_indices"])):
            raise ValueError(f"{task}: downstream_runtime folds differ from KFold at fold {fold}")
    return dict(canonical=str(canonical), canonical_sha256=canonical_sha, folders=folders,
                fold_indices=str(DATA / task / "fold_indices.npz"),
                fold_indices_sha256=digest(DATA / task / "fold_indices.npz"),
                historical_fold_check=str(Path(historical) / "selected_fold_indices.npz"))


def hyperparameters():
    dnabert2, enformer = best_table(DNABERT2_BEST), best_table(ENFORMER_BEST)
    table = {}
    for task in TASKS:
        for quantity in QUANTITIES:
            d, e = dnabert2[task, quantity], enformer[task, quantity]
            table["dnabert2", task, quantity] = dict(
                learning_rate=float(d["learning_rate"]), batch_size=int(d["batch_size"]),
                original_precision=d["precision"], original_test_mcc=float(d["test_mcc"]),
                original_folds=d["selected_folds"], source=str(DNABERT2_BEST.relative_to(ROOT)))
            table["enformer", task, quantity] = dict(
                learning_rate=float(e["learning_rate"]), batch_size=int(e["batch_size"]),
                original_precision=e["precision"], original_test_mcc=float(e["test_mcc"]),
                original_folds=e["selected_folds"], source=str(ENFORMER_BEST.relative_to(ROOT)))
            lr, bs = GROVER_HP[task]
            table["grover", task, quantity] = dict(learning_rate=lr, batch_size=bs, original_precision="bf16",
                                                   source="completed_training_results_20261012.md")
            table["hyenadna", task, quantity] = dict(learning_rate=HYENA_HP[0], batch_size=HYENA_HP[1],
                                                     original_precision="bf16",
                                                     source="compared_models/scripts/run_hyenadna_quantity_resume.py")
    return table


def gpu_units(model: str, task: str, batch_size: int) -> int:
    """Two units per GPU. GROVER H2AFZ/H3K4me1 took 22-38 GB per job before, so they get a whole GPU."""
    if model == "grover" and task in ("H2AFZ", "H3K4me1"):
        return 2
    return 1


def prepare() -> dict:
    data = {task: build_task_data(task) for task in TASKS}
    hp = hyperparameters()
    jobs = []
    for model in MODELS:
        for task in TASKS:
            for quantity in QUANTITIES:
                for fold in FOLDS:
                    h = hp[model, task, quantity]
                    folder = data[task]["folders"][quantity]
                    jobs.append(dict(
                        id=f"{model}/{task}/n{quantity}/fold{fold}", model=model, task=task, quantity=quantity,
                        fold=fold, fold_zero_based=fold - 1, total_folds=TOTAL_FOLDS, seed=SEED,
                        learning_rate=h["learning_rate"], batch_size=h["batch_size"], precision=PRECISION,
                        synthetic_weight=SYNTHETIC_WEIGHT, hp_source=h,
                        data_dir=folder["path"], fold_indices=data[task]["fold_indices"],
                        model_path=str(MODEL_PATHS[model]), sequence_length=LENGTHS[task],
                        test_rows=TEST_ROWS[task], epochs=EPOCHS.get(model),
                        max_length=(MAX_LENGTH[model] or LENGTHS[task] + 1) if model in MAX_LENGTH else None,
                        max_fold_restarts=DNABERT2_MAX_FOLD_RESTARTS if model == "dnabert2" else 0,
                        enformer_train_order=ENFORMER_TRAIN_ORDER if model == "enformer" else None,
                        gpu_units=gpu_units(model, task, h["batch_size"]),
                        estimated_minutes=MINUTES[model][task] * (1.3 if quantity >= 2000 else 1.0)))
    config = dict(
        description="Fig. 3a quantity grid, weighted joint training w=0.5, KFold(10, seed 42) folds 1-4, BF16",
        created_by="write_paper/fig3/quantity_w0p5_folds1234/prepare.py",
        models=MODELS, tasks=TASKS, quantities=QUANTITIES, folds=FOLDS, total_folds=TOTAL_FOLDS, seed=SEED,
        synthetic_weight=SYNTHETIC_WEIGHT, precision=PRECISION,
        loss="batch loss = sum_i w_i CE_i / sum_i w_i; real w=1, generated w=0.5; validation/test unweighted",
        split="sklearn KFold(n_splits=10, shuffle=True, random_state=42) over real_kfold_pool.csv of the +100 folder",
        enformer_repo=str(ENFORMER_REPO), data=data,
        code_sha256={str(HERE / name): digest(HERE / name) for name in CODE_FILES}
        | {str(ROOT / name): digest(ROOT / name) for name in EXTERNAL_CODE},
        jobs=jobs)
    path = OUT / "experiment.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != json.loads(json.dumps(config)):
            raise ValueError("experiment.json exists and differs; refusing to overwrite (use a new output folder)")
    else:
        write_json(path, config)
    return config


if __name__ == "__main__":
    c = prepare()
    print(json.dumps(dict(jobs=len(c["jobs"]), experiment=str(OUT / "experiment.json"),
                          replaced_pool_order=[f"{t}/n{q}" for t in TASKS for q, f in c["data"][t]["folders"].items()
                                               if f["pool_order_replaced"]]), ensure_ascii=False))
