#!/usr/bin/env python3
"""One GPU, one (model, task, quantity, fold) job of the w=0.5 quantity grid.

Each model runs through the training code of its current Fig. 3a run; the only additions are the
per-row loss weights (weighting.py / the edited Enformer copy) and the fold choice:
  dnabert2  frozen engine copy code/dnabert2/train_nt_kfold.py (as outputs/dnabert2_llm_quantity_grid_*)
  enformer  code/enformer/train_enformer_nt_gb_onefold.py (copy + sample_weights), driven like
            outputs/enformer_llm_quantity_grid_bf16_5fold_20260907/code/train_enformer_grid.py
  grover, hyenadna  compared_models/scripts/downstream_hf.train_fold (as run_downstream.py)

  python worker.py --job-id dnabert2/enhancers/n100/fold1
  python worker.py --job-id ... --smoke DIR     # few-step pipeline check into DIR (no experiment pins)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

from prepare import HERE, OUT, ROOT, digest, read_rows, write_json
import weighting

sys.path.insert(0, str(ROOT / "compared_models/scripts"))


def fold_arrays(job):
    data = np.load(job["fold_indices"])
    return (data[f"fold_{job['fold']}_train_indices"].astype(np.int64),
            data[f"fold_{job['fold']}_validation_indices"].astype(np.int64))


# ----------------------------------------------------------------------------------------------- DNABERT-2
def run_dnabert2(job, directory, smoke=False):
    engine_dir = HERE / "code/dnabert2"
    sys.path.insert(0, str(engine_dir))
    import train_nt_kfold as core
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each job must see exactly one GPU")
    torch.set_num_threads(4)
    core.SUPPORTED_TRAIN_BATCH_SIZES = (16, 32, 64)
    core.SUPPORTED_LEARNING_RATES = (1e-5, 1e-4, 1e-3)
    core.EXPERIMENT_ENTRY_PROVENANCE = {"module": "quantity_w0p5_folds1234.worker", "source_file_name": "worker.py",
                                        "source_sha256": digest(Path(__file__)), "job": job["id"],
                                        "synthetic_weight": job["synthetic_weight"]}
    core.find_latest_checkpoint = lambda output_dir: None  # an interrupted fold restarts from scratch
    if smoke:  # same bypass as the grid's --grid-smoke: validate the protocol as if it were a full run
        import copy
        validate = core.validate_protocol_arguments

        def validate_smoke(model_args, data_args, training_args, cv_args):
            full = copy.copy(training_args)
            full.max_steps, full.num_train_epochs = -1, 1000
            validate(model_args, data_args, full, cv_args)

        core.validate_protocol_arguments = validate_smoke
        core.collapsed_fold_reasons = lambda metrics, *unused: [] if all(
            math.isfinite(float(metrics.get(k, float("nan")))) for k in ("validation_loss", "validation_mcc")
        ) else ["non-finite smoke metrics"]

    # --- weights: generated rows carry sample_weight, the collator batches it, the Trainer uses it.
    dataset_class, collator_class = core.SupervisedDataset, core.DataCollatorForSupervisedDataset
    original_getitem, original_call = dataset_class.__getitem__, collator_class.__call__

    def getitem(self, index):
        item = original_getitem(self, index)
        weight = getattr(self, "_w0p5_sample_weight", None)
        if weight is not None:
            item = dict(item)
            item[weighting.KEY] = weight
        return item

    def collate(self, instances):
        return weighting.add_weights_to_batch(original_call(self, instances), instances)

    dataset_class.__getitem__, collator_class.__call__ = getitem, collate
    original_load = core.load_datasets

    def load_datasets(data_args, tokenizer, cv_args):
        loaded = original_load(data_args, tokenizer, cv_args)
        if loaded.synthetic_train is None or len(loaded.synthetic_train) != job["quantity"]:
            raise ValueError("generated rows missing or wrong count")
        loaded.synthetic_train._w0p5_sample_weight = float(job["synthetic_weight"])
        return loaded

    core.load_datasets = load_datasets
    core.transformers.Trainer = weighting.make_weighted_trainer(core.transformers.Trainer)

    build = core.build_model

    def build_checked(model_name_or_path, model_args, training_args, num_labels, padding_token_id):
        model = build(model_name_or_path, model_args, training_args, num_labels, padding_token_id)
        if any(not p.requires_grad for p in model.parameters()):
            raise RuntimeError("Expected full fine-tuning")
        dtypes = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
        if not training_args.bf16 or training_args.fp16 or dtypes != ["torch.float32"]:
            raise RuntimeError(f"Expected BF16 autocast with float32 parameters: {training_args.bf16} {dtypes}")
        write_json(directory / "precision_audit.json", dict(bf16=training_args.bf16, fp16=training_args.fp16,
                                                            tf32=training_args.tf32, parameter_dtypes=dtypes))
        return model

    core.build_model = build_checked
    write = core.write_json
    expected_train, expected_valid = fold_arrays(job)

    def audited_write(path, payload):
        path = Path(path)
        if path.name == "fold_plan.json":
            generated = np.load(path.parent / "selected_fold_indices.npz")
            for part, expected in (("train", expected_train), ("validation", expected_valid)):
                if not np.array_equal(np.sort(generated[f"fold_{job['fold']}_{part}_indices"]), np.sort(expected)):
                    raise ValueError("Engine fold indices differ from fold_indices.npz")
            row = payload["folds"][0]
            if (row["real_train_size"], row["synthetic_train_size"], row["validation_size"]) != (
                    27000, job["quantity"], 3000):
                raise ValueError(f"Unexpected fold sizes {row}")
            write_json(directory / "fold_audit.json", dict(job=job["id"], indices_match_fold_indices_npz=True,
                                                           real_train_rows=27000, synthetic_rows=job["quantity"]))
        write(path, payload)

    core.write_json = audited_write
    engine_output = directory / "engine"
    argv = [str(Path(__file__)), "--model_name_or_path", job["model_path"], "--data_path", job["data_dir"],
            "--output_dir", str(engine_output), "--run_name", job["id"].replace("/", "_"),
            "--learning_rate", str(job["learning_rate"]), "--per_device_train_batch_size", str(job["batch_size"]),
            "--per_device_eval_batch_size", "64", "--gradient_accumulation_steps", "1",
            "--total_folds", str(job["total_folds"]), "--selected_fold_count", "1",
            "--selected_fold_ids", str(job["fold_zero_based"]), "--fold_seed", "42", "--seed", "42",
            "--data_seed", "42", "--bf16", "True", "--fp16", "False", "--tf32", "False",
            "--save_model", "True", "--save_only_model", "True", "--save_safetensors", "False",
            "--save_total_limit", "1", "--resume_kfold", "True", "--strict_resume_compatibility", "True",
            "--dataloader_num_workers", "0", "--disable_tqdm", "True", "--logging_strategy", "epoch",
            "--max_fold_restarts", str(job["max_fold_restarts"]), "--report_to", "none",
            "--synthetic_train_file", "synthetic_train.csv",
            # The Trainer's RemoveColumnsCollator would strip sample_weight from the rows before the
            # collator sees them. The engine's rows only carry input_ids/labels, so nothing else changes.
            "--remove_unused_columns", "False"]
    if smoke:
        argv += ["--max_steps", "2"]
    write_json(directory / "command.json", dict(argv=argv))
    sys.argv = argv
    core.train()
    fold_dir = engine_output / f"fold_{job['fold']}"
    result = json.loads((fold_dir / "fold_result.json").read_text())
    if result["fold_number_one_based"] != job["fold"] or result["synthetic_train_size"] != job["quantity"]:
        raise ValueError("Unexpected completed fold identity")
    validation = {k.removeprefix("validation_"): v for k, v in result["validation_metrics"].items()}
    test = {k.removeprefix("test_"): v for k, v in result["test_metrics"].items()}
    # Keep metrics and predictions, drop the exported weights of this new run (disk).
    removed = []
    for pattern in ("pytorch_model.bin", "model.safetensors", "checkpoint-*", "attempt_*/pytorch_model.bin"):
        for path in fold_dir.glob(pattern):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            elif path.is_file():
                path.unlink()
            removed.append(str(path.relative_to(directory)))
    return dict(validation=validation, test=test, training_seed=result["training_seed"],
                selected_attempt=result["selected_attempt_number_one_based"],
                attempts=len(result.get("attempts", [])), removed_weights=removed)


# ----------------------------------------------------------------------------------------------- Enformer
def run_enformer(job, directory, smoke=False):
    import torch
    sys.path.insert(0, str(HERE / "code/enformer"))
    import train_enformer_nt_gb_onefold as core

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each job must see exactly one GPU")
    data_dir = Path(job["data_dir"])
    length = job["sequence_length"]
    real = read_rows(data_dir / "real_kfold_pool.csv")
    test = read_rows(data_dir / "test.csv")
    synthetic = read_rows(data_dir / "synthetic_train.csv")
    if any(len(s) != length for s, _ in real + test + synthetic):
        raise ValueError("sequence length")
    if len(synthetic) != job["quantity"]:
        raise ValueError("generated rows")
    pooled = real + synthetic
    data = core.TaskData([s for s, _ in pooled], np.asarray([y for _, y in pooled]), [s for s, _ in test],
                         np.asarray([y for _, y in test]), {"0": 0, "1": 1},
                         "canonical real NT pool + generated rows appended only to the fold training indices")
    train_real, validation = core.split_fold(len(real), job["total_folds"], job["fold_zero_based"], job["seed"])
    expected_train, expected_valid = fold_arrays(job)
    if not (np.array_equal(np.sort(train_real), np.sort(expected_train))
            and np.array_equal(np.sort(validation), np.sort(expected_valid))):
        raise ValueError("Enformer split_fold differs from fold_indices.npz")
    train = np.concatenate([train_real, np.arange(len(real), len(pooled))]).astype(np.int64)
    # The length-bucket sampler sorts rows by length (stable) and cuts buckets of batch_size*8 rows. NT
    # sequences of a task all have one length, so with the original order (generated rows appended) the
    # generated rows form their own buckets and batches, and the per-batch weighted mean makes w a no-op
    # there. "mixed" puts the training rows in one fixed random order so that batches mix real and
    # generated rows as in the other three models; "appended" keeps the original order.
    if job["enformer_train_order"] == "mixed":
        train = train[np.random.RandomState(job["seed"] + job["fold"]).permutation(len(train))]
    elif job["enformer_train_order"] != "appended":
        raise ValueError(job["enformer_train_order"])
    weights = np.ones(len(pooled), dtype=np.float32)
    weights[len(real):] = job["synthetic_weight"]
    params = SimpleNamespace(family="nt", task=job["task"], nt_root=data_dir, gb_root=data_dir,
                             model_repo=ROOT / "compared_models/models/enformer-pytorch",
                             checkpoint=Path(job["model_path"]), output_dir=directory / "enformer",
                             fold_id=job["fold_zero_based"], num_folds=job["total_folds"], seed=job["seed"],
                             learning_rate=float(job["learning_rate"]), batch_size=job["batch_size"], num_workers=4,
                             max_epochs=1 if smoke else job["epochs"], eval_every_epochs=1,
                             early_stopping_patience=5, scheduler_patience=1, scheduler_factor=0.5,
                             bucket_size_multiplier=8, precision="bf16", overwrite=False, check_only=False)
    core.validate_args(params)
    write_json(directory / "fold_audit.json", dict(job=job["id"], indices_match_fold_indices_npz=True,
                                                   real_train_rows=len(train_real), synthetic_rows=len(synthetic),
                                                   validation_rows=len(validation),
                                                   synthetic_weight=job["synthetic_weight"]))
    try:
        core.train(params, data, core.task_summary(data), split_indices=(train, validation), sample_weights=weights)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    result = json.loads((params.output_dir / "result.json").read_text())
    audit = json.loads((params.output_dir / "precision_audit.json").read_text())
    if not audit["bf16_autocast"] or audit["fp16"] or audit["parameter_dtypes"] != ["torch.float32"]:
        raise RuntimeError("Enformer precision audit failed")
    best = result["best_validation"]
    reasons = [] if smoke else [r for r, bad in (
        ("non-finite validation", not all(math.isfinite(float(best.get(k, float("nan")))) for k in ("mcc", "loss"))),
        ("best validation MCC <= 0", float(best.get("mcc", 0)) <= 0),
        ("predictions cover one class", int(best.get("predicted_class_count", 0)) < 2)) if bad]
    if reasons:  # Enformer grid rule: a collapsed fold fails, no retries
        raise RuntimeError(f"collapsed fold: {'; '.join(reasons)}")
    checkpoint = params.output_dir / "best_valid.ckpt"
    if checkpoint.is_file():
        checkpoint.unlink()
    return dict(validation=best, test=result["test"], best_epoch_zero_based=result["best_epoch_zero_based"],
                optimizer_updates=result["optimizer_updates"], removed_weights=[str(checkpoint.relative_to(directory))])


# ----------------------------------------------------------------------------------------------- GROVER / HyenaDNA
def install_hf_weighting():
    """Patch downstream_hf (and its EvoAug backend trainer) so that a training frame with a ``weight``
    column yields weighted batches. Frames without the column (validation, test) are unchanged."""
    import downstream_hf as hf
    evo = hf.evo_backend()
    if getattr(hf, "_w0p5_installed", False):
        return hf
    hf._w0p5_installed = True
    evo.BaselineSchedulerTrainer = weighting.make_weighted_trainer(evo.BaselineSchedulerTrainer)

    class WeightedRawSequenceDataset(evo.RawSequenceDataset):
        def __init__(self, sequences, labels, weights):
            super().__init__(sequences, labels)
            self.weights = np.asarray(weights, dtype=np.float32)
            if len(self.weights) != len(self.sequences) or not np.all(self.weights > 0):
                raise ValueError("weights")

        def __getitem__(self, index):
            item = super().__getitem__(index)
            item[weighting.KEY] = float(self.weights[index])
            return item

    original_raw = hf.raw_dataset
    hf.raw_dataset = lambda frame: (WeightedRawSequenceDataset(frame.sequence.tolist(), frame.label.to_numpy(),
                                                               frame.weight.to_numpy())
                                    if "weight" in frame.columns else original_raw(frame))
    original_call = hf.SequenceCollator.__call__
    hf.SequenceCollator.__call__ = lambda self, rows: weighting.add_weights_to_batch(original_call(self, rows), rows)
    return hf


def run_hf(job, directory, smoke=False):
    import pandas as pd
    import torch
    import downstream_runtime as runtime

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each job must see exactly one GPU")
    torch.set_num_threads(4)
    hf = install_hf_weighting()

    data_dir = Path(job["data_dir"])
    length = job["sequence_length"]
    pool = runtime.read_frame(data_dir / "real_kfold_pool.csv", length)
    test = runtime.read_frame(data_dir / "test.csv", length)
    folds = runtime.real_folds(len(pool), job["total_folds"], job["seed"])
    train_indices, valid_indices = folds[job["fold"] - 1]
    expected_train, expected_valid = fold_arrays(job)
    if not (np.array_equal(np.sort(train_indices), np.sort(expected_train))
            and np.array_equal(np.sort(valid_indices), np.sort(expected_valid))):
        raise ValueError("downstream_runtime folds differ from fold_indices.npz")
    args = SimpleNamespace(model=job["model"], dataset=job["task"], model_path=Path(job["model_path"]),
                           max_length=job["max_length"], seed=job["seed"], learning_rate=float(job["learning_rate"]),
                           batch_size=job["batch_size"], gradient_accumulation_steps=1, precision="bf16",
                           device="cuda", augmentation="none", early_stopping_patience=5, output_root=directory,
                           epochs=1 if smoke else job["epochs"], num_synthetic=job["quantity"],
                           synthetic_file=data_dir / "synthetic_train.csv", generator_output=None,
                           evoaug_max_augs=[1, 2, 3], evoaug_finetune_epochs=5, num_folds=job["total_folds"])
    forbidden = {runtime.canonical(s) for s in pd.concat([pool, test]).sequence}
    # Same selection/shuffle of the generated rows as run_downstream.py --num-synthetic N.
    generated, source_hash = runtime.synthetic_frame(args, job["fold"], None, forbidden)
    real_train = pool.iloc[train_indices].reset_index(drop=True)
    valid = pool.iloc[valid_indices].reset_index(drop=True)
    train = pd.concat([real_train.assign(weight=1.0), generated.assign(weight=float(job["synthetic_weight"]))],
                      ignore_index=True)
    if smoke:
        train = pd.concat([train.iloc[:2000], train.iloc[len(real_train):]], ignore_index=True)
        valid, test = valid.iloc[:500], test.iloc[:500]
    write_json(directory / "fold_audit.json", dict(job=job["id"], indices_match_fold_indices_npz=True,
                                                   real_train_rows=int((train.weight == 1.0).sum()),
                                                   synthetic_rows=int((train.weight != 1.0).sum()),
                                                   validation_rows=len(valid), test_rows=len(test),
                                                   synthetic_source_sha256=source_hash,
                                                   synthetic_weight=job["synthetic_weight"]))
    fold_dir = directory / f"fold_{job['fold']}"
    result = hf.train_fold(args, train, valid, test, fold_dir, job["fold"])
    validation = {k.removeprefix("eval_"): v for k, v in result["validation"].items() if k.startswith("eval_")}
    removed = []
    for path in (fold_dir / "training/model", fold_dir / "training/checkpoints", fold_dir / "evaluation/checkpoints"):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
            removed.append(str(path.relative_to(directory)))
    return dict(validation=validation, test=result["test"], removed_weights=removed)


# ----------------------------------------------------------------------------------------------- driver
def valid_result(path, job, experiment_sha):
    try:
        r = json.loads(Path(path).read_text())
        if r["status"] != "complete" or r["job"] != job or r["experiment_sha256"] != experiment_sha:
            return None
        if not all(math.isfinite(float(r[s]["mcc"])) for s in ("test", "validation")):
            return None
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None


RUNNERS = dict(dnabert2=run_dnabert2, enformer=run_enformer, grover=run_hf, hyenadna=run_hf)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--smoke", type=Path, help="pipeline check: few steps, output into this folder")
    args = parser.parse_args()
    config = json.loads((OUT / "experiment.json").read_text())
    job = next(j for j in config["jobs"] if j["id"] == args.job_id)
    if args.smoke is None:
        for path, sha in config["code_sha256"].items():
            if digest(Path(path)) != sha:
                raise ValueError(f"Code changed since prepare.py: {path}")
        for name, sha in config["data"][job["task"]]["folders"][str(job["quantity"])]["sha256"].items():
            if digest(Path(job["data_dir"]) / name) != sha:
                raise ValueError(f"Data changed since prepare.py: {name}")
        if digest(Path(job["fold_indices"])) != config["data"][job["task"]]["fold_indices_sha256"]:
            raise ValueError("fold_indices.npz changed")
        directory = OUT / "runs" / job["id"]
        experiment_sha = digest(OUT / "experiment.json")
        if valid_result(directory / "result.json", job, experiment_sha):
            print(json.dumps(dict(event="skip_complete", id=job["id"])), flush=True)
            return
        if directory.exists() and any(directory.iterdir()):  # earlier attempt: keep it aside, start clean
            directory.rename(directory.with_name(f"{directory.name}.incomplete.{time.strftime('%Y%m%dT%H%M%S')}"))
    else:
        directory = args.smoke / job["id"]
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "job.json", job)
    started = time.time()
    result = RUNNERS[job["model"]](job, directory, smoke=args.smoke is not None)
    for split in ("test", "validation"):
        if not math.isfinite(float(result[split]["mcc"])):
            raise ValueError(f"non-finite {split} MCC")
    result.update(status="complete", job=job, experiment_sha256=digest(OUT / "experiment.json"),
                  smoke=args.smoke is not None, wall_seconds=time.time() - started, host=os.uname().nodename,
                  gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    write_json(directory / "result.json", result)
    print(json.dumps(dict(event="complete", id=job["id"], test_mcc=result["test"]["mcc"],
                          validation_mcc=result["validation"]["mcc"], minutes=round(result["wall_seconds"] / 60, 1))),
          flush=True)


if __name__ == "__main__":
    main()
