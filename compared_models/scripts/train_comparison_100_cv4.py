#!/usr/bin/env python3
"""One single-GPU comparison fold, retaining selected weights only in CPU RAM.

Version 1: reuse local DNABERT-2 and Enformer model/data adapters; support full
finetuning with offline +100 or legacy two-stage EvoAug, without disk checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from run_comparison_100_cv4 import ROOT, LENGTHS, digest, read_rows, write_json


def cpu_state(model):
    # clone() is essential: CPU tensors must not alias the live model state.
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def finite_metrics(metrics):
    for name in ("loss", "mcc"):
        if not math.isfinite(float(metrics[name])):
            raise FloatingPointError(f"Non-finite {name}: {metrics}")
    return metrics


def load_evo():
    directory = ROOT / "compared_models/models/DNABERT_2/finetune"
    sys.path.insert(0, str(directory))
    import train_nt_evoaug_kfold
    return train_nt_evoaug_kfold


def audit_model(model, precision, directory):
    import torch
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    if total != trainable or dtypes != ["torch.float32"]:
        raise RuntimeError(f"Full FP32-parameter finetuning audit failed: {total=} {trainable=} {dtypes=}")
    write_json(directory / "precision_audit.json", dict(total_parameters=total, trainable_parameters=trainable,
        parameter_dtypes=dtypes, precision=precision, bf16_autocast=precision == "bf16", fp16=False,
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), device_count=torch.cuda.device_count(),
        tf32=False, checkpoint_storage="CPU RAM only; no files"))


def train_dnabert(job, config, train_rows, valid_rows, directory, max_augs=None, model=None, stage=1):
    import numpy as np
    import torch
    import transformers
    from transformers.trainer_utils import IntervalStrategy
    evo = load_evo()
    evo.set_global_seed(config["seed"])
    tokenizer = evo.load_tokenizer(Path(config["model_paths"]["dnabert2"]))
    if model is None:
        model = evo.load_model(Path(config["model_paths"]["dnabert2"])).float()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    augmentation = evo.EvoAugStringAdapter(max_augs_per_seq=max_augs) if max_augs is not None else None
    def dataset(rows, augment=None):
        return evo.RawSequenceDataset([sequence for sequence, _ in rows],
            np.asarray([label for _, label in rows]), augmentation=augment)
    evoaug = job["method"] == "EvoAug"
    monitor = "loss" if evoaug else "mcc"
    patience = 10 if evoaug else 5
    epochs = 5 if stage == 2 else (100 if evoaug else 1000)
    args = evo.training_arguments(directory, directory.name, config["seed"], job["learning_rate"],
        job["batch_size"], job["batch_size"], 2, stage, config["smoke"], epochs=epochs, precision=job["precision"])
    args.save_strategy = IntervalStrategy.NO
    args.load_best_model_at_end = False
    args.metric_for_best_model = monitor
    args.greater_is_better = monitor == "mcc"
    args.disable_tqdm = True
    args.logging_steps = 10
    args.dataloader_num_workers = 0 if config["smoke"] else 2

    class MemorySelection(transformers.TrainerCallback):
        def __init__(self):
            self.best = None
            self.best_metrics = None
            self.best_epoch = None
            self.weights = None
            self.bad_epochs = 0
            self.active = True
            self.history = []

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if not self.active:
                return control
            values = finite_metrics(evo.normalized_metrics(metrics, "eval"))
            score = values[monitor]
            improved = self.best is None or (score < self.best if monitor == "loss" else score > self.best)
            if improved:
                self.best, self.best_metrics, self.best_epoch = score, values, float(state.epoch)
                self.bad_epochs = 0
                if stage == 1:
                    self.weights = cpu_state(model)
            else:
                self.bad_epochs += 1
            self.history.append(dict(epoch=float(state.epoch), step=state.global_step,
                validation=values, improved=improved, selection_metric=monitor))
            write_json(directory / "history.json", self.history)
            if stage == 1 and self.bad_epochs >= patience:
                control.should_training_stop = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            self.active = False

    class NoCheckpointTrainer(evo.BaselineSchedulerTrainer):
        def _save_checkpoint(self, *args, **kwargs):
            raise RuntimeError("Checkpoint writing is disabled for this experiment")

        def save_model(self, *args, **kwargs):
            raise RuntimeError("Model export is disabled for this experiment")

    callback = MemorySelection()
    trainer = NoCheckpointTrainer(model=model, args=args, train_dataset=dataset(train_rows, augmentation),
        eval_dataset=dataset(valid_rows), data_collator=evo.TokenizeCollator(tokenizer),
        compute_metrics=evo.compute_metrics, preprocess_logits_for_metrics=evo.preprocess_logits_for_metrics,
        processing_class=tokenizer, callbacks=[callback])
    audit_model(model, job["precision"], directory)
    trainer.train()
    if stage == 1:
        if callback.weights is None:
            raise RuntimeError("No validation-selected in-memory state")
        model.load_state_dict(callback.weights)
    validation = finite_metrics(evo.normalized_metrics(trainer.evaluate(), "eval"))
    info = dict(stage=stage, max_augs=max_augs, train_rows=len(train_rows), validation=validation,
        selected_epoch=callback.best_epoch if stage == 1 else float(trainer.state.epoch),
        epochs_completed=float(trainer.state.epoch), optimizer_steps=trainer.state.global_step,
        selection_metric=monitor if stage == 1 else "final_epoch", checkpoint_saved=False)
    write_json(directory / "training_result.json", info)
    weights = callback.weights
    del trainer, callback, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return model, info, weights


def enformer_dataset(core, rows, augmentation=None):
    import numpy as np
    class AugmentedDataset(core.DNASequenceDataset):
        def __getitem__(self, index):
            sequence, label, source = super().__getitem__(index)
            return augmentation.apply(sequence), label, source
    dataset_type = AugmentedDataset if augmentation is not None else core.DNASequenceDataset
    dataset = dataset_type([sequence for sequence, _ in rows], np.asarray([label for _, label in rows]))
    if augmentation is not None:
        dataset.lengths += augmentation.insertion_max
    return dataset


def enformer_loader(core, rows, job, config, shuffle=False, augmentation=None):
    return core.build_loader(enformer_dataset(core, rows, augmentation), batch_size=job["batch_size"],
        num_workers=0 if config["smoke"] else 2, shuffle=shuffle, seed=config["seed"], bucket_size_multiplier=8)


def train_enformer(job, config, train_rows, valid_rows, directory, max_augs=None, model=None, stage=1):
    import torch
    import torch.nn.functional as F
    import train_enformer_nt_gb_onefold as core
    core.set_seed(config["seed"])
    device = torch.device("cuda", 0)
    if model is None:
        module = core.ensure_enformer_modules(Path(config["enformer_repo"]))
        backbone = module.from_pretrained(config["model_paths"]["enformer"], use_tf_gamma=False, local_files_only=True)
        model = core.EnformerClassifier(backbone, 2).float().to(device)
    audit_model(model, job["precision"], directory)
    augmentation = load_evo().EvoAugStringAdapter(max_augs_per_seq=max_augs) if max_augs is not None else None
    train_loader, sampler = enformer_loader(core, train_rows, job, config, shuffle=True, augmentation=augmentation)
    valid_loader, _ = enformer_loader(core, valid_rows, job, config)
    groups, _ = core.parameter_groups(model, 0.1)
    optimizer = torch.optim.AdamW(groups, lr=job["learning_rate"], betas=(0.9, 0.95), eps=1e-8, foreach=False)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    evoaug = job["method"] == "EvoAug"
    monitor, patience = ("loss", 10) if evoaug else ("mcc", 5)
    epochs = 1 if config["smoke"] else (5 if stage == 2 else (100 if evoaug else 1000))
    best, best_epoch, best_weights, bad_epochs, history, steps = None, None, None, 0, [], 0
    started = time.time()
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        model.train()
        for batch_number, (one_hot, labels, lengths, _) in enumerate(train_loader, 1):
            one_hot, labels, lengths = (value.to(device, non_blocking=True) for value in (one_hot, labels, lengths))
            optimizer.zero_grad(set_to_none=True)
            with core.autocast_context(job["precision"]):
                logits = model(one_hot, lengths)
            loss = F.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps % 10 == 0:
                print(json.dumps(dict(event="train", epoch=epoch + 1, step=steps,
                    loss=float(loss.detach()), elapsed_seconds=time.time() - started)), flush=True)
            if config["smoke"] and batch_number >= (1 if stage == 2 else 2):
                break
        validation = finite_metrics(core.evaluate(model, valid_loader, device, job["precision"]))
        scheduler.step(validation["mcc"])
        value = validation[monitor]
        improved = best is None or (value < best if monitor == "loss" else value > best)
        if improved:
            best, best_epoch, bad_epochs = value, epoch + 1, 0
            if stage == 1:
                best_weights = cpu_state(model)
        else:
            bad_epochs += 1
        event = dict(epoch=epoch + 1, step=steps, validation=validation, improved=improved,
            learning_rate=optimizer.param_groups[0]["lr"], elapsed_seconds=time.time() - started)
        history.append(event)
        write_json(directory / "history.json", history)
        print(json.dumps(dict(event="validation", **event)), flush=True)
        if stage == 1 and bad_epochs >= patience:
            break
    if stage == 1:
        if best_weights is None:
            raise RuntimeError("No validation-selected in-memory state")
        model.load_state_dict(best_weights)
        validation = finite_metrics(core.evaluate(model, valid_loader, device, job["precision"]))
    info = dict(stage=stage, max_augs=max_augs, train_rows=len(train_rows), validation=validation,
        selected_epoch=best_epoch if stage == 1 else epoch + 1, epochs_completed=epoch + 1,
        optimizer_steps=steps, selection_metric=monitor if stage == 1 else "final_epoch", checkpoint_saved=False)
    write_json(directory / "training_result.json", info)
    del optimizer, scheduler, train_loader, valid_loader, logits, loss
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return model, info, best_weights


def evaluate_test(model, rows, job, config):
    import torch
    if job["model"] == "enformer":
        import train_enformer_nt_gb_onefold as core
        loader, _ = enformer_loader(core, rows, job, config)
        return finite_metrics(core.evaluate(model, loader, torch.device("cuda", 0), job["precision"]))
    import numpy as np
    from torch.utils.data import DataLoader
    evo = load_evo()
    tokenizer = evo.load_tokenizer(Path(config["model_paths"]["dnabert2"]))
    dataset = evo.RawSequenceDataset([seq for seq, _ in rows], np.asarray([label for _, label in rows]))
    loader = DataLoader(dataset, batch_size=job["batch_size"], collate_fn=evo.TokenizeCollator(tokenizer))
    predictions, labels_all, loss_sum = [], [], 0.0
    from contextlib import nullcontext
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.cuda() for key, value in batch.items()}
            context = torch.autocast("cuda", dtype=torch.bfloat16) if job["precision"] == "bf16" else nullcontext()
            with context:
                output = model(**batch)
            # The local DNABERT-2 head returns (loss, logits, ...), not always ModelOutput.
            if hasattr(output, "logits"):
                loss, logits = output.loss, output.logits
            else:
                loss, logits = output[:2]
            loss_sum += float(loss) * len(batch["labels"])
            predictions.append(logits.float().cpu().numpy())
            labels_all.append(batch["labels"].cpu().numpy())
    metrics = evo.metrics_from_probabilities(evo.softmax(np.concatenate(predictions)), np.concatenate(labels_all))
    metrics.update(loss=loss_sum / len(rows), num_examples=len(rows))
    return finite_metrics(metrics)


def run(output, job_id):
    import numpy as np
    import torch
    from sklearn.model_selection import KFold
    config = json.loads((output / "experiment.json").read_text())
    job = next(job for job in config["jobs"] if job["id"] == job_id)
    directory = output / "runs" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_sha = digest(output / "experiment.json")
    for path, expected in config["code_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Code changed after preparation: {path}")
    reference = config["real_references"][job["task"]]
    for name, expected in reference["sha256"].items():
        if digest(Path(reference["path"]) / name) != expected:
            raise ValueError(f"Real data changed: {name}")
    length = LENGTHS[job["task"]]
    real = read_rows(Path(reference["path"]) / "real_kfold_pool.csv", length)
    test = read_rows(Path(reference["path"]) / "test.csv", length)
    if config["smoke"]:
        def balanced(rows, count):
            return [row for label in (0, 1) for row in [item for item in rows if item[1] == label][:count // 2]]
        real, test = balanced(real, 40), balanced(test, 10)
    splits = list(KFold(n_splits=4, shuffle=True, random_state=config["seed"]).split(real))
    train_indices, valid_indices = splits[job["fold"] - 1]
    synthetic = []
    if job["method"] != "EvoAug":
        source = config["synthetic_sources"][f"{job['method']}/{job['task']}"]
        if digest(source["path"]) != source["sha256"]:
            raise ValueError("Shared sampled data changed")
        synthetic = read_rows(source["path"], length)
        if len(synthetic) != 100 or sum(label for _, label in synthetic) != 50:
            raise ValueError("Expected 50 positive and 50 negative synthetic rows")
    train, valid = [real[i] for i in train_indices], [real[i] for i in valid_indices]
    np.savez_compressed(directory / "fold_indices.npz", real_train=train_indices, real_validation=valid_indices)
    write_json(directory / "job_config.json", dict(job=job, experiment_sha256=manifest_sha,
        real_train_rows=len(train), synthetic_rows=len(synthetic), validation_rows=len(valid), test_rows=len(test),
        smoke=config["smoke"], checkpoint_saved=False))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each fold must see exactly one CUDA/PPU device")
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if job["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable; refusing silent precision changes")
    started = time.time()
    print(json.dumps(dict(event="fold_start", job=job, device=torch.cuda.get_device_name(0),
        real_train_rows=len(train), synthetic_rows=len(synthetic), validation_rows=len(valid), test_rows=len(test))), flush=True)
    fit = train_dnabert if job["model"] == "dnabert2" else train_enformer
    candidate_results = []
    if job["method"] == "EvoAug":
        chosen_weights, chosen, model = None, None, None
        for max_augs in (1, 2, 3):
            if model is not None:
                del model
                gc.collect()
                torch.cuda.empty_cache()
            model, info, weights = fit(job, config, train, valid, directory / f"stage1_max{max_augs}", max_augs=max_augs)
            candidate_results.append(info)
            if chosen is None or info["validation"]["loss"] < chosen["validation"]["loss"]:
                chosen_weights, chosen = weights, info
            del weights
        model.load_state_dict(chosen_weights)
        del chosen_weights
        write_json(directory / "evoaug_selection.json", dict(selected_max_augs=chosen["max_augs"],
            selection_metric="validation_loss", candidates=candidate_results, test_used_for_selection=False))
        model, final_info, _ = fit(job, config, train, valid, directory / "stage2_real_only", model=model, stage=2)
    else:
        model, final_info, weights = fit(job, config, train + synthetic, valid, directory / "finetune")
        del weights
        chosen = None
    test_metrics = evaluate_test(model, test, job, config)
    result = dict(job=job, experiment_sha256=manifest_sha, smoke=config["smoke"],
        validation=final_info["validation"], test=test_metrics, final_training=final_info,
        evoaug_selected_max_augs=chosen["max_augs"] if chosen else None, evoaug_candidates=candidate_results,
        elapsed_seconds=time.time() - started, checkpoint_saved=False, full_parameter_finetuning=True,
        real_train_rows=len(train), synthetic_rows=len(synthetic), validation_rows=len(valid), test_rows=len(test),
        validation_collapsed=final_info["validation"]["mcc"] <= 0,
        completed_at=time.time(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    forbidden = [path for path in directory.rglob("*") if path.suffix in ("pt", ".pt", ".ckpt", ".bin", ".safetensors")]
    if forbidden:
        raise RuntimeError(f"Unexpected checkpoint files: {forbidden}")
    (directory / "failure.json").unlink(missing_ok=True)
    write_json(directory / "result.json", result)
    print(json.dumps(dict(event="fold_complete", test=test_metrics, elapsed_seconds=result["elapsed_seconds"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    config = json.loads((args.experiment / "experiment.json").read_text())
    if args.job_id not in {job["id"] for job in config["jobs"]}:
        parser.error("job-id is absent from the experiment manifest")
    try:
        run(args.experiment, args.job_id)
    except Exception as error:
        write_json(args.experiment / "runs" / args.job_id / "failure.json",
            dict(error_type=type(error).__name__, detail=str(error), traceback=traceback.format_exc()))
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
