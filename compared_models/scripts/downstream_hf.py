"""HF classification adapters and the existing DNABERT-2 online EvoAug workflow."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import transformers
from torch.utils.data import Dataset

from downstream_runtime import load_backend, write_json
from run_generator_augmentation import label_counts


def evo_backend():
    return load_backend("downstream_evoaug", "compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py")


def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_tokenizer(args):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.model_path), trust_remote_code=True, local_files_only=True,
        use_fast=args.model != "lucaone", model_max_length=args.max_length, padding_side="right")
    return tokenizer


def load_model(args, source, tokenizer):
    options = {"num_labels": 2}
    if args.model == "lucaone":
        # The LucaOne checkpoint defaults to masked-LM/multi-task settings.
        options.update(task_level="seq_level", task_type="multi_class", classifier_num_labels=2,
                       classifier_pooling_type="cls", classifier_dropout_prob=0.0,
                       classifier_loss_type="cross_entropy", classifier_loss_reduction="mean")
    config = transformers.AutoConfig.from_pretrained(str(source), trust_remote_code=True, local_files_only=True, **options)
    config.pad_token_id = tokenizer.pad_token_id
    kwargs = {"config": config, "trust_remote_code": True, "local_files_only": True}
    if args.model in ("grover", "ntv2"):
        kwargs["attn_implementation"] = "eager"
    model = transformers.AutoModelForSequenceClassification.from_pretrained(str(source), **kwargs)
    if args.model == "dnabert2":
        evo_backend().disable_legacy_triton_flash_attention(model)
    if args.model == "ntv2" and hasattr(model, "esm"):
        model.esm.encoder.gradient_checkpointing = True
    if args.model == "lucaone":
        model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


class SequenceCollator:
    def __init__(self, tokenizer, model, max_length):
        self.tokenizer, self.model, self.max_length = tokenizer, model, max_length

    def __call__(self, rows):
        sequences = [row["sequence"] for row in rows]
        if self.model == "lucaone":
            # LucaOne's remote tokenizer encodes one gene at a time.
            encoded = [self.tokenizer(sequence, seq_type="gene", add_special_tokens=True,
                                      truncation=True, max_length=self.max_length, padding=False)
                       for sequence in sequences]
            tokens = self.tokenizer.pad(encoded, padding=True, return_tensors="pt")
        else:
            tokens = self.tokenizer(sequences, add_special_tokens=True, padding=True,
                                    truncation=True, max_length=self.max_length, return_tensors="pt")
        # Some custom DNA heads do not accept tokenizer-generated token_type_ids.
        batch = {name: tokens[name] for name in ("input_ids", "attention_mask") if name in tokens}
        batch["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
        return batch


class OnlineBudgetDataset(Dataset):
    """Visit each real row once plus exactly N augmented training rows per epoch."""
    def __init__(self, frame, count, max_augs, seed):
        self.sequences = frame.sequence.tolist()
        self.labels = frame.label.to_numpy(dtype=np.int64)
        self.augmentation = evo_backend().EvoAugStringAdapter(max_augs_per_seq=max_augs)
        rng = np.random.default_rng(seed)
        self.extra_indices = np.concatenate([rng.choice(np.flatnonzero(self.labels == label), size=number, replace=True)
                                             for label, number in label_counts(count).items()])
        rng.shuffle(self.extra_indices)

    def __len__(self):
        return len(self.sequences) + len(self.extra_indices)

    def __getitem__(self, index):
        augmented = index >= len(self.sequences)
        source = int(self.extra_indices[index - len(self.sequences)]) if augmented else index
        sequence = self.sequences[source]
        return {"sequence": self.augmentation.apply(sequence) if augmented else sequence, "labels": int(self.labels[source])}


def raw_dataset(frame):
    return evo_backend().RawSequenceDataset(frame.sequence.tolist(), frame.label.to_numpy())


def build_trainer(args, source, train_dataset, valid, directory, stage, epochs):
    evo = evo_backend()
    evo.set_global_seed(args.seed)
    tokenizer = load_tokenizer(args)
    model = load_model(args, source, tokenizer)
    training_args = evo.training_arguments(directory / "checkpoints", directory.name, args.seed, args.learning_rate,
                                            args.batch_size, args.batch_size, 0, stage, False, device=args.device,
                                            epochs=epochs, precision=args.precision)
    training_args.save_only_model = True
    training_args.save_total_limit = 1
    training_args.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.augmentation != "evoaug":
        training_args.metric_for_best_model = "mcc"
        training_args.greater_is_better = True
    trainer = evo.build_trainer(model, tokenizer, training_args, train_dataset, raw_dataset(valid),
                                SequenceCollator(tokenizer, args.model, args.max_length))
    if training_args.load_best_model_at_end:
        trainer.remove_callback(transformers.EarlyStoppingCallback)
        trainer.add_callback(transformers.EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
    return trainer, tokenizer


def fit_classifier(args, train_dataset, valid, directory, source, stage, epochs):
    completed = directory / "training_complete.json"
    if completed.exists():
        return json.loads(completed.read_text())
    trainer, tokenizer = build_trainer(args, source, train_dataset, valid, directory, stage, epochs)
    # HyenaDNA's remote model intentionally shares the implicit-filter frequency
    # tensors across mixer branches.  Transformers' default safetensors export
    # rejects that aliasing during epoch checkpoints; the regular PyTorch
    # serializer preserves the model and lets the resumable run continue.
    if args.model == "hyenadna":
        trainer.args.save_safetensors = False
    # Model-only checkpoints cannot restore optimizer/scheduler state. Completed
    # runs are reused above; an interrupted run restarts from its declared source.
    trainer.train()
    metrics = trainer.evaluate()
    export = directory / "model"
    trainer.save_model(str(export))
    tokenizer.save_pretrained(str(export))
    for path in args.model_path.glob("*.py"):
        shutil.copy2(path, export / path.name)
    result = {"model": str(export.relative_to(args.output_root)), "validation": metrics,
              "train_rows_per_epoch": len(train_dataset), "epochs": epochs}
    write_json(completed, result)
    del trainer, tokenizer
    clean_memory()
    return result


def evaluate_test(args, source, test, directory):
    trainer, tokenizer = build_trainer(args, source, raw_dataset(test), test, directory, 2, 1)
    metrics = trainer.predict(raw_dataset(test), metric_key_prefix="test").metrics
    del trainer, tokenizer
    clean_memory()
    return {name.removeprefix("test_"): value for name, value in metrics.items() if name.startswith("test_")}


def train_fold(args, train, valid, test, directory, fold):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/PPU 不可用；小规模 CPU 验证可使用 --device cpu")
    if args.augmentation == "evoaug":
        candidates = []
        for max_augs in args.evoaug_max_augs:
            dataset = OnlineBudgetDataset(train, args.num_synthetic, max_augs, args.seed + fold)
            result = fit_classifier(args, dataset, valid, directory / f"stage1_max{max_augs}", args.model_path, 1, args.epochs)
            candidates.append({"max_augs": max_augs, **result})
        selected = min(candidates, key=lambda item: item["validation"]["eval_loss"])
        write_json(directory / "evoaug_selection.json", {"candidates": candidates, "selected_max_augs": selected["max_augs"],
                                                         "extra_rows_per_epoch": args.num_synthetic,
                                                         "extra_label_counts": label_counts(args.num_synthetic)})
        result = fit_classifier(args, raw_dataset(train), valid, directory / "stage2_real_only",
                                args.output_root / selected["model"], 2, args.evoaug_finetune_epochs)
    else:
        result = fit_classifier(args, raw_dataset(train), valid, directory / "training", args.model_path, 1, args.epochs)
    result["test"] = evaluate_test(args, args.output_root / result["model"], test, directory / "evaluation")
    return result
