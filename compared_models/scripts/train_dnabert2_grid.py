#!/usr/bin/env python3
"""Adapt the existing DNABERT2 engine for the declared small-batch grid."""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--grid-smoke", action="store_true")
    args, remaining = parser.parse_known_args()
    sys.path.insert(0, str(args.engine_dir.resolve()))
    import train_nt_kfold as core

    core.SUPPORTED_TRAIN_BATCH_SIZES = (16, 32, 64)
    core.SUPPORTED_LEARNING_RATES = (1e-5, 1e-4, 1e-3)
    core.EXPERIMENT_ENTRY_PROVENANCE = {
        "module": "train_dnabert2_grid",
        "source_file_name": Path(__file__).name,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "smoke_test": str(args.grid_smoke),
    }
    validate = core.validate_protocol_arguments

    def validate_grid(model, data, training, cv):
        if cv.total_folds not in (4, 10) or cv.selected_fold_count != 4:
            raise ValueError("Grid requires four selected folds from a 4- or 10-fold split.")
        if training.gradient_accumulation_steps != 1:
            raise ValueError("Grid batch sizes are actual single-device batch sizes; accumulation must be 1.")
        if not training.save_only_model:
            raise ValueError("Grid saves model checkpoints only; interrupted folds restart from scratch.")
        validation_cv = copy.copy(cv)
        validation_cv.total_folds = 10
        validation_training = copy.copy(training)
        if args.grid_smoke:
            if training.max_steps != 2:
                raise ValueError("Smoke test must use exactly two optimizer steps per fold.")
            validation_training.max_steps = -1
            validation_training.num_train_epochs = 1000
        validate(model, data, validation_training, validation_cv)

    core.validate_protocol_arguments = validate_grid
    core.protocol_comparability_note = lambda cv: (
        f"DNABERT2 grid: {cv.selected_fold_count} selected folds from shuffled "
        f"{cv.total_folds}-fold KFold; synthetic sequences enter training only."
    )
    # Model-only checkpoints do not contain optimizer state. Reuse complete folds,
    # but begin an incomplete fold again with its recorded initialization seed.
    core.find_latest_checkpoint = lambda output_dir: None
    build_model = core.build_model

    def build_and_check_precision(model_name_or_path, model_args, training_args, num_labels, padding_token_id):
        model = build_model(model_name_or_path, model_args, training_args, num_labels, padding_token_id)
        parameter_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
        if not training_args.bf16 and not training_args.fp16:
            if parameter_dtypes != ["torch.float32"]:
                raise RuntimeError(f"Strict FP32 requires float32 model parameters: {parameter_dtypes}")
            core.torch.backends.cuda.matmul.allow_tf32 = False
            core.torch.backends.cudnn.allow_tf32 = False
        audit = dict(bf16=training_args.bf16, fp16=training_args.fp16, tf32=training_args.tf32,
                     parameter_dtypes=parameter_dtypes,
                     cuda_matmul_allow_tf32=core.torch.backends.cuda.matmul.allow_tf32,
                     cudnn_allow_tf32=core.torch.backends.cudnn.allow_tf32)
        core.write_json(Path(training_args.output_dir) / "precision_audit.json", audit)
        core.LOGGER.info("Precision audit: %s", audit)
        return model

    core.build_model = build_and_check_precision
    if args.grid_smoke:
        def smoke_collapse(metrics, *_):
            return ["non-finite smoke metrics"] if any(
                not math.isfinite(float(metrics.get(key, float("nan"))))
                for key in ("validation_loss", "validation_mcc")
            ) else []
        core.collapsed_fold_reasons = smoke_collapse

    write_json = core.write_json

    def write_and_trim(path, payload):
        write_json(path, payload)
        path = Path(path)
        if path.name == "fold_result.json" and path.parent.name.startswith("fold_"):
            # The engine has already exported the selected model at fold_N/.
            if not any((path.parent / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")):
                raise RuntimeError(f"Missing selected model before checkpoint cleanup: {path.parent}")
            for checkpoint in path.parent.rglob("checkpoint-*"):
                if checkpoint.is_dir() and not checkpoint.is_symlink():
                    shutil.rmtree(checkpoint)
            for weights in path.parent.rglob("pytorch_model.bin"):
                if weights.parent != path.parent:
                    weights.unlink()
            for weights in path.parent.rglob("model.safetensors"):
                if weights.parent != path.parent:
                    weights.unlink()

    core.write_json = write_and_trim
    sys.argv = [sys.argv[0], *remaining]
    core.train()


if __name__ == "__main__":
    main()
