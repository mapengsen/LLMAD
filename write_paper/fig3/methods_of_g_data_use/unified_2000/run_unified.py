#!/usr/bin/env python3
"""Fig. 4a-d in one setting (2026-11-15): 2,000 generated sequences per task, folds 1/2/5/7/10.

One run of the unchanged strategy runner ../run_grover_synthetic_methods.py (same optimiser, scheduler,
early stopping, model selection and seed + fold as the earlier GROVER Fig. 4a,b runs).  This wrapper only
chooses the downstream model, the arm, and where the teacher scores come from.

    --model dnabert2 | grover
    --arm   joint                       all 2,000 sequences, loss weight 1.0 (reference of every comparison)
            weighted_joint_w0p2 / weighted_joint_w0p5
            synthetic_to_real / real_to_synthetic_to_real / representation_pretrain / curriculum_mixing
            confidence_weight
            t0.1 ... t0.9               keep a sequence iff the teacher probability of the opposite label is
                                        below the threshold; t0.5 is the confidence filtering arm of Fig. 4a,b

DNABERT-2: learning rate 5e-5 and batch 32 on every task, BF16 (the settings of the DNABERT-2 teachers and of
the Fig. 4e-i downstream runs); no gradient checkpointing.  GROVER: the runner's own per-task settings.
Teacher scores are read from <output>/teacher_scores/<model>/<task>.csv (see prepare_teacher_scores.py);
the teacher has the same architecture as the downstream model and was trained on real data only.
Model weights of a finished run are not kept (results, histories and test predictions are).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_grover_synthetic_methods as runner  # noqa: E402

np, pd = runner.np, runner.pd
OUTPUT = HERE.parent / "outputs" / "unified_2000_20261115"
SCORES = OUTPUT / "teacher_scores"
DNABERT2_PATH = runner.ROOT / "compared_models/models/DNABERT_2/weights/DNABERT-2-117M"
THRESHOLD_ARMS = tuple(f"t0.{i}" for i in range(1, 10))
STRATEGY_ARMS = {
    "joint": ["--method", "weighted_joint", "--synthetic-weight", "0.5"],          # weight set to 1.0 below
    "weighted_joint_w0p2": ["--method", "weighted_joint", "--synthetic-weight", "0.2"],
    "weighted_joint_w0p5": ["--method", "weighted_joint", "--synthetic-weight", "0.5"],
    "synthetic_to_real": ["--method", "synthetic_to_real"],
    "real_to_synthetic_to_real": ["--method", "real_to_synthetic_to_real"],
    "representation_pretrain": ["--method", "representation_pretrain"],
    "curriculum_mixing": ["--method", "curriculum_mixing"],
    "confidence_weight": ["--method", "confidence_weight"],
}
ARMS = tuple(STRATEGY_ARMS) + THRESHOLD_ARMS
STATE = {"model": None, "arm": None}


def read_scores(model: str, task: str, synthetic=None):
    """Teacher scores in the row order of the generated file."""
    path = SCORES / model / f"{task}.csv"
    scores = pd.read_csv(path, dtype={"sequence": str})
    scores["sequence"] = scores["sequence"].str.strip().str.upper()
    if synthetic is not None:
        if (len(scores) != len(synthetic) or (scores["sequence"].to_numpy() != synthetic["sequence"].to_numpy()).any()
                or (scores["label"].to_numpy() != synthetic["label"].to_numpy()).any()):
            raise ValueError(f"teacher scores do not match the generated file: {path}")
    labels = scores["label"].to_numpy(dtype=int)
    probabilities = scores[["prob_0", "prob_1"]].to_numpy(dtype=float)
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError(f"invalid probability in {path}")
    scores["prob_assigned_label"] = probabilities[np.arange(len(labels)), labels]
    scores["prob_opposite_label"] = probabilities[np.arange(len(labels)), 1 - labels]
    scores["teacher_predicted_label"] = (probabilities[:, 1] > probabilities[:, 0]).astype(int)
    return scores, path


def load_teacher(args, synthetic):
    scores, path = read_scores(STATE["model"], args.task, synthetic)
    joined = synthetic.copy()
    for column in ("prob_assigned_label", "prob_opposite_label", "teacher_predicted_label"):
        joined[column] = scores[column].to_numpy()
    joined["label_teacher"] = scores["label"].to_numpy()
    source = json.loads((SCORES / STATE["model"] / f"{args.task}.json").read_text())["teacher"]
    return joined, source, path


_build_method_data = runner.build_method_data


def build_method_data(args, real_train, synthetic):
    if STATE["arm"] not in THRESHOLD_ARMS:
        return _build_method_data(args, real_train, synthetic)
    threshold = float(STATE["arm"][1:])
    joined, teacher_path, scores_path = load_teacher(args, synthetic)
    keep = joined["prob_opposite_label"] < threshold
    selected = joined.loc[keep, ["sequence", "label"]].reset_index(drop=True)
    if len(selected) == 0 or set(selected["label"]) != {0, 1}:
        raise RuntimeError(f"filtered set is empty or has one class: {len(selected)} rows")
    train = pd.concat([real_train, selected], ignore_index=True)
    weights = np.ones(len(train), dtype=np.float32)
    audit = {"teacher_model_path": str(teacher_path), "teacher_scores_path": str(scores_path),
             "rule": "keep iff teacher probability of the opposite label < threshold", "threshold": threshold,
             "kept_rows": len(selected), "kept_label_counts": selected["label"].value_counts().sort_index().to_dict()}
    return train.reset_index(drop=True), weights, audit


def load_dnabert2(args):
    import torch
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.model_path), local_files_only=True, trust_remote_code=True,
        use_fast=True, model_max_length=512, padding_side="right")
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(args.model_path), num_labels=2, trust_remote_code=True, local_files_only=True)
    # Same handling as the project's other DNABERT-2 code: PyTorch attention, not the bundled Triton kernel.
    modules = [sys.modules.get(model.__class__.__module__)] + [
        module for module in list(sys.modules.values())
        if module is not None and "DNABERT-2-117M" in (getattr(module, "__file__", "") or "")]
    for module in modules:
        if module is not None and getattr(module, "flash_attn_qkvpacked_func", None) is not None:
            module.flash_attn_qkvpacked_func = None
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return model, tokenizer


def main() -> None:
    argv = sys.argv[1:]

    def pop(name):
        value = argv[argv.index(name) + 1]
        del argv[argv.index(name):argv.index(name) + 2]
        return value

    model, arm = pop("--model"), pop("--arm")
    if model not in ("dnabert2", "grover") or arm not in ARMS:
        raise SystemExit("unknown --model or --arm")
    STATE.update(model=model, arm=arm)
    if arm in THRESHOLD_ARMS:
        method = ["--method", "confidence_filter", "--confidence-threshold", arm[1:]]
    else:
        method = STRATEGY_ARMS[arm]
    if model == "dnabert2":
        for task in runner.TASK_CONFIG:
            runner.TASK_CONFIG[task].update(lr=5e-5, batch=32)
        runner.load_model_and_tokenizer = load_dnabert2
        method += ["--model-path", str(DNABERT2_PATH)]
    args = runner.parse_args([*method, *argv])
    if arm == "joint":
        args.synthetic_weight = 1.0
    runner.load_teacher = load_teacher
    runner.build_method_data = build_method_data
    runner.save_final_model = lambda *_: None          # weights of finished runs are not kept
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    runner.run_one(args)
    for state in args.output_dir.rglob("best_state.pt"):
        state.unlink()
    runner.write_json(args.output_dir / "unified_meta.json", {
        "model": model, "arm": arm, "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "learning_rate": runner.TASK_CONFIG[args.task]["lr"], "batch_size": runner.TASK_CONFIG[args.task]["batch"]})


if __name__ == "__main__":
    main()
