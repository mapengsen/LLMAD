#!/usr/bin/env python3
"""Run the four requested AlphaGenome configurations, reusing complete results."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

import run_downstream as downstream

ROOT = downstream.ROOT
TASKS = ("enhancers", "promoter_all", "H2AFZ", "H3K4me1", "splice_sites_donors")
PAIRS = (("1e-4", 16), ("1e-4", 32), ("1e-4", 64), ("2e-5", 16))
# Use the rank order already used by the native eight-PPU launcher.
GPU_IDS = "0,1,3,2,4,5,7,6"
LEGACY_ROOT = ROOT / "outputs/downstream/alphagenome_llm100_ppu0156_20260905_143132"
SOURCE_ROOT = ROOT / "data/NT_real_plus_synthetic_kfold_dnabert2（100）"
DATA_ROOT = ROOT / "data/alphagenome_nt_original_order_llm100"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_for(task, learning_rate, batch_size, output_dir):
    return [
        "bash", str(ROOT / "compared_models/scripts/bash/train_downstream/run_alphagenome.bash"),
        "--dataset", task, "--data-root", str(DATA_ROOT),
        "--synthetic-file", str(SOURCE_ROOT / task / "synthetic_train.csv"),
        "--num-synthetic", "100", "--num-folds", "4", "--seed", "42", "--epochs", "10000",
        "--learning-rate", learning_rate, "--batch-size", str(batch_size), "--eval-batch-size", "16",
        "--gradient-accumulation-steps", "1", "--early-stopping-patience", "5", "--precision", "bf16",
        "--gpu-ids", GPU_IDS, "--runtime", "ppu",
        "--model-path", str(ROOT / "compared_models/models/alphagenome_research/weights/alphagenome-all-folds"),
        "--output-root", str(output_dir),
    ]


def expected_config(command):
    args = downstream.parse_args(command[2:] + ["--model", "alphagenome"])
    result = downstream.plan(args)
    for key in ("folds", "runtime", "device", "gpu_ids", "ppu_image", "dry_run", "prepare_only", "output_root", "input_files"):
        result.pop(key)
    for key in ("data_root", "model_path", "synthetic_file"):
        result[key] = str(Path(result[key]).relative_to(ROOT))
    return result


def recorded_devices(directory, task):
    # The downstream manifest does not record device count. Read the actual
    # launch configuration at the start of the log instead of guessing from BS.
    logs = (directory.parent / "logs" / f"{task}.log",
            directory.parent.parent / "logs" / f"{task}_{directory.name}.log")
    for log in logs:
        if log.is_file():
            with log.open(encoding="utf-8") as handle:
                prefix = handle.read(65536).lstrip()
            try:
                config, _ = json.JSONDecoder().raw_decode(prefix)
                if config.get("dataset") == task and config.get("model") == "alphagenome":
                    ids = [int(value) for value in config["gpu_ids"].split(",")]
                    if len(ids) in (4, 8) and len(set(ids)) == len(ids):
                        return ids
            except (ValueError, KeyError, TypeError):
                continue
    raise ValueError("缺少可核对设备数量的启动日志")


def inspect_completed(directory, expected, real_hashes, synthetic_hash):
    manifest = read_json(directory / "run_config.json")
    actual = dict(manifest["config"])
    actual.setdefault("eval_batch_size", actual.get("batch_size"))
    if actual != expected or manifest["real_sha256"] != real_hashes:
        raise ValueError("超参数或真实数据哈希不匹配")
    summary = read_json(directory / "summary.json")
    if summary["num_folds"] != 4 or sorted(summary["completed_folds"]) != [1, 2, 3, 4]:
        raise ValueError("四折尚未全部完成")
    held_out = set()
    for fold in range(1, 5):
        native_dir = directory / f"fold_{fold}/alphagenome/fold_{fold - 1}"
        result = read_json(directory / f"fold_{fold}/fold_result.json")
        native = read_json(native_dir / "fold_summary.json")
        audit = read_json(directory / f"data/fold_{fold}/data_manifest.json")
        if native["status"] != "complete" or native["fold_number_one_based"] != fold:
            raise ValueError(f"fold {fold} 未完成")
        if result["fold"] != fold or result["test"] != native["test"]:
            raise ValueError(f"fold {fold} 指标记录不一致")
        for record in (result, audit):
            if (record["synthetic_source_sha256"] != synthetic_hash
                    or record["synthetic_rows"] != 100 or record["synthetic_label_counts"] != {"0": 50, "1": 50}
                    or record["real_train_rows"] != 22500 or record["validation_rows"] != 7500):
                raise ValueError(f"fold {fold} 数据来源或样本数不匹配")
        train, valid = set(audit["train_indices"]), set(audit["validation_indices"])
        if (len(train) != 22500 or len(valid) != 7500 or train & valid
                or train | valid != set(range(30000)) or held_out & valid):
            raise ValueError(f"fold {fold} 划分记录不完整")
        held_out.update(valid)
        for path in (native_dir / "test_probabilities.npy", native_dir / "best_checkpoint/_METADATA",
                     native_dir / "best_checkpoint/manifest.ocdbt"):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"fold {fold} 缺少完整模型或预测：{path}")
    ids = recorded_devices(directory, expected["dataset"])
    # The user explicitly requested retaining the completed historical runs.
    # Keep their original four-device/global-batch provenance visible.
    legacy = (directory.parent == LEGACY_ROOT and expected["learning_rate"] == 1e-4
              and expected["batch_size"] == 16 and len(ids) == 4)
    if len(ids) != 8 and not legacy:
        raise ValueError("设备数量不同；仅保留用户指定的历史四卡完成结果")
    return {"source_dir": str(directory), "source_gpu_ids": ids, "source_num_devices": len(ids),
            "source_global_train_batch_size": len(ids) * expected["batch_size"],
            "source_global_eval_batch_size": len(ids) * expected["eval_batch_size"],
            "retained_historical_four_device_run": legacy, "test_metrics": summary["test_metrics"]}


def build_plan(output_root):
    candidates = sorted((ROOT / "outputs/downstream").glob("alphagenome*/**/run_config.json"))
    runs = []
    for task in TASKS:
        hashes = {split: sha256(DATA_ROOT / task / f"{split}.csv") for split in ("train", "dev", "test")}
        synthetic_hash = sha256(SOURCE_ROOT / task / "synthetic_train.csv")
        for lr, batch in PAIRS:
            key = f"lr{lr}_pdbs{batch}_gbs{batch * 8}"
            directory = output_root / task / key
            command = command_for(task, lr, batch, directory)
            expected = expected_config(command)
            run = {"task": task, "configuration": key, "learning_rate": float(lr),
                   "per_device_train_batch_size": batch, "requested_num_devices": 8,
                   "requested_global_train_batch_size": batch * 8,
                   "output_dir": str(directory), "command": command, "status": "pending"}
            paths = [directory] + [p.parent for p in candidates if p.parent != directory]
            for candidate in paths:
                if not (candidate / "run_config.json").is_file():
                    continue
                try:
                    completed = inspect_completed(candidate, expected, hashes, synthetic_hash)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    if candidate == directory:
                        run["existing_output_note"] = str(error)
                    continue
                run.update(status="completed" if candidate == directory else "reused", **completed)
                break
            runs.append(run)
    return {"schema_version": 1, "gpu_ids_rank_order": GPU_IDS, "per_device_eval_batch_size": 16,
            "num_folds": 4, "runs": runs}


def report(plan):
    counts = {status: sum(run["status"] == status for run in plan["runs"])
              for status in ("reused", "completed", "pending", "running", "failed")}
    plan["counts"] = counts
    print(f"配置总数={len(plan['runs'])}；复用={counts['reused']}，已完成={counts['completed']}，"
          f"待运行={counts['pending']}（最多 {counts['pending'] * 4} 折）。", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    output_root = args.output_root.resolve()
    plan = build_plan(output_root)
    report(plan)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "logs").mkdir(exist_ok=True)
    with (output_root / ".grid.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Recheck completion after acquiring the lock, before any training.
        plan = build_plan(output_root)
        plan_path = output_root / "execution_plan.json"
        report(plan)
        write_json(plan_path, plan)
        for run in plan["runs"]:
            if run["status"] in ("reused", "completed"):
                print(f"[skip] {run['task']} {run['configuration']}：{run['source_dir']}；"
                      f"原设备数={run['source_num_devices']}，原全局 batch={run['source_global_train_batch_size']}", flush=True)
                continue
            directory = Path(run["output_dir"])
            log_path = output_root / "logs" / f"{run['task']}_{run['configuration']}.log"
            run["status"] = "running"
            report(plan)
            write_json(plan_path, plan)
            print(f"[train] {run['task']} {run['configuration']}，PPU 0–7；日志：{log_path}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                result = subprocess.run(run["command"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            if result.returncode:
                run.update(status="failed", exit_code=result.returncode)
                report(plan)
                write_json(plan_path, plan)
                raise SystemExit(f"训练失败，后续配置已停止：{log_path}（退出码 {result.returncode}）")
            try:
                hashes = {split: sha256(DATA_ROOT / run["task"] / f"{split}.csv") for split in ("train", "dev", "test")}
                completed = inspect_completed(directory, expected_config(run["command"]), hashes,
                                              sha256(SOURCE_ROOT / run["task"] / "synthetic_train.csv"))
            except (OSError, ValueError, KeyError, TypeError) as error:
                run.update(status="failed", error=str(error))
                report(plan)
                write_json(plan_path, plan)
                raise
            run.update(status="completed", **completed)
            report(plan)
            write_json(plan_path, plan)
        print(f"五个任务、四组配置全部已有结果：{plan_path}", flush=True)


if __name__ == "__main__":
    main()
