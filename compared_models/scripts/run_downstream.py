#!/usr/bin/env python3
"""Standalone fine-tuning entry points for the seven documented downstream models."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from run_generator_augmentation import DATASETS, IMAGE, ROOT, positive

MODEL_PATHS = {
    "dnabert2": "DNABERT_2/weights/DNABERT-2-117M",
    "grover": "GROVER/model",
    "ntv2": "nucleotide-transformer/weights/nucleotide-transformer-v2-500m-multi-species",
    "hyenadna": "hyena-dna/weights/hyenadna-large-1m-seqlen-hf",
    "lucaone": "LucaOne/weights/LucaOne-gene-step36.8M",
    "enformer": "enformer-pytorch/weights/enformer-official-rough",
    "alphagenome": "alphagenome_research/weights/alphagenome-all-folds",
}
ALPHA_IMAGE = "<ALPHAGENOME_IMAGE>"
DEFAULT_BATCH = dict(dnabert2=64, grover=16, ntv2=16, hyenadna=8, lucaone=1, enformer=1, alphagenome=16)


def default_learning_rate(model, dataset):
    if model == "grover":
        return dict(enhancers=5e-5, promoter_all=1e-5, H2AFZ=1e-5, H3K4me1=5e-5, splice_sites_donors=2e-5)[dataset]
    if model == "ntv2":
        return dict(enhancers=2e-5, promoter_all=1e-4, H2AFZ=2e-5, H3K4me1=5e-5, splice_sites_donors=2e-5)[dataset]
    return DATASETS[dataset][2] if model == "dnabert2" else 1e-4


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="独立微调下游模型：默认真实数据，可附加生成器产物或合成 CSV。")
    parser.add_argument("--model", required=True, choices=MODEL_PATHS, help=argparse.SUPPRESS)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--generator-output", type=Path, help="train_generator/ 输出的实验根目录，自动匹配共享/按折合成集")
    source.add_argument("--synthetic-file", type=Path, help="指定 sequence,label 合成 CSV，供所选折共享")
    parser.add_argument("--num-synthetic", type=positive, help="使用的合成总数；默认使用全部输入，指定后按 0/1 均分抽样")
    parser.add_argument("--augmentation", choices=("none", "evoaug"), default="none",
                        help="EvoAug 当前使用已有 DNABERT-2 两阶段实现")
    parser.add_argument("--evoaug-max-augs", type=int, choices=(1, 2, 3), nargs="+", default=[1, 2, 3])
    parser.add_argument("--evoaug-finetune-epochs", type=positive, default=5)
    parser.add_argument("--num-folds", type=positive, default=4)
    parser.add_argument("--folds", type=positive, nargs="+", help="从 1 开始的折号；默认运行全部折")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", "--downstream-epochs", dest="epochs", type=positive, default=100)
    parser.add_argument("--batch-size", "--downstream-batch-size", dest="batch_size", type=positive)
    parser.add_argument("--eval-batch-size", type=positive,
                        help="AlphaGenome 每卡验证/测试 batch；默认与训练 batch 相同")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gradient-accumulation-steps", type=positive, default=1)
    parser.add_argument("--early-stopping-patience", type=positive, default=5)
    parser.add_argument("--max-length", type=positive, help="HF 模型最大 token 长度；默认按模型配置")
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/processed_benchmark/NT_revised_only_dnabert2")
    parser.add_argument("--model-path", type=Path, help="覆盖该模型的本地权重目录")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--gpu-ids", "--gpu-id", dest="gpu_ids", help="通常单卡，例如 2；AlphaGenome 需要 4 或 8 张卡，例如 0,1,2,3")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--runtime", choices=("auto", "local", "ppu"), default="auto")
    parser.add_argument("--ppu-image")
    parser.add_argument("--dry-run", action="store_true", help="只打印配置和输入路径；不导入训练依赖、不创建输出")
    parser.add_argument("--prepare-only", action="store_true", help="读取和检查数据，保存各折 train/valid/test.csv，不加载模型或训练")
    args = parser.parse_args(argv)
    args.folds = sorted(set(args.folds or range(1, args.num_folds + 1)))
    if args.num_folds < 2 or max(args.folds) > args.num_folds:
        parser.error("num-folds 至少为 2，folds 必须位于 [1, num-folds]")
    if not 0 <= args.seed < 2**32 - 10000:
        parser.error("seed 必须位于 [0, 2**32 - 10000)")
    if args.num_synthetic is not None and args.num_synthetic < 2:
        parser.error("num-synthetic 至少为 2")
    if args.augmentation == "evoaug":
        if args.model != "dnabert2" or args.generator_output or args.synthetic_file:
            parser.error("EvoAug 当前使用 DNABERT-2 在线增强，不接收离线合成文件")
        args.num_synthetic = args.num_synthetic or 30000
    elif args.num_synthetic and not (args.generator_output or args.synthetic_file):
        parser.error("使用 num-synthetic 时请指定 generator-output 或 synthetic-file")
    args.gpu_ids = args.gpu_ids or ("0,1,2,3" if args.model == "alphagenome" else "0")
    try:
        ids = [int(value.strip()) for value in args.gpu_ids.split(",")]
        assert all(value >= 0 for value in ids) and len(set(ids)) == len(ids)
    except (ValueError, AssertionError):
        parser.error("gpu-ids 必须是无重复的非负整数，用逗号分隔")
    if args.model == "alphagenome":
        if len(ids) not in (4, 8):
            parser.error("已有 AlphaGenome 全量微调实现需要 4 或 8 张设备")
    elif args.eval_batch_size is not None:
        parser.error("--eval-batch-size 当前仅支持 AlphaGenome")
    elif len(ids) != 1:
        parser.error("此入口每折使用一张设备；请设置单个 gpu-id")
    args.gpu_ids = ",".join(map(str, ids))
    if args.model in ("enformer", "alphagenome"):
        if args.device == "cpu" and not (args.prepare_only or args.dry_run):
            parser.error("Enformer/AlphaGenome 的现有正式训练实现需要 GPU/PPU；CPU 可使用 prepare-only")
        if args.gradient_accumulation_steps != 1 or args.max_length is not None:
            parser.error("Enformer/AlphaGenome 使用原生序列编码；不支持 HF max-length/gradient-accumulation-steps")
    args.precision = args.precision or ("fp32" if args.device == "cpu" else "bf16")
    if args.model == "alphagenome" and args.precision != "bf16" and not (args.prepare_only or args.dry_run):
        parser.error("AlphaGenome 原生实现使用 BF16 计算，请使用 --precision bf16")
    args.batch_size = args.batch_size or DEFAULT_BATCH[args.model]
    if args.learning_rate is None:
        args.learning_rate = default_learning_rate(args.model, args.dataset)
    if not 0 < args.learning_rate < 1:
        parser.error("learning-rate 必须位于 (0, 1)")
    default_lengths = dict(dnabert2=512, grover=512, ntv2=2048, hyenadna=DATASETS[args.dataset][0] + 1, lucaone=4096)
    args.max_length = args.max_length or default_lengths.get(args.model)
    args.evoaug_max_augs = sorted(set(args.evoaug_max_augs))
    args.model_path = args.model_path or ROOT / "compared_models/models" / MODEL_PATHS[args.model]
    for key in ("data_root", "model_path", "generator_output", "synthetic_file"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    source_path = args.generator_output or args.synthetic_file
    tag = "real" if source_path is None else "synthetic_" + hashlib.sha256(str(source_path).encode()).hexdigest()[:10]
    if args.augmentation == "evoaug":
        tag = "evoaug"
    if args.num_synthetic:
        tag += f"_n{args.num_synthetic}"
    args.output_root = (args.output_root or ROOT / "outputs/downstream" / args.model / args.dataset /
                        f"{tag}_cv{args.num_folds}_seed{args.seed}").expanduser().resolve()
    args.ppu_image = args.ppu_image or (ALPHA_IMAGE if args.model == "alphagenome" else IMAGE)
    return args


def plan(args):
    result = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if result.get("eval_batch_size") is None:
        result.pop("eval_batch_size", None)
    result["pipeline"] = "downstream_only"
    result["backend"] = "jax_haiku" if args.model == "alphagenome" else ("enformer_pytorch" if args.model == "enformer" else "transformers")
    result["input_files"] = [str(args.data_root / args.dataset / f"{split}.csv") for split in ("train", "dev", "test")]
    return result


def ppu_command(args, argv):
    target = Path("/workspace/llm_enhance_downstream")
    path_options = {"--" + key.replace("_", "-"): getattr(args, key)
                    for key in ("data_root", "model_path", "output_root", "generator_output", "synthetic_file")}
    forwarded, skip = [], False
    for value in argv:
        if skip:
            skip = False
        elif value.split("=", 1)[0] in path_options:
            skip = "=" not in value
        else:
            forwarded.append(value)
    for option, path in path_options.items():
        if path is not None:
            if not path.is_relative_to(ROOT):
                raise ValueError("PPU 宿主机模式的输入/输出路径必须位于项目内；外部挂载请在容器内使用 --runtime local")
            forwarded.extend([option, str(target / path.relative_to(ROOT))])
    return ["nerdctl", "--namespace", "k8s.io", "run", "--rm", "--name", f"ft-{args.model}-{uuid.uuid4().hex[:8]}",
            "--privileged=true", "--net=host", "--ipc=host", "--shm-size=32g", "--workdir", str(target),
            "--env", f"CUDA_VISIBLE_DEVICES={args.gpu_ids}", "--env", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            "--env", "NCCL_IB_DISABLE=1", "--env", "NCCL_SOCKET_IFNAME=lo",
            "--volume", f"{ROOT}:{target}:rw", args.ppu_image,
            "bash", str(target / "compared_models/scripts/bash/downstream_entry.bash"), args.model,
            *forwarded, "--runtime", "local"]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    print(json.dumps(plan(args), indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    dependency = "numpy" if args.prepare_only else ("jax" if args.model == "alphagenome" else "torch")
    runtime = args.runtime if args.runtime != "auto" else ("local" if importlib.util.find_spec(dependency) else "ppu")
    if runtime == "ppu":
        if not shutil.which("nerdctl"):
            raise RuntimeError("找不到 nerdctl；请在配置好对应模型环境的容器内使用 --runtime local")
        subprocess.run(ppu_command(args, argv), check=True)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else args.gpu_ids
    for key, value in dict(TOKENIZERS_PARALLELISM="false", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           WANDB_DISABLED="true", USE_TF="0", XLA_PYTHON_CLIENT_PREALLOCATE="false").items():
        os.environ.setdefault(key, value)
    from downstream_runtime import run
    run(args)


if __name__ == "__main__":
    main()
