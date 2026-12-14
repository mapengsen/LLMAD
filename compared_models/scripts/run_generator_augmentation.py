#!/usr/bin/env python3
"""Train generators and save synthetic data; downstream training is separate.

Keep imports in this file standard-library-only so --help/--dry-run also work
on the PPU host, where the training Python environment lives in the container.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "enhancers": (400, 3000, 1e-4),
    "promoter_all": (300, 1584, 2e-5),
    "H2AFZ": (1000, 3000, 1e-4),
    "H3K4me1": (1000, 3000, 1e-4),
    "splice_sites_donors": (600, 3000, 1e-4),
}
METHODS = ("vqvae", "ddim", "wgan")
IMAGE = "<PYTORCH_IMAGE>"


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def label_counts(total: int) -> dict[int, int]:
    """N is the total, not the count for each class; an odd remainder goes to 1."""
    return {0: total // 2, 1: total - total // 2}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="训练 VQ-VAE/DDIM/WGAN 生成器并保存合成数据；下游微调请使用 train_downstream/。")
    parser.add_argument("--method", required=True, choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--num-synthetic", type=positive, default=30000,
                        help="合成数据总数（0/1 均分），默认 30000")
    parser.add_argument("--stage", choices=("generate",), default="generate", help=argparse.SUPPRESS)
    parser.add_argument("--generator-scope", choices=("fold1-shared", "per-fold"), default="fold1-shared",
                        help="三种生成模型默认沿用 Fold 1 生成、四折共享；per-fold 为每折独立生成")
    parser.add_argument("--folds", type=int, choices=(1, 2, 3, 4), nargs="+", default=[1, 2, 3, 4],
                        help="per-fold 模式要生成的折，编号从 1 开始；不改变原有四折划分")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generator-epochs", type=positive, default=None,
                        help="VQ-VAE 默认 200，DDIM 默认 150，WGAN 默认 100")
    parser.add_argument("--generator-batch-size", type=positive, default=None,
                        help="DDIM 默认 16，其余生成器默认 128")
    parser.add_argument("--generation-batch-size", type=positive, default=128)
    parser.add_argument("--ddim-dim", type=positive, default=100)
    parser.add_argument("--ddim-grad-accumulation", type=positive, default=8)
    parser.add_argument("--ddim-timesteps", type=positive, default=100)
    parser.add_argument("--ddim-sampling-steps", type=positive, default=100)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/processed_benchmark/NT_revised_only_dnabert2")
    parser.add_argument("--output-root", type=Path, help="本次实验输出目录；默认按方法、任务、数量和 seed 隔离")
    parser.add_argument("--runtime", choices=("auto", "local", "ppu"), default="auto",
                        help="auto：有 torch 则本地执行，否则在 PPU 宿主机创建容器")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0, help="单个 PPU/CUDA 设备编号；各折顺序执行")
    parser.add_argument("--ppu-image", default=IMAGE)
    parser.add_argument("--dry-run", action="store_true", help="仅打印参数、数据路径及输出目录，不创建文件或启动训练")
    args = parser.parse_args(argv)
    if args.num_synthetic < 2:
        parser.error("num-synthetic 至少为 2，以同时包含 0/1 两类")
    if args.gpu_id < 0 or args.seed < 0 or args.seed >= 2**32 - 10000:
        parser.error("gpu-id 必须非负；seed 必须位于 [0, 2**32 - 10000)")
    if args.ddim_sampling_steps > args.ddim_timesteps:
        parser.error("ddim-sampling-steps 不能超过 ddim-timesteps")
    if args.ddim_dim % 4:
        parser.error("ddim-dim 必须是 4 的倍数")
    args.generator_epochs = args.generator_epochs or {"vqvae": 200, "ddim": 150, "wgan": 100}[args.method]
    args.generator_batch_size = args.generator_batch_size or (16 if args.method == "ddim" else 128)
    args.folds = sorted(set(args.folds))
    args.data_root = args.data_root.expanduser().resolve()
    args.output_root = (args.output_root or ROOT / "outputs/generator_augmentation" / args.method / args.dataset /
                        f"n{args.num_synthetic}_seed{args.seed}_{args.generator_scope}").expanduser().resolve()
    return args


def plan(args):
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(sequence_length=DATASETS[args.dataset][0],
                  synthetic_label_counts=label_counts(args.num_synthetic),
                  count_unit="每份 synthetic_train.csv",
                  input_files=[str(args.data_root / args.dataset / f"{name}.csv") for name in ("train", "dev", "test")],
                  total_folds=4)
    return config


def ppu_command(args, argv):
    container_root = "/workspace/llm_enhance_downstream"
    # Resolve relative paths on the host first; both --path x and --path=x work.
    path_options = {"--data-root": args.data_root, "--output-root": args.output_root}
    forwarded, skip = [], False
    for value in argv:
        if skip:
            skip = False
            continue
        if value.split("=", 1)[0] in path_options:
            skip = "=" not in value
            continue
        forwarded.append(value)
    for value in path_options.values():
        if not value.is_relative_to(ROOT):
            raise ValueError("PPU 模式的 data-root/output-root 必须位于项目目录内；容器内可用 --runtime local 自定义挂载路径")
    for option, path in path_options.items():
        forwarded.extend([option, str(Path(container_root) / path.relative_to(ROOT))])
    name = re.sub(r"[^a-z0-9-]", "-", f"aug-{args.method}-{args.dataset.lower()}-{uuid.uuid4().hex[:8]}")
    command = ["nerdctl", "--namespace", "k8s.io", "run", "--rm", "--name", name,
               "--privileged=true", "--net=host", "--ipc=host", "--shm-size=32g",
               "--env", f"CUDA_VISIBLE_DEVICES={args.gpu_id}", "--workdir", container_root,
               "--volume", f"{ROOT}:{container_root}:rw", args.ppu_image,
               "bash", f"{container_root}/compared_models/scripts/bash/generator_entry.bash",
               *forwarded, "--runtime", "local"]
    return command


def launch_ppu(args, argv):
    if not shutil.which("nerdctl"):
        raise RuntimeError("找不到 nerdctl；请在已配置训练依赖的容器内使用 --runtime local")
    command = ppu_command(args, argv)
    print(f"启动 PPU 容器，使用设备 {args.gpu_id}；日志显示在当前终端。", flush=True)
    subprocess.run(command, check=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    print(json.dumps(plan(args), ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    runtime = args.runtime
    if runtime == "auto":
        runtime = "local" if importlib.util.find_spec("torch") else "ppu"
    if runtime == "ppu":
        launch_ppu(args, argv)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.device == "cpu" else str(args.gpu_id)
    for key, value in {"TOKENIZERS_PARALLELISM": "false", "TRANSFORMERS_OFFLINE": "1",
                       "HF_DATASETS_OFFLINE": "1", "WANDB_DISABLED": "true", "USE_TF": "0"}.items():
        os.environ.setdefault(key, value)
    from generator_augmentation_runtime import run
    run(args)


if __name__ == "__main__":
    main()
