# LLMAD: Large Language Model Augmentation for DNA

This is the official repository of the paper **"Can LLM-generated data improve DNA sequence modeling?"**

> **Status:** the paper is under review. This repository currently shows the project structure and the main workflow. The full source code, generated sequences and trained checkpoints will be released after the paper is accepted.

## Overview

LLMAD asks a general-purpose large language model (LLM) to write labeled DNA sequences from a text prompt. The generated sequences are added to the real training data, and a DNA foundation model is fine-tuned on the combined data and evaluated on real test data.

```text
Prompt ──► LLM ──► labeled generated sequences ──┐
                                                 ├──► DNA foundation model (fine-tuning) ──► results
Real training sequences ─────────────────────────┘
```

## Repository structure

```text
LLMAD/
├── configs/            # task and model configuration files
├── prompts/            # prompt files (see the paper for the prompt text)
├── generation/         # Step 1: generate labeled sequences with an LLM
├── data/
│   ├── real/           # real benchmark data (download, see below)
│   ├── generated/      # LLM-generated labeled sequences
│   └── processed/      # combined training sets
├── pretrained/         # pretrained weights of DNA foundation models (download, see below)
├── training/           # Step 2: build the training set and fine-tune
├── evaluation/         # Step 2: evaluate and summarize results
├── baselines/          # comparison methods
├── scripts/            # helper scripts
├── results/            # outputs
└── README.md
```

## Installation

```bash
git clone https://github.com/mapengsen/LLMAD.git
cd LLMAD
conda create -n llmad python=3.10 -y
conda activate llmad
pip install -r requirements.txt
```

## Data and pretrained weights

The benchmark datasets and the pretrained weights of the DNA foundation models are not redistributed in this repository. Please download them by following the [GENERator paper](https://arxiv.org/abs/2502.07272) and its [repository](https://github.com/GenerTeam/GENERator), then place them as follows:

- benchmark data: `data/real/<task_name>/`
- pretrained weights: `pretrained/<model_name>/`

## Step 1: Generate labeled sequences with an LLM

The prompts are not listed here. Please see the paper (Supplementary Information) for the prompt of each task, and save it as `prompts/<task_name>.txt`.

```bash
# 1.1 Send the prompt to the LLM and collect its answers
python generation/generate.py \
    --task <task_name> \
    --prompt prompts/<task_name>.txt \
    --llm <llm_name> \
    --num_sequences <N> \
    --output data/generated/<task_name>/raw/

# 1.2 Parse the answers into labeled sequences and check them
python generation/parse_and_check.py \
    --task <task_name> \
    --input data/generated/<task_name>/raw/ \
    --output data/generated/<task_name>/generated.csv
```

The output is a table with one generated sequence and its label per row.

## Step 2: Train the model and get the results

```bash
# 2.1 Add the generated sequences to the real training data
python training/build_dataset.py \
    --task <task_name> \
    --real data/real/<task_name>/ \
    --generated data/generated/<task_name>/generated.csv \
    --output data/processed/<task_name>/

# 2.2 Fine-tune a DNA foundation model on the combined data
python training/finetune.py \
    --model <model_name> \
    --pretrained pretrained/<model_name>/ \
    --data data/processed/<task_name>/ \
    --config configs/<model_name>.yaml \
    --output results/<model_name>/<task_name>/

# 2.3 Evaluate on the real test data and summarize the results
python evaluation/evaluate.py \
    --results results/<model_name>/<task_name>/ \
    --output results/summary.csv
```

Generated sequences are added to the training data only. Validation and test data contain real sequences only. To train the real-only baseline, run step 2.1 without `--generated` and then steps 2.2 and 2.3 as above. Training settings follow the GENERator paper; the configuration files will be released with the code.

## Citation

The citation will be added after the paper is published.

## Contact

For questions, please open an issue in this repository.
