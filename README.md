# LLMAD: Large Language Model Augmentation for DNA

This is the official repository of the paper **"Training-free synthetic data from general-purpose large language models improves regulatory DNA prediction"**

## Overview

LLMAD asks a general-purpose large language model (LLM) to write labeled DNA sequences from a text prompt. The generated sequences are added to the real training data, and a DNA foundation model is fine-tuned on the combined data and evaluated on real test data.

```text
Prompt ──► LLM API ──► raw answers ──► processing ──► labeled generated sequences ──┐
                                                                                   ├──► DNA foundation model ──► results
Real training sequences (data/NT, data/GB) ────────────────────────────────────────┘
```

## Repository structure

```text
LLMAD/
├── data/                   # real benchmark data, unchanged (see data/README.md)
│   ├── NT/                 # Nucleotide Transformer downstream tasks (revised)
│   └── GB/                 # Genomic Benchmarks
├── prompts/                # generation prompts of the 8 tasks (see prompts/README.md)
├── generation/             # Step 1
│   ├── generate.py         # send the prompt to an LLM API and save the raw answers
│   └── process.py          # turn the raw answers into a labeled table
├── generated/              # output of Step 1
├── processed/              # combined training sets (Step 2.1)
├── pretrained/             # pretrained weights of DNA foundation models (download, see below)
├── configs/                # model and task configuration files
├── training/               # Step 2: index of the fine-tuning code (see training/README.md)
├── evaluation/             # Step 2: how results are collected (see evaluation/README.md)
├── baselines/              # index of the comparison methods (see baselines/README.md)
├── compared_models/        # Step 2 code as run: runners, trainers, DDIM/WGAN/VQ-VAE/EvoAug/RC/mutation
├── experiments/            # VQ-VAE experiment script
├── write_paper/fig3/       # weighted joint training and data-use strategies
├── scripts/                # helper scripts
├── results/                # outputs of Step 2
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mapengsen/LLMAD.git
cd LLMAD
conda create -n llmad python=3.12 -y
conda activate llmad
pip install -r requirements.txt
```

Packages that only one model needs follow the installation guide of that model's repository (see Step 2).

## Data and pretrained weights

**Real data.** `data/` holds the raw benchmark files as released by their authors:

- `data/NT/`: the [Nucleotide Transformer downstream tasks (revised)](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised), 18 tasks with `train`/`test` splits in Parquet and FASTA format;
- `data/GB/`: the [Genomic Benchmarks](https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks) archives from [Zenodo](https://doi.org/10.5281/zenodo.16605299).

One GB archive is stored in two parts because of GitHub's file size limit. Join it and check the archives before use:

```bash
cd data/GB
cat human_ensembl_regulatory_v0.zip.part* > human_ensembl_regulatory_v0.zip
md5sum -c MD5SUMS
cd ../..
```

Sources, licenses and references are listed in [data/README.md](data/README.md).

**Pretrained weights.** The weights of the DNA foundation models are not redistributed here. Please download them by following the [GENERator paper](https://arxiv.org/abs/2502.07272) and its [repository](https://github.com/GenerTeam/GENERator), and place each model in `pretrained/<model_name>/`.

## Step 1: Generate labeled sequences with an LLM

**1.1 Prompt.** The prompts used in the paper are in [prompts/](prompts/), one plain-text file per task (`prompts/<task_name>.txt`), for the five NT tasks and the three Genomic Benchmarks datasets. See [prompts/README.md](prompts/README.md) for the list and for how to change the number of sequences.

**1.2 Call the LLM API.** `generate.py` sends the prompt to the LLM and saves every answer unchanged in `generated/<task_name>/raw/` (one file per request, plus `responses.jsonl` with the model name, token usage and finish reason). Each request is an independent conversation that contains only the prompt.

```bash
export OPENAI_API_KEY=<your_api_key>
python generation/generate.py \
    --prompt prompts/<task_name>.txt \
    --model <llm_name> \
    --num_requests <K> \
    --output_dir generated/<task_name>/raw
```

- Any API with an OpenAI-compatible chat-completions endpoint can be used: add `--base_url <api_url>` and, if the key is stored in another variable, `--api_key_env <VARIABLE_NAME>`.
- Running the same command again only sends the requests that are still missing, so an interrupted run can be resumed.
- If an answer is cut off (`finish_reason=length`), raise `--max_tokens`.

**1.3 Process the answers.** `process.py` reads the raw answers, finds every sequence and its class, and writes the final table `generated/<task_name>/<task_name>_generated.csv` with the columns `sequence,label` (1 = positive class, 0 = negative class), the same layout as the real training data.

```bash
python generation/process.py \
    --input generated/<task_name>/raw \
    --length <sequence_length> \
    --output generated/<task_name>/<task_name>_generated.csv
```

- It reads class headings, FASTA records, numbered lists, CSV/TSV and Markdown tables, and JSON.
- It keeps only sequences that have a class, contain only A/C/G/T and have the requested length, and it removes duplicates and sequences that appear with both labels. The number of sequences removed by each check is saved in `<task_name>_generated_report.json`.
- Classes are read from names such as `Enhancer-like` / `Non-enhancer-like` or `Class 1` / `Class 2`. If the name of the positive class itself starts with "Non-", pass both names, for example `--positive_name "Non-TATA promoter-like" --negative_name "Non-promoter-like"`.

## Step 2: Train the model and get the results

The DNA foundation models used in the paper:

| Model | Code |
| --- | --- |
| DNABERT-2 | <https://github.com/MAGICS-LAB/DNABERT_2> |
| GROVER | no GitHub repository; code on Zenodo: <https://zenodo.org/records/13374192>, model page: <https://huggingface.co/PoetschLab/GROVER> |
| Nucleotide Transformer v2 (NT-v2) | <https://github.com/instadeepai/nucleotide-transformer> |
| HyenaDNA | <https://github.com/HazyResearch/hyena-dna> |
| Enformer | <https://github.com/google-deepmind/deepmind-research/tree/master/enformer> (PyTorch version: <https://github.com/lucidrains/enformer-pytorch>) |
| AlphaGenome | <https://github.com/google-deepmind/alphagenome>, <https://github.com/google-deepmind/alphagenome_research> |

The code of this step is the research code that produced the results of the paper. It is released as it was run and is not a packaged tool: there is no single command that reproduces the paper, and it was not tested outside our servers. Start with the index files:

- [training/README.md](training/README.md): fine-tuning on real data and on real plus generated data, the experiment grids, and the notes on layout, data, models and cluster.
- [baselines/README.md](baselines/README.md): the comparison methods (DDIM, WGAN-GP, VQ-VAE, EvoAug, reverse complement and random mutation).
- [evaluation/README.md](evaluation/README.md): how the result files are collected.

Two things are not included: the step that converts the files in `data/NT` into the CSV files that the training scripts read, and the code and weights of the DNA foundation models listed above, which have to be fetched from their own repositories. To see the options of the main fine-tuning script:

```bash
cd compared_models/scripts
python run_downstream.py --help
```

Generated sequences are added to the training data only. Validation and test data contain real sequences only. The real-only baseline uses the same scripts without generated sequences. Training settings follow the GENERator paper.

## Citation

The citation will be added after the paper is published.

## Contact

For questions, please open an issue in this repository.

> **Status:** the paper is under review. This repository provides the benchmark data, the generation prompts, the code of the sequence-generation step (Step 1) and the training and comparison-method code of Step 2 as run. The generated sequences and the trained checkpoints will be released after the paper is accepted.
