# Training (Step 2)

This folder is an index. The code that fine-tunes the DNA models on real data and on real plus generated data is the research code that produced the results of the paper. It is released as it was run, in the folders `compared_models/scripts/`, `compared_models/models/` and `write_paper/fig3/`. Please read the notes at the end before using it.

## Fine-tuning one model

| Model or task | Scripts |
| --- | --- |
| Any of the models, real data or real + generated data, one dataset at a time | `compared_models/scripts/run_downstream.py` (uses `downstream_runtime.py`, `downstream_hf.py`) |
| DNABERT-2 | `compared_models/models/DNABERT_2/finetune/train_nt_kfold.py`, `train.py` (see `NOTICE.md` in that folder); grids: `compared_models/scripts/run_dnabert2_grid.py`, `train_dnabert2_grid.py` |
| Enformer | `compared_models/scripts/train_enformer_nt_gb_onefold.py`, `run_enformer_grid.py`, `train_enformer_grid.py`, `run_enformer_real_only_cv10_grid.py` (real-only baseline) |
| AlphaGenome | `compared_models/scripts/train_alphagenome_nt_kfold_ppu.py`, `run_alphagenome_llm100_grid.py` |
| HyenaDNA | `compared_models/scripts/run_hyenadna_shared_workers.py`, `run_hyenadna_quantity_resume.py` |

## Experiments of the paper

| Experiment | Scripts |
| --- | --- |
| Fixed 10-fold splits, hyperparameter grids for LLM + 100 and the real-data baselines | `prepare_fixed_cv10_grid.py`, `run_fixed_cv10_grid.py`, `train_fixed_cv10_torch.py`, `train_fixed_cv10_alphagenome.py`, queue scripts `compared_models/scripts/bash/run_fixed_cv10_queue_1.bash` and `_2.bash` |
| Comparison of several LLM-generated CSV files on the same folds | `run_new_llm_csv_grid.py` and `bash/run_new_llm_csv_queue_1.bash`, `_2.bash` |
| Other training seeds | `run_downstream_train_seed.py`, `run_llmad_promoter_seed.py`, `train_comparison_27000_torch_seed.py`, `train_comparison_27000_alphagenome_seed.py` |
| Weighted joint training with a quantity grid | `write_paper/fig3/quantity_w0p5_folds1234/` (`prepare.py`, `run_workers.py`, `worker.py`, `weighting.py`, `analyze.py`) |
| Ways of using the generated sequences (joint training, weighting, teacher filtering, curricula) with GROVER and DNABERT-2 | `write_paper/fig3/methods_of_g_data_use/` (`run_grover_synthetic_methods.py`, `launch_grover_synthetic_queue.py`, `unified_2000/`) |
| Teacher models for filtering | `compared_models/scripts/prepare_dnabert2_threshold_1000.py`, `score_hyenadna_teacher.py`, `run_hyenadna_threshold_realonly.py`, `run_hyenadna_threshold_2000.py`, `run_hyenadna_threshold_resume.py`, `write_paper/fig3/methods_of_g_data_use/unified_2000/prepare_teacher_scores.py` |

The comparison methods (DDIM, WGAN-GP, VQ-VAE, EvoAug, reverse complement and random mutation) are listed in [baselines/](../baselines/). Metrics and summaries are described in [evaluation/](../evaluation/).

## Notes

- **Layout.** The scripts import each other from their own folder and find the repository root from their location (two or three folders above the script). Keep the folder layout and start the scripts from the repository root.
- **Data.** The scripts read the real data as `data/processed_benchmark/NT_revised_only_dnabert2/<task>/{train,dev,test}.csv` (columns `sequence,label`) together with a `conversion_summary.json` that holds the SHA-256 of the three files. These files were produced from the NT tasks in `data/NT` before this repository was created. The conversion step itself is not part of this release. The generated sequences are read as CSV files with the columns `sequence,label`, as in the table written by `generation/process.py`.
- **Models.** The code of each DNA foundation model and its weights are expected under `compared_models/models/<model>/` and are not redistributed here (see the table in the main README for the sources).
- **Cluster.** The queue scripts start jobs on the GPUs of our servers, partly through `nerdctl` containers. The names of the container images were replaced by `<PYTORCH_IMAGE>` and `<ALPHAGENOME_IMAGE>`; use `--runtime local` where a script offers it. Some scripts also contain a code path for a different accelerator (`ppu`) that we used for early runs.
- **Status.** This is research code, not a packaged tool. There is no single command that reproduces the paper, no trained checkpoint or result file is included, and the scripts were not tested outside our servers.
