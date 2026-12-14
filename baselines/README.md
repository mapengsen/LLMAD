# Comparison methods

This folder is an index. The code of the comparison methods is released as it was run, in `compared_models/scripts/`, `compared_models/models/` and `experiments/`.

| Method | What it does | Scripts |
| --- | --- | --- |
| DDIM | Conditional diffusion model with DDIM sampling that generates labeled sequences | `compared_models/models/diffusion_ddim/train_h2afz_ddim.py`, `compared_models/scripts/train_ddim_h3k4me1.py`, `train_ddim_h3k4me1_label_generator.py`, `merge_ddim_h3k4me1_label_generators.py`, `run_ddim_splice_donor_experiment.py`, `train_dnabert2_ddim_kfold4.py` |
| WGAN-GP | Label-specific WGAN-GP generators | `compared_models/scripts/wgan_gp_nt_enhancers.py`, `train_dnabert2_wgan_kfold.py` |
| VQ-VAE | VQ-VAE with a learned autoregressive prior, one model pair per class | `compared_models/scripts/vqvae_prior_generator.py`, `run_vqvae_prior_27000.py`, `experiments/run_vqvae_dnabert2_enhancers.py` |
| EvoAug | Online augmentation of the real training sequences (deletion, insertion, shift, mutation) followed by fine-tuning without augmentation | `compared_models/models/DNABERT_2/finetune/train_nt_evoaug_kfold.py`, `compared_models/scripts/downstream_hf.py`, `comparison_27000_common.py` |
| Reverse complement and random mutation | Online augmentation of the real training sequences | `compared_models/scripts/conventional_aug_common.py`, `run_conventional_aug_27000.py`, `train_conventional_aug_torch.py`, `train_conventional_aug_alphagenome.py`, `analyze_conventional_aug.py` |

How the generators and the downstream models are put together:

| Step | Scripts |
| --- | --- |
| Train a generator, save its sequences, then fine-tune a downstream model on real + generated data | `generator_augmentation_runtime.py`, `run_generator_augmentation.py`, `run_comparison_100_cv4.py`, `train_comparison_100_cv4.py` (generated sequences added to the real training data) |
| Generators trained on every fold or on one random 90% of the real data | `run_generator_scope_comparison.py`, `train_generator_scope_comparison.py`, `bash/run_generator_scope_queue_1.bash`, `_2.bash` |
| Large generated sets and EvoAug on four downstream models | `prepare_comparison_27000.py`, `run_comparison_27000.py`, `train_comparison_27000_torch.py`, `train_comparison_27000_alphagenome.py`, `bash/run_comparison_27000_queue_1.bash`, `_2.bash` |
| Same number of sequences (100) from every generator | `run_equal_number_100.py`, `run_equal_number_100_vqvae_prior.py` |

All scripts above are in `compared_models/scripts/` unless a path is given. The notes on layout, data, models and cluster in [training/README.md](../training/README.md) apply here as well.
