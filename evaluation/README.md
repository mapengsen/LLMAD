# Evaluation

There is no separate evaluation program. Every training script evaluates its own model on the real test data and writes the metrics, with the Matthews correlation coefficient (MCC) as the main metric, to a result file in its output folder. Generated sequences are only ever added to the training data; validation and test data contain real sequences only.

The result files are collected by:

| Experiment | Scripts |
| --- | --- |
| Grid runners (fixed 10-fold grids, comparison queues) | the `--aggregate-only` option of the runner itself: `compared_models/scripts/run_fixed_cv10_grid.py`, `run_new_llm_csv_grid.py`, `run_comparison_27000.py`, `run_comparison_100_cv4.py`, `run_generator_scope_comparison.py` |
| Reverse complement and random mutation arms | `compared_models/scripts/analyze_conventional_aug.py` |
| Weighted joint training with a quantity grid | `write_paper/fig3/quantity_w0p5_folds1234/analyze.py` |
| Ways of using the generated sequences | `write_paper/fig3/methods_of_g_data_use/unified_2000/summarize_unified.py` |

The result files and the figure scripts are not part of this release. See [training/README.md](../training/README.md) for the notes on layout, data and cluster.
