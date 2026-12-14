#!/usr/bin/env python3
"""run_downstream.py with another training seed on the usual data split (2026-12-06).

In run_downstream.py one --seed sets the 10-fold split, the draw of the synthetic rows and the training seed. Here the
split and the synthetic draw stay at SPLIT_SEED (42, as in every earlier run), and --seed only seeds the training, so
the folds and the test set are the same as in the runs this is compared with. All other arguments are passed through.
"""
import downstream_runtime as runtime
import run_downstream

SPLIT_SEED = 42
_real_folds, _synthetic_frame = runtime.real_folds, runtime.synthetic_frame


def real_folds(size, count, seed):
    return _real_folds(size, count, SPLIT_SEED)


def synthetic_frame(args, fold, config, forbidden):
    training_seed, args.seed = args.seed, SPLIT_SEED
    try:
        return _synthetic_frame(args, fold, config, forbidden)
    finally:
        args.seed = training_seed


runtime.real_folds, runtime.synthetic_frame = real_folds, synthetic_frame

if __name__ == "__main__":
    run_downstream.main()
