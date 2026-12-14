"""Reverse-complement and random-mutation arms of the Fig. 2d method comparison (online augmentation of real rows).

Everything except the training rows is the 27,000-comparison (outputs/comparison_27000_random90_cv10_20260920):
models, per-model and per-task learning rate / batch size / precision (the historical LLM+100 best values, as for
DDIM, WGAN-GP and VQ-VAE), folds 1, 2, 6, 9 of the seed-42 10-fold split, cleaned real training folds, validation
folds, test sets, optimiser, scheduler, early stopping (5 epochs on validation MCC), training seed 42.

The training set is the cleaned real training fold only (no generated rows). Each time a training sequence is drawn
it is transformed on the fly; validation and test sequences are never transformed.

  RC        with probability 0.5 the sequence is replaced by its reverse complement (EvoAug RandomRC, rc_prob 0.5;
            random reverse complement as in Toneyan et al. 2022), label unchanged.
  mutation  round(0.05 / 0.75 * L) positions drawn without replacement, each set to a uniformly drawn base, so about
            5% of the positions change (EvoAug RandomMutation, mutate_frac 0.05; the same rule as the
            EvoAugStringAdapter in train_nt_evoaug_kfold.py), applied to every drawn sequence, label unchanged.

Sequence length is never changed (insertion_max = 0, used by the Enformer dataset for its length bookkeeping).
"""
from __future__ import annotations
import json
import random
from pathlib import Path

from comparison_27000_common import LENGTHS, TASKS, balanced, checked, read_rows

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/comparison_27000_random90_cv10_20260920/experiment.json'   # prepared on another machine
SOURCE_ROOT = '/bmcp_lvm_fs/hun/mps/llm_enhance_downstream'                          # its checkout path
OUT = ROOT / 'outputs/conventional_aug_27000_cv10_20261123'
SMOKE_OUT = ROOT / 'outputs/conventional_aug_27000_cv10_smoke_20261123'
MODELS = ('ntv2', 'dnabert2', 'enformer', 'alphagenome')
METHODS = ('RC', 'mutation')
FOLDS = (1, 2, 6, 9)
AUGMENTATION = {
    'RC': dict(operation='random reverse complement', probability=0.5, applies_to='training rows only, online',
               reference='EvoAug RandomRC(rc_prob=0.5); Toneyan et al. 2022'),
    'mutation': dict(operation='random point mutation', mutate_fraction=0.05, draws='round(0.05/0.75*L) positions '
                     'without replacement, uniform base each (about 5% changed)', applies_to='training rows only, online, '
                     'every draw', reference='EvoAug RandomMutation(mutate_frac=0.05); Lee et al. 2024 (BMC Bioinformatics)'),
}
COMPLEMENT = str.maketrans('ACGT', 'TGCA')


def here(path):
    return str(path).replace(SOURCE_ROOT, str(ROOT))


class ReverseComplement:
    insertion_max = 0

    def __init__(self, probability=0.5, seed=None):
        self.probability = probability
        self.rng = random.Random(seed) if seed is not None else random   # module RNG: seeded per DataLoader worker

    def apply(self, sequence, *unused, **unused_kw):
        if self.rng.random() < self.probability:
            return sequence.translate(COMPLEMENT)[::-1]
        return sequence


class PointMutation:
    insertion_max = 0

    def __init__(self, fraction=0.05, seed=None):
        self.fraction = fraction
        self.rng = random.Random(seed) if seed is not None else random

    def apply(self, sequence, *unused, **unused_kw):
        n = len(sequence)
        count = round(self.fraction / 0.75 * n)
        characters = list(sequence)
        for index in self.rng.sample(range(n), count):
            characters[index] = self.rng.choice('ACGT')
        return ''.join(characters)


def augmentation_for(method, seed=None):
    if method == 'RC':
        return ReverseComplement(AUGMENTATION['RC']['probability'], seed)
    if method == 'mutation':
        return PointMutation(AUGMENTATION['mutation']['mutate_fraction'], seed)
    raise ValueError(method)


def load_job(manifest, job_id):
    """As comparison_27000_common.load_job, for the two augmentation arms: no generated rows."""
    manifest = Path(manifest)
    c = json.loads(manifest.read_text())
    for path, sha in c['code_sha256'].items():
        checked(path, sha)
    matches = [j for j in c['jobs'] if j['id'] == job_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown/duplicate job {job_id}')
    j = matches[0]
    assert j['model'] in MODELS and j['method'] in METHODS and j['fold'] in FOLDS
    assert c['gradient_accumulation_steps'] == j['gradient_accumulation_steps'] == 1
    assert j['num_devices'] == 1 and c['save_checkpoints'] is False
    t = j['task']
    ref = c['real_references'][t]
    base = Path(ref['path'])
    for name, sha in ref['sha256'].items():
        checked(base / name, sha)
    real = read_rows(base / 'real_kfold_pool.csv', LENGTHS[t])
    test = read_rows(base / 'test.csv', LENGTHS[t])
    refsplit = c['split_manifests'][t]
    split = json.loads(checked(refsplit['path'], refsplit['sha256']).read_text())['folds'][str(j['fold'])]
    ti, vi = split['train_indices'], split['validation_indices']
    assert len(real) == 30000 and len(ti) == 27000 and len(vi) == 3000 and sorted(ti + vi) == list(range(30000))
    forbidden = {real[i][0] for i in vi} | {s for s, y in test}
    ci = [i for i in ti if real[i][0] not in forbidden]
    assert ci == c['clean_folds'][t][str(j['fold'])]['train_indices']        # the cleaned fold of the 27,000-comparison
    train, valid = [real[i] for i in ci], [real[i] for i in vi]
    audit = dict(real_train_rows=len(train), synthetic_rows=0, train_rows=len(train), validation_rows=len(valid),
                 test_rows=len(test), nominal_real_train_rows=27000, real_reference=ref, split_reference=refsplit,
                 synthetic_reference=None, augmentation=dict(method=j['method'], **AUGMENTATION[j['method']]),
                 train_exact_matches_to_valid_test_removed=len(ti) - len(ci),
                 generated_data_in_validation=False, generated_data_in_test=False,
                 augmented_validation=False, augmented_test=False,
                 total_folds=10, selected_folds=list(FOLDS), fold=j['fold'], smoke=c['smoke'])
    if c['smoke']:
        train, valid, test = balanced(train, 2 * j['batch_size']), balanced(valid, 16), balanced(test, 16)
        audit.update(real_train_rows=len(train), train_rows=len(train), validation_rows=len(valid), test_rows=len(test))
    return c, j, train, valid, test, [], audit
