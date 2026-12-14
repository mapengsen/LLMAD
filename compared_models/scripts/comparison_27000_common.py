"""Immutable data contract and paper ITD augmentation for the 320-job comparison."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ('enhancers', 'promoter_all', 'H2AFZ', 'H3K4me1', 'splice_sites_donors')
LENGTHS = dict(zip(TASKS, (400, 300, 1000, 1000, 600)))
MODELS = ('dnabert2', 'enformer', 'ntv2', 'alphagenome')
METHODS = ('DDIM', 'WGAN', 'VQ-VAE', 'EvoAug')
FOLDS = (1, 2, 6, 9)
DEFAULT_OUTPUT = ROOT / 'outputs/comparison_27000_random90_cv10_20260920'
EVO = dict(variant='DeepSTARR ITD', operations=['deletion', 'translocation', 'insertion'],
    max_augs_per_sequence=2, hard_aug=True, deletion_max=30, shift_max=20, insertion_max=20,
    stage1_lr=1e-3, stage2_lr=1e-4, stage1_epochs=100, stage2_epochs=5,
    optimizer='Adam', beta1=0.9, beta2=0.999, epsilon=1e-8, l2_penalty=1e-6,
    stage1_loss_lr_patience=5, stage1_lr_factor=0.1, stage1_loss_early_stop_patience=10,
    selection='minimum validation loss separately in both stages',
    evaluation='unaltered real sequence plus random 20 bp at 3-prime end',
    paper='https://doi.org/10.1186/s13059-023-02941-w')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)

def checked(path, sha):
    path = Path(path)
    if digest(path) != sha:
        raise ValueError(f'Pinned source changed: {path}')
    return path

def read_rows(path, length=None):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        rows = [(r['sequence'].strip().upper(), int(r['label'])) for r in csv.DictReader(f)]
    if not rows or any(y not in (0,1) or not s or set(s)-set('ACGT') or
                       (length is not None and len(s)!=length) for s,y in rows):
        raise ValueError(f'Invalid DNA, length or labels: {path}')
    return rows

def balanced(rows, count):
    subset = [r for y in (0,1) for r in [r for r in rows if r[1]==y][:count//2]]
    if len(subset) != count:
        raise ValueError('Insufficient balanced smoke data')
    return subset

def load_job(manifest, job_id):
    manifest = Path(manifest)
    c = json.loads(manifest.read_text())
    for path, sha in c['code_sha256'].items():
        checked(path, sha)
    matches = [j for j in c['jobs'] if j['id']==job_id]
    if len(matches)!=1:
        raise ValueError(f'Unknown/duplicate job {job_id}')
    j = matches[0]
    assert j['model'] in MODELS and j['method'] in METHODS and j['fold'] in FOLDS
    assert c['gradient_accumulation_steps']==j['gradient_accumulation_steps']==1
    assert j['num_devices']==1 and c['save_checkpoints'] is False
    t = j['task']; ref = c['real_references'][t]; base = Path(ref['path'])
    for name, sha in ref['sha256'].items():
        checked(base/name, sha)
    real = read_rows(base/'real_kfold_pool.csv', LENGTHS[t])
    test = read_rows(base/'test.csv', LENGTHS[t])
    refsplit = c['split_manifests'][t]
    split = json.loads(checked(refsplit['path'], refsplit['sha256']).read_text())['folds'][str(j['fold'])]
    ti, vi = split['train_indices'], split['validation_indices']
    assert len(real)==30000 and len(ti)==27000 and len(vi)==3000
    assert sorted(ti+vi)==list(range(30000))
    # Preserve the previously used cleaned fold; exact sequence comparison only.
    forbidden = {real[i][0] for i in vi} | {s for s,y in test}
    ci = [i for i in ti if real[i][0] not in forbidden]
    assert ci == c['clean_folds'][t][str(j['fold'])]['train_indices']
    train, valid = [real[i] for i in ci], [real[i] for i in vi]
    synthetic = []; source = None
    if j['method'] != 'EvoAug':
        source = c['synthetic_sources'][f"{j['method']}/{t}"]
        synthetic = read_rows(checked(source['path'], source['sha256']), LENGTHS[t])
        seqs = {s for s,y in synthetic}
        assert len(synthetic)==len(seqs)==27000 and sum(y for s,y in synthetic)==13500
        assert not seqs & ({s for s,y in real}|{s for s,y in test})
    audit = dict(real_train_rows=len(train), synthetic_rows=len(synthetic), train_rows=len(train)+len(synthetic),
        validation_rows=len(valid), test_rows=len(test), nominal_real_train_rows=27000,
        formal_real_train_rows=len(train), formal_synthetic_rows=len(synthetic),
        formal_validation_rows=len(valid), formal_test_rows=len(test),
        original_train_indices=ti, used_real_train_indices=ci, validation_indices=vi,
        real_reference=ref, split_reference=refsplit, synthetic_reference=source,
        train_exact_matches_to_valid_test_removed=len(ti)-len(ci),
        comparison='exact DNA only; reverse complement is not canonicalized',
        generated_data_in_validation=False, generated_data_in_test=False,
        generator_scope='random90 shared; generator fitting can include downstream validation rows',
        total_folds=10, selected_folds=list(FOLDS), fold=j['fold'], smoke=c['smoke'])
    if c['smoke']:
        train, valid, test = balanced(train, 2*j['batch_size']), balanced(valid,16), balanced(test,16)
        if synthetic:
            synthetic = balanced(synthetic, j['batch_size'])
        audit.update(real_train_rows=len(train), synthetic_rows=len(synthetic),
                     train_rows=len(train)+len(synthetic), validation_rows=len(valid), test_rows=len(test))
    return c,j,train,valid,test,synthetic,audit

def finite(metrics):
    for key in ('loss','mcc','accuracy'):
        if not math.isfinite(float(metrics[key])):
            raise FloatingPointError(f'Non-finite metrics: {metrics}')
    return metrics

class PaperITD:
    """Paper DeepSTARR combination: two distinct operations per sequence, D->T->I.

    Uniform integer ranges include both endpoints. Random boundary padding keeps
    all inputs at L+20. Works on discrete DNA before tokenization/one-hot encoding.
    """
    insertion_max = 20
    def __init__(self, augment=True, seed=None):
        self.augment = augment
        self.rng = random.Random(seed) if seed is not None else random

    def dna(self, n):
        return ''.join(self.rng.choices('ACGT', k=n))

    def apply(self, seq, return_trace=False):
        n = len(seq)
        selected = sorted(self.rng.sample(range(3), 2)) if self.augment else []
        for op in selected:
            if op==0:
                k = self.rng.randint(0,30)
                start = self.rng.randint(0,len(seq)-30)
                pad = self.dna(k)
                seq = pad[:k//2]+seq[:start]+seq[start+k:]+pad[k//2:]
            elif op==1:
                shift = self.rng.randint(0,20) * self.rng.choice((-1,1))
                if shift:
                    seq = seq[-shift:]+seq[:-shift]
            else:
                k = self.rng.randint(0,20)
                start = self.rng.randrange(len(seq))
                pad = self.dna(20)
                left = (20-k)//2
                seq = pad[:left]+seq[:start]+pad[left:left+k]+seq[start:]+pad[left+k:]
        if 2 not in selected:
            seq += self.dna(20)
        assert len(seq)==n+20
        return (seq, [EVO['operations'][i] for i in selected]) if return_trace else seq

def padded_rows(rows, seed):
    pad = PaperITD(augment=False, seed=seed)
    return [(pad.apply(s),y) for s,y in rows]

def finish(manifest, job, audit, validation, test, training, started, **extra):
    import os, time
    directory = Path(manifest).parent/'runs'/job['id']
    forbidden = [p for p in directory.rglob('*') if p.suffix in ('.pt','.pth','.bin','.ckpt','.safetensors')]
    if forbidden:
        raise RuntimeError(f'Unexpected checkpoint export: {forbidden}')
    result = dict(job=job, experiment_sha256=digest(manifest), validation=finite(validation), test=finite(test),
        final_training=training, checkpoint_saved=False, full_parameter_finetuning=True,
        gradient_accumulation_steps=1, num_devices=1, effective_global_batch_size=job['batch_size'],
        total_folds=10, selected_folds=list(FOLDS), data=audit,
        real_train_rows=audit['real_train_rows'], synthetic_rows=audit['synthetic_rows'],
        validation_rows=audit['validation_rows'], test_rows=audit['test_rows'],
        elapsed_seconds=time.time()-started, completed_at=time.time(), smoke=audit['smoke'],
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), **extra)
    (directory/'failure.json').unlink(missing_ok=True)
    write_json(directory/'result.json',result)
    print(json.dumps(dict(event='fold_complete',job=job,test=test)),flush=True)
