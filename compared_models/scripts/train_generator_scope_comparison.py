#!/usr/bin/env python3
"""Version 1: run one generator or classifier stage without saving weights.

Reuse the project's generator architectures and downstream fit/evaluation
adapters. Generator weights remain in RAM until their candidate CSV is saved.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from types import SimpleNamespace

from run_comparison_100_cv4 import ROOT, LENGTHS, canonical, digest, read_rows, write_json
from run_generator_scope_comparison import check_config, validate_generator, write_rows


def backend(name, relative):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def checked_rows(path, expected, length):
    if digest(path) != expected:
        raise ValueError(f'Immutable data changed: {path}')
    return read_rows(path, length)


def finite(loss, name):
    import torch
    if not torch.isfinite(loss).all():
        raise FloatingPointError(f'Nonfinite {name}')


def epoch_record(directory, history, metrics):
    metrics = {k: float(v) if not isinstance(v, int) else v for k, v in metrics.items()}
    if any(not math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError(f'Nonfinite generator metrics: {metrics}')
    history.append(metrics)
    write_json(directory / 'training_history.json', dict(epochs=history, checkpoint_saved=False))
    print(json.dumps(dict(event='generator_epoch', label_directory=str(directory), **metrics)), flush=True)


def train_vq(frame, cfg, directory, seed, device):
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT))
    from experiments import run_vqvae_dnabert2_enhancers as vq
    vq.set_all_seeds(seed)
    dataset = vq.OneHotSequenceDataset(frame)
    model = vq.make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
        betas=tuple(cfg['betas']), eps=cfg['epsilon'], weight_decay=cfg['weight_decay'])
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed), pin_memory=True)
    model.initialize_codebook(dataset, batch_size=cfg['batch_size'], device=device, seed=seed)
    history = []
    for epoch in range(cfg['epochs']):
        model.train()
        totals, seen = dict(loss=0., reconstruction_loss=0., vq_loss=0., perplexity=0.), 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction, vq_loss, perplexity, _ = model(batch)
            reconstruction_loss = torch.nn.functional.mse_loss(prediction, batch.permute(0, 2, 1).contiguous())
            loss = reconstruction_loss + vq_loss
            finite(loss, 'VQ-VAE loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            optimizer.step()
            count = len(batch)
            for name, value in dict(loss=loss, reconstruction_loss=reconstruction_loss, vq_loss=vq_loss, perplexity=perplexity).items():
                totals[name] += float(value.detach().cpu()) * count
            seen += count
        epoch_record(directory, history, dict(epoch=epoch+1, **{k:v/seen for k,v in totals.items()}))
    return model.eval(), vq


def train_wgan(frame, cfg, directory, seed, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    wgan = backend('scope_wgan', 'compared_models/scripts/wgan_gp_nt_enhancers.py')
    wgan.set_seed(seed)
    length = len(frame.sequence.iloc[0])
    loader = DataLoader(TensorDataset(torch.from_numpy(wgan.sequences_to_one_hot(frame.sequence.tolist()))),
        batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
    model = wgan.Generator(length, cfg['latent_dim'], cfg['hidden_channels'], cfg['residual_blocks']).to(device)
    critic = wgan.Critic(length, cfg['hidden_channels'], cfg['residual_blocks']).to(device)
    def optimizer(parameters):
        return torch.optim.AdamW(parameters, lr=cfg['learning_rate'], betas=tuple(cfg['betas']),
            eps=cfg['epsilon'], weight_decay=cfg['weight_decay'])
    gen_optimizer, critic_optimizer = optimizer(model.parameters()), optimizer(critic.parameters())
    history = []
    for epoch in range(cfg['epochs']):
        model.train()
        batches = iter(loader)
        critics, generators, penalties = [], [], []
        for _ in range(len(loader)):
            for _ in range(cfg['critic_steps']):
                batch = next(batches, None)
                if batch is None:
                    batches = iter(loader)
                    batch = next(batches)
                real = batch[0].to(device)
                with torch.no_grad():
                    fake = model(torch.randn(len(real), cfg['latent_dim'], device=device))
                penalty = wgan.gradient_penalty(critic, real, fake)
                critic_loss = critic(fake).mean() - critic(real).mean() + cfg['gradient_penalty'] * penalty
                finite(critic_loss, 'WGAN critic loss')
                critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg['gradient_clip'])
                critic_optimizer.step()
                critics.append(float(critic_loss.detach().cpu()))
                penalties.append(float(penalty.detach().cpu()))
            fake = model(torch.randn(len(real), cfg['latent_dim'], device=device))
            generator_loss = -critic(fake).mean()
            finite(generator_loss, 'WGAN generator loss')
            gen_optimizer.zero_grad(set_to_none=True)
            generator_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            gen_optimizer.step()
            generators.append(float(generator_loss.detach().cpu()))
        epoch_record(directory, history, dict(epoch=epoch+1, critic_loss=np.mean(critics),
            generator_loss=np.mean(generators), gradient_penalty=np.mean(penalties)))
    return model.eval(), wgan


def train_ddim(frame, cfg, directory, seed, device):
    import copy
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    ddim = backend('scope_ddim', 'compared_models/compared_dataAug/run_ddim_dnabert2_promoter_all.py')
    ddim.set_seed(seed)
    model = ddim.build_diffusion_model(cfg['dimension'], device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    ema = ddim.EMA(cfg['ema_decay'])
    schedule = ddim.DiffusionSchedule.linear(cfg['timesteps'])
    # Each real class has its own generator. Internal 1 means that generator's
    # class; 0 is reserved for classifier-free masking in the existing backend.
    encoded = ddim.one_hot_encode(frame.sequence.tolist())
    loader = DataLoader(TensorDataset(torch.from_numpy(encoded), torch.ones(len(frame), dtype=torch.long)),
        batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], betas=tuple(cfg['betas']),
        eps=cfg['epsilon'], weight_decay=cfg['weight_decay'])
    history = []
    for epoch in range(cfg['epochs']):
        model.train()
        losses = []
        for batch, labels in loader:
            batch, labels = batch.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = ddim.diffusion_loss(model, batch, labels, schedule, cfg['timesteps'])
            finite(loss, 'DDIM loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            optimizer.step()
            ema.update(ema_model, model)
            losses.append(float(loss.detach().cpu()))
        epoch_record(directory, history, dict(epoch=epoch+1, train_huber_loss=np.mean(losses)))
    return ema_model, ddim


def sample_candidates(model, module, method, frame, cfg, task, target, batch_size, seed, protected):
    import torch
    sequences, metadata = [], []
    if method == 'VQ-VAE':
        params = SimpleNamespace(generation_batch_size=batch_size, generation_temperature=0.8,
            max_sampling_attempts=8, vq_num_workers=0, task_name=task)
        for attempt in range(20):
            generated, info = module.generate_synthetic_sequences(model, frame, params,
                next(model.parameters()).device, seed+1000*attempt, target_rows=target-len(sequences))
            # Exposure is described by the outer manifest, not legacy flags.
            info.pop('heldout_and_fixed_test_excluded_from_vqvae_and_generation', None)
            metadata.append(info)
            for sequence in generated.sequence:
                key = canonical(sequence)
                if key not in protected:
                    protected.add(key)
                    sequences.append(sequence)
            if len(sequences) == target:
                return sequences, metadata
        raise RuntimeError('VQ-VAE could not provide the required unique candidate count')
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    schedule = module.DiffusionSchedule.linear(cfg['timesteps']) if method == 'DDIM' else None
    attempts, rejected = 0, 0
    maximum = max(100, math.ceil(target/batch_size)*20)
    with torch.inference_mode():
        while len(sequences) < target and attempts < maximum:
            count = min(batch_size, target-len(sequences))
            if method == 'WGAN':
                probabilities = model(torch.randn(count, cfg['latent_dim'], device=device))
                indices = torch.multinomial(probabilities.transpose(1, 2).reshape(-1, 4), 1).view(count, -1).cpu().numpy()
                generated = [''.join(module.INDEX_TO_DNA[row]) for row in indices]
            else:
                samples = module.ddim_sample_batch(model, torch.ones(count, device=device, dtype=torch.long),
                    LENGTHS[task], schedule, cfg['sampling_steps'])
                generated = module.decode_one_hot(samples)
            for sequence in generated:
                key = canonical(sequence)
                if key in protected:
                    rejected += 1
                    continue
                protected.add(key)
                sequences.append(sequence)
            attempts += 1
            if attempts % 10 == 0 or len(sequences) == target:
                print(json.dumps(dict(event='sampling_progress', method=method, accepted=len(sequences),
                    target=target, batches=attempts, rejected=rejected)), flush=True)
    if len(sequences) != target:
        raise RuntimeError(f'{method} candidate generation collapsed: {len(sequences)}/{target}')
    return sequences, dict(batches=attempts, rejected_training_or_candidate_duplicates=rejected,
        sampling_steps=cfg.get('sampling_steps'), label_condition=1 if method=='DDIM' else None)


def run_generator(manifest, config, job):
    import pandas as pd
    import torch
    output = manifest.parent
    directory = output / 'generators' / job['id']
    directory.mkdir(parents=True, exist_ok=True)
    source = config['generator_sources'][job['source_id']]
    rows = checked_rows(source['path'], source['sha256'], LENGTHS[job['task']])
    if len(rows) != source['used_real_rows']:
        raise ValueError('Generator source count mismatch')
    cfg = dict(config['generator_configuration'][job['method']])
    if config['smoke']:
        cfg.update(epochs=1, batch_size=16)
        if job['method']=='DDIM':
            cfg['sampling_steps'] = 2
    frame = pd.DataFrame(rows, columns=['sequence', 'label'])
    train = {'WGAN': train_wgan, 'VQ-VAE': train_vq, 'DDIM': train_ddim}[job['method']]
    target = config['candidate_rows']//2
    protected = {canonical(s) for s, _ in rows}
    candidates, label_metadata = [], {}
    manifest_sha = digest(manifest)
    started = time.time()
    for label in (0, 1):
        label_dir = directory / f'label_{label}'
        label_dir.mkdir(parents=True, exist_ok=True)
        label_csv, label_json = label_dir/'candidates.csv', label_dir/'result.json'
        subset = frame.loc[frame.label.eq(label)].reset_index(drop=True)
        reusable = None
        if label_json.exists():
            previous = json.loads(label_json.read_text())
            if previous.get('experiment_sha256') == manifest_sha and previous.get('source_sha256') == source['sha256']:
                reusable = checked_rows(label_csv, previous['candidate_sha256'], LENGTHS[job['task']])
                if len(reusable)!=target or any(l != label for _, l in reusable):
                    raise ValueError('Completed label candidates have wrong count/labels')
        if reusable is None:
            print(json.dumps(dict(event='generator_train_start', job=job, label=label,
                rows=len(subset), config=cfg, checkpoint_saved=False)), flush=True)
            model, module = train(subset, cfg, label_dir, job['training_seed']+label, torch.device('cuda:0'))
            sequences, sampling = sample_candidates(model, module, job['method'], subset, cfg, job['task'],
                target, config['generation_batch_size'], job['sampling_seed']+label, protected)
            reusable = [(s, label) for s in sequences]
            write_rows(label_csv, reusable)
            previous = dict(experiment_sha256=manifest_sha, source_sha256=source['sha256'],
                label=label, real_rows=len(subset), candidate_rows=len(reusable), candidate_sha256=digest(label_csv),
                sampling=sampling, generator_config=cfg, checkpoint_saved=False)
            write_json(label_json, previous)
            del model, module
            gc.collect()
            torch.cuda.empty_cache()
        else:
            new_keys = {canonical(s) for s, _ in reusable}
            if len(new_keys)!=target or new_keys & protected:
                raise ValueError('Resumed candidates contain forbidden duplicates')
            protected.update(new_keys)
        candidates.extend(reusable)
        label_metadata[str(label)] = dict(path=str(label_json), sha256=digest(label_json))
    if len({canonical(s) for s, _ in candidates}) != config['candidate_rows']:
        raise ValueError('Candidate pool contains canonical duplicates')
    selected_indices = []
    rng = random.Random(job['selection_seed'])
    for label in (0, 1):
        selected_indices.extend(rng.sample([i for i, (_,l) in enumerate(candidates) if l==label], 50))
    rng.shuffle(selected_indices)
    selected = [candidates[i] for i in selected_indices]
    task = job['task']
    real_ref = config['real_references'][task]
    real = checked_rows(Path(real_ref['path'])/'real_kfold_pool.csv', real_ref['sha256']['real_kfold_pool.csv'], LENGTHS[task])
    test = checked_rows(Path(real_ref['path'])/'test.csv', real_ref['sha256']['test.csv'], LENGTHS[task])
    test_keys = {canonical(s) for s, _ in test}
    selected_keys = {canonical(s) for s, _ in selected}
    candidate_keys = {canonical(s) for s, _ in candidates}
    audit = dict(selected_test_overlap=len(selected_keys & test_keys),
        candidate_test_overlap=len(candidate_keys & test_keys), generator_source_test_overlap=len({canonical(s) for s,_ in rows}&test_keys),
        candidate_real_pool_overlap=len(candidate_keys & {canonical(s) for s,_ in real}),
        per_fold={}, heldout_used_to_select_or_resample=False)
    for fold in job['downstream_folds']:
        valid_keys = {canonical(real[i][0]) for i in config['clean_folds'][task][str(fold)]['validation_indices']}
        audit['per_fold'][str(fold)] = dict(generator_source_validation_overlap_rows=sum(canonical(s) in valid_keys for s,_ in rows),
            selected_validation_overlap=len(selected_keys & valid_keys), candidate_validation_overlap=len(candidate_keys & valid_keys))
        if job['scope']=='per_fold' and audit['per_fold'][str(fold)]['generator_source_validation_overlap_rows']:
            raise ValueError('Fold-local generator saw downstream validation data')
        if audit['per_fold'][str(fold)]['selected_validation_overlap']:
            raise ValueError('Selected synthetic data overlaps validation; abort without resampling against heldout data')
    if audit['selected_test_overlap'] or audit['generator_source_test_overlap']:
        raise ValueError('Test overlap; abort without resampling against test data')
    candidate_csv, selected_csv = directory/'candidates_30000.csv', directory/'synthetic_train.csv'
    write_rows(candidate_csv, candidates)
    write_rows(selected_csv, selected)
    result = dict(job=job, experiment_sha256=manifest_sha, checkpoint_saved=False,
        generator_source_sha256=source['sha256'], generator_real_rows=len(rows),
        candidate_rows=len(candidates), candidate_label_counts=dict(Counter(str(l) for _,l in candidates)),
        synthetic_rows=len(selected), sampled_label_counts=dict(Counter(str(l) for _,l in selected)),
        sampled_candidate_indices=selected_indices, selection_seed=job['selection_seed'],
        candidates=dict(path=str(candidate_csv), sha256=digest(candidate_csv)),
        synthetic=dict(path=str(selected_csv), sha256=digest(selected_csv)), labels=label_metadata,
        data_audit=audit, completed_at=time.time(), elapsed_seconds=time.time()-started)
    write_json(directory/'result.json', result)
    (directory/'failure.json').unlink(missing_ok=True)
    print(json.dumps(dict(event='generator_complete', job_id=job['id'], elapsed_seconds=result['elapsed_seconds'], audit=audit)), flush=True)


def load_downstream_data(manifest, config, job):
    import numpy as np
    output, task = manifest.parent, job['task']
    ref = config['real_references'][task]
    real = checked_rows(Path(ref['path'])/'real_kfold_pool.csv', ref['sha256']['real_kfold_pool.csv'], LENGTHS[task])
    test = checked_rows(Path(ref['path'])/'test.csv', ref['sha256']['test.csv'], LENGTHS[task])
    split = config['clean_folds'][task][str(job['fold'])]
    train_idx, valid_idx = split['train_indices'], split['validation_indices']
    generator = next(g for g in config['generator_jobs'] if g['id']==job['generator_id'])
    if job['fold'] not in generator['downstream_folds'] or job['scope']!=generator['scope'] or task!=generator['task']:
        raise ValueError('Wrong generator dependency for this fold')
    result = validate_generator(output, config, generator)
    if result is None:
        raise ValueError('Generator has not completed with valid immutable output')
    synthetic = checked_rows(result['synthetic']['path'], result['synthetic']['sha256'], LENGTHS[task])
    if len(synthetic)!=100 or Counter(l for _,l in synthetic)!={0:50, 1:50}:
        raise ValueError('Expected balanced +100')
    used_train, used_valid, used_test = train_idx, valid_idx, list(range(len(test)))
    if config['smoke']:
        def small(rows, indices):
            return [i for label in (0,1) for i in [j for j in indices if rows[j][1]==label][:16]]
        used_train, used_valid, used_test = small(real, train_idx), small(real, valid_idx), small(test, used_test)
    train, valid, selected_test = [real[i] for i in used_train], [real[i] for i in used_valid], [test[i] for i in used_test]
    if {canonical(s) for s,_ in train} & {canonical(s) for s,_ in valid+selected_test}:
        raise ValueError('Downstream train overlaps validation/test')
    audit = dict(real_train_rows=len(train), validation_rows=len(valid), test_rows=len(selected_test),
        original_real_train_rows=27000, formal_real_train_rows=len(train_idx), synthetic_rows=100,
        split_reference=config['split_manifests'][task], generator_result_sha256=digest(output/'generators'/generator['id']/'result.json'),
        generator_id=generator['id'], generator_source_validation_overlap=result['data_audit']['per_fold'][str(job['fold'])],
        synthetic_reference=result['synthetic'], generated_data_in_validation=False, generated_data_in_test=False,
        train_validation_canonical_overlap=0, smoke=config['smoke'])
    indices = dict(real_train=np.asarray(train_idx), real_validation=np.asarray(valid_idx),
        used_real_train=np.asarray(used_train), used_real_validation=np.asarray(used_valid), used_test=np.asarray(used_test))
    return train, valid, selected_test, synthetic, audit, indices


def run_downstream(manifest, config, job):
    import numpy as np
    import torch
    from train_comparison_100_cv4 import train_dnabert, train_enformer, evaluate_test
    train, valid, test, synthetic, audit, indices = load_downstream_data(manifest, config, job)
    directory = manifest.parent/'runs'/job['id']
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/'data_audit.json', audit)
    write_json(directory/'job_config.json', dict(job=job, data=audit, experiment_sha256=digest(manifest),
        checkpoint_saved=False, gradient_accumulation_steps=1, full_parameter_finetuning=True))
    np.savez_compressed(directory/'fold_indices.npz', **indices)
    expected = 'fp32' if job['model']=='dnabert2' and job['task'] in ('H3K4me1','splice_sites_donors') else 'bf16'
    if job['precision'] != expected:
        raise ValueError('Unexpected precision')
    if expected=='bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is required for this job')
    started = time.time()
    print(json.dumps(dict(event='fold_start', job=job, **audit)), flush=True)
    fit = train_dnabert if job['model']=='dnabert2' else train_enformer
    model, info, weights = fit(job, config, train+synthetic, valid, directory/'finetune')
    del weights
    test_metrics = evaluate_test(model, test, job, config)
    result = dict(job=job, experiment_sha256=digest(manifest), manifest_path=str(manifest),
        validation=info['validation'], test=test_metrics, final_training=info,
        elapsed_seconds=time.time()-started, checkpoint_saved=False, full_parameter_finetuning=True,
        gradient_accumulation_steps=1, effective_global_batch_size=job['batch_size'],
        total_folds=10, selected_folds=[1,2,6,9], smoke=config['smoke'],
        real_train_rows=len(train), synthetic_rows=len(synthetic), validation_rows=len(valid), test_rows=len(test),
        formal_real_train_rows=audit['formal_real_train_rows'], formal_validation_rows=3000,
        generator_result_sha256=audit['generator_result_sha256'], synthetic_sha256=audit['synthetic_reference']['sha256'],
        completed_at=time.time(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write_json(directory/'result.json', result)
    (directory/'failure.json').unlink(missing_ok=True)
    print(json.dumps(dict(event='fold_complete', test=test_metrics, elapsed_seconds=result['elapsed_seconds'])), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--stage', choices=('generator','downstream'), required=True)
    parser.add_argument('--job-id', required=True)
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    config = json.loads(manifest.read_text())
    check_config(config)
    jobs = config['generator_jobs'] if args.stage=='generator' else config['jobs']
    job = next(j for j in jobs if j['id']==args.job_id)
    directory = manifest.parent/('generators' if args.stage=='generator' else 'runs')/job['id']
    try:
        import torch
        if config['gradient_accumulation_steps']!=1 or int(os.environ.get('WORLD_SIZE','1'))!=1:
            raise ValueError('Exactly one GPU and no gradient accumulation are required')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Each stage must see exactly one CUDA/PPU device')
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Fail closed if any reused code tries to serialize weights.
        def no_checkpoint(*args, **kwargs):
            raise RuntimeError('Checkpoint serialization is disabled in this experiment')
        torch.save = no_checkpoint
        (run_generator if args.stage=='generator' else run_downstream)(manifest, config, job)
        checkpoints = [p for p in directory.rglob('*') if p.suffix in ('.pt','.pth','.bin','.ckpt','.safetensors')]
        if checkpoints:
            raise RuntimeError(f'Unexpected checkpoints: {checkpoints}')
    except Exception as error:
        write_json(directory/'failure.json', dict(error_type=type(error).__name__, detail=str(error),
            traceback=traceback.format_exc()))
        traceback.print_exc()
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

# Version 1 adds RAM-only label-specific generator training, 30000-candidate
# sampling, immutable balanced +100 selection, and fold-aware classifier inputs.
