#!/usr/bin/env python3
"""VQ-VAE with a learned autoregressive prior for DNA sequences (one model pair per class).

Follows van den Oord, Vinyals & Kavukcuoglu, "Neural Discrete Representation Learning" (NeurIPS 2017):

  stage 1  VQ-VAE: encoder -> nearest codebook vector -> decoder, trained with a uniform prior. Loss = reconstruction
           log-likelihood + beta * commitment loss, beta = 0.25, K = 512 codes, encoder = two stride-2 convolutions of
           width 4 followed by two residual blocks (ReLU, 3-wide convolution, ReLU, 1-wide convolution), 256 hidden
           units, decoder mirrored with two transposed convolutions; Adam, learning rate 2e-4, batch size 128 (their
           Sections 3.2 and 4.1). The codebook is updated with exponential moving averages, decay 0.99 (their
           Appendix A.1). Their Eq. 3 (codebook learned by a loss term, codebook_update='loss') is implemented too, but
           in the development runs of 2026-11-18 (promoter_all, fold 1, class 1) it used 40 of 512 codes and
           reconstructed 74% of held-out bases after 26,000 steps and differed a lot between two runs, whereas the
           moving-average update reached 64 codes and 83% within 3,000 steps.
  stage 2  an autoregressive prior fitted to the discrete codes of the training sequences (their Section 3.3; PixelCNN for
           images, WaveNet for audio). DNA codes form a 1-D sequence, so the prior is a WaveNet-style stack of dilated
           causal convolutions with gated activations.
  sampling ancestral sampling of a code sequence from the prior, one pass through the decoder, and one base per
           position drawn from the decoder's distribution p(x | z).

No real sequence is passed through the decoder at generation time.

What the paper leaves open and what is used here (agreed with the author of the manuscript on 2026-11-18):
  * images -> DNA: 1-D convolutions on one-hot bases; a code covers 4 bases (two stride-2 layers);
  * reconstruction term: the log-likelihood of a base under a 4-way softmax (cross-entropy), the categorical counterpart
    of the mean squared error the paper uses for pixels;
  * class labels: one VQ-VAE and one prior per class, no conditioning;
  * codebook initialisation (not stated in the paper): encoder outputs of random training positions;
  * training length: the paper trains 250,000 steps on CIFAR-10; here 10% of the generator's training sequences are held
    out, training stops when the held-out loss no longer improves (250,000 steps at most) and the weights with the best
    held-out loss are kept. The prior is selected the same way on the codes of the held-out sequences.

Used by run_vqvae_prior_27000.py; the command line below is for development runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASES = 'ACGT'
_COMPLEMENT = str.maketrans('ACGT', 'TGCA')
_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(BASES.encode()):
    _LUT[_b] = _i

CONFIG = dict(
    version=2,          # 2: sampling computes one position per step (version 1 re-ran the prior on a growing prefix,
                        # which made the GPU memory cache grow to more than 18 GB for 1,000-bp sequences)
    heldout_fraction=0.1,
    vqvae=dict(hidden=256, embedding_dim=64, num_embeddings=512, commitment_cost=0.25,
               reconstruction='cross-entropy over the four bases', codebook_update='ema', ema_decay=0.99,
               codebook_init='encoder', optimizer='Adam', learning_rate=2e-4, batch_size=128,
               max_steps=250000, eval_every_steps=500, patience_evals=10, min_delta=1e-3),
    prior=dict(kind='dilated causal convolutions with gated activations (WaveNet-style)', channels=128,
               skip_channels=256, dilations=[1, 2, 4, 8, 16, 32, 64, 128] * 2, kernel=2, optimizer='Adam',
               learning_rate=2e-4, batch_size=128, max_epochs=400, patience_epochs=10, min_delta=1e-3),
    sampling=dict(prior='ancestral, temperature 1', decoder='one base per position drawn from the decoder softmax p(x|z)',
                  candidates_per_label=15000, sample_batch=500, max_rounds=160,
                  reject='same sequence or reverse complement as a generator training sequence or an earlier candidate'),
    selection=dict(rows=27000, per_label=13500, seed=42,
                   rule='random.Random(42).sample of 13,500 per label among candidates that are not identical to any '
                        'sequence of the real pool or the test set, then one shuffle (as prepare_comparison_27000.py)'),
)


def canonical(sequence):
    """A sequence and its reverse complement count as the same DNA example."""
    reverse = sequence.translate(_COMPLEMENT)[::-1]
    return min(sequence, reverse)


def encode(sequences):
    """List of equal-length A/C/G/T strings -> uint8 tensor (N, L) with values 0..3."""
    array = _LUT[np.frombuffer(''.join(sequences).encode(), dtype=np.uint8).reshape(len(sequences), -1)]
    if array.max() > 3:
        raise ValueError('Sequences must contain A, C, G and T only')
    return torch.from_numpy(array.copy())


def decode(indices):
    lut = np.frombuffer(BASES.encode(), dtype=np.uint8)
    return [row.tobytes().decode() for row in lut[indices.cpu().numpy()]]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class ResidualBlock(nn.Module):
    """ReLU, 3-wide convolution, ReLU, 1-wide convolution, added to the input (the paper's residual block)."""

    def __init__(self, hidden):
        super().__init__()
        self.block = nn.Sequential(nn.ReLU(), nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(), nn.Conv1d(hidden, hidden, 1))

    def forward(self, x):
        return x + self.block(x)


class VQVAE(nn.Module):
    def __init__(self, hidden=256, embedding_dim=64, num_embeddings=512, commitment_cost=0.25, codebook_update='loss',
                 ema_decay=0.99, **_):
        super().__init__()
        self.num_embeddings, self.commitment_cost = num_embeddings, commitment_cost
        self.codebook_update, self.ema_decay = codebook_update, ema_decay
        assert codebook_update in ('loss', 'ema')
        self.encoder = nn.Sequential(
            nn.Conv1d(4, hidden, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 4, stride=2, padding=1),
            ResidualBlock(hidden), ResidualBlock(hidden), nn.ReLU(),
            nn.Conv1d(hidden, embedding_dim, 1))
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)
        if codebook_update == 'ema':                                 # paper Appendix A.1 (Eqs. 6-8)
            self.codebook.weight.requires_grad_(False)
            self.register_buffer('ema_count', torch.ones(num_embeddings))
            self.register_buffer('ema_sum', self.codebook.weight.data.clone())
        self.decoder = nn.Sequential(
            nn.Conv1d(embedding_dim, hidden, 3, padding=1),
            ResidualBlock(hidden), ResidualBlock(hidden), nn.ReLU(),
            nn.ConvTranspose1d(hidden, hidden, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(hidden, 4, 4, stride=2, padding=1))

    def encode_latent(self, bases):
        return self.encoder(F.one_hot(bases.long(), 4).permute(0, 2, 1).float())

    def nearest(self, latent):
        b, d, t = latent.shape
        flat = latent.permute(0, 2, 1).reshape(-1, d)
        weight = self.codebook.weight
        distance = flat.pow(2).sum(1, keepdim=True) - 2.0 * flat @ weight.t() + weight.pow(2).sum(1)
        return distance.argmin(1).view(b, t)

    @torch.no_grad()
    def init_codebook_from_encoder(self, bases, generator):
        """Start every code at the encoder output of a random training position (the paper does not state its
        initialisation)."""
        latent = self.encode_latent(bases).permute(0, 2, 1).reshape(-1, self.codebook.embedding_dim)
        pick = torch.randperm(len(latent), generator=generator)[:self.num_embeddings].to(latent.device)
        self.codebook.weight.data.copy_(latent[pick])
        if self.codebook_update == 'ema':
            self.ema_sum.copy_(latent[pick])
            self.ema_count.fill_(1.0)

    @torch.no_grad()
    def ema_step(self, latent, codes):
        d = latent.shape[1]
        flat = latent.detach().permute(0, 2, 1).reshape(-1, d)
        index = codes.reshape(-1)
        count = torch.bincount(index, minlength=self.num_embeddings).float()
        total = torch.zeros_like(self.ema_sum).index_add_(0, index, flat)
        self.ema_count.mul_(self.ema_decay).add_(count, alpha=1 - self.ema_decay)
        self.ema_sum.mul_(self.ema_decay).add_(total, alpha=1 - self.ema_decay)
        n = self.ema_count.sum()
        smoothed = (self.ema_count + 1e-5) / (n + self.num_embeddings * 1e-5) * n
        self.codebook.weight.data.copy_(self.ema_sum / smoothed.unsqueeze(1))

    def forward(self, bases):
        latent = self.encode_latent(bases)
        codes = self.nearest(latent)
        if self.codebook_update == 'ema' and self.training:
            self.ema_step(latent, codes)
        quantized = self.codebook(codes).permute(0, 2, 1)
        if self.codebook_update == 'ema':
            vq_loss = self.commitment_cost * F.mse_loss(latent, quantized.detach())
        else:
            # codebook loss moves the code towards the encoder output; commitment loss does the opposite (stop-gradients)
            vq_loss = F.mse_loss(quantized, latent.detach()) + self.commitment_cost * F.mse_loss(latent, quantized.detach())
        quantized = latent + (quantized - latent).detach()          # straight-through estimator
        return self.decoder(quantized), vq_loss, codes

    @torch.no_grad()
    def codes(self, bases, batch=1024):
        self.eval()
        return torch.cat([self.nearest(self.encode_latent(bases[i:i + batch])) for i in range(0, len(bases), batch)])

    @torch.no_grad()
    def decode_codes(self, codes, generator=None):
        """Bases for a batch of code sequences: drawn from the decoder distribution p(x | z) when a random generator
        is given, otherwise the most likely base at each position."""
        self.eval()
        logits = self.decoder(self.codebook(codes).permute(0, 2, 1))
        if generator is None:
            return logits.argmax(1)
        probabilities = torch.softmax(logits.float(), dim=1).permute(0, 2, 1)
        return torch.multinomial(probabilities.reshape(-1, 4), 1, generator=generator).view(probabilities.shape[:2])


class GatedLayer(nn.Module):
    def __init__(self, channels, skip_channels, dilation, kernel):
        super().__init__()
        self.pad = dilation * (kernel - 1)
        self.conv = nn.Conv1d(channels, 2 * channels, kernel, dilation=dilation)
        self.residual = nn.Conv1d(channels, channels, 1)
        self.skip = nn.Conv1d(channels, skip_channels, 1)

    def forward(self, x):
        a, b = self.conv(F.pad(x, (self.pad, 0))).chunk(2, dim=1)       # left padding only: causal
        z = torch.tanh(a) * torch.sigmoid(b)
        return x + self.residual(z), self.skip(z)


class CausalPrior(nn.Module):
    """p(c_1..c_T) = prod_t p(c_t | c_<t) over the K discrete codes."""

    def __init__(self, num_embeddings=512, channels=128, skip_channels=256, dilations=(1, 2, 4, 8), kernel=2, **_):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding = nn.Embedding(num_embeddings + 1, channels)       # last index = start token
        self.layers = nn.ModuleList(GatedLayer(channels, skip_channels, d, kernel) for d in dilations)
        self.head = nn.Sequential(nn.ReLU(), nn.Conv1d(skip_channels, skip_channels, 1), nn.ReLU(),
                                  nn.Conv1d(skip_channels, num_embeddings, 1))

    def forward(self, codes):
        """codes (B, T) -> logits (B, K, T); logits[:, :, t] uses codes[:, :t] only."""
        start = torch.full((codes.shape[0], 1), self.num_embeddings, dtype=torch.long, device=codes.device)
        x = self.embedding(torch.cat([start, codes[:, :-1]], dim=1)).permute(0, 2, 1)
        total = 0
        for layer in self.layers:
            x, skip = layer(x)
            total = total + skip
        return self.head(total)

    @torch.no_grad()
    def step_logits(self, previous, t, buffers):
        """Logits of position t given the code at position t - 1 (`previous`; the start token at t = 0). `buffers`
        holds the inputs of every layer at the earlier positions, so one position costs one column per layer and all
        tensors keep the same shape from step to step. Same numbers as forward()."""
        x = self.embedding(previous)
        total = 0
        for layer, buffer in zip(self.layers, buffers):
            buffer[:, :, t] = x
            dilation = layer.conv.dilation[0]
            weight = layer.conv.weight                                   # (2C, C, 2); index 0 = the older input
            y = x @ weight[:, :, 1].t() + layer.conv.bias
            if t >= dilation:
                y = y + buffer[:, :, t - dilation] @ weight[:, :, 0].t()
            a, b = y.chunk(2, dim=1)
            z = torch.tanh(a) * torch.sigmoid(b)
            total = total + z @ layer.skip.weight[:, :, 0].t() + layer.skip.bias
            x = x + z @ layer.residual.weight[:, :, 0].t() + layer.residual.bias
        hidden = torch.relu(torch.relu(total) @ self.head[1].weight[:, :, 0].t() + self.head[1].bias)
        return hidden @ self.head[3].weight[:, :, 0].t() + self.head[3].bias

    @torch.no_grad()
    def sample(self, count, length, generator):
        """Ancestral sampling of `count` code sequences."""
        self.eval()
        assert all(layer.conv.kernel_size[0] == 2 for layer in self.layers)
        device = self.embedding.weight.device
        codes = torch.zeros(count, length, dtype=torch.long, device=device)
        buffers = [torch.zeros(count, self.embedding.embedding_dim, length, device=device) for _ in self.layers]
        previous = torch.full((count,), self.num_embeddings, dtype=torch.long, device=device)
        for t in range(length):
            logits = self.step_logits(previous, t, buffers)
            previous = torch.multinomial(torch.softmax(logits.float(), dim=1), 1, generator=generator).squeeze(1)
            codes[:, t] = previous
        return codes


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def evaluate_vqvae(model, bases, batch=512):
    model.eval()
    loss = correct = vq = 0.0
    usage = torch.zeros(model.num_embeddings, device=bases.device)
    for i in range(0, len(bases), batch):
        x = bases[i:i + batch].long()
        logits, vq_loss, codes = model(x)
        loss += float(F.cross_entropy(logits, x, reduction='sum'))
        correct += float((logits.argmax(1) == x).sum())
        vq += float(vq_loss) * len(x)
        usage += torch.bincount(codes.reshape(-1), minlength=model.num_embeddings).float()
    p = usage / usage.sum()
    perplexity = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))
    n = bases.numel()
    return dict(cross_entropy=loss / n, accuracy=correct / n, vq_loss=vq / len(bases), perplexity=perplexity,
                codes_used=int((usage > 0).sum()))


def train_vqvae(train, heldout, cfg, seed, log):
    """train / heldout: uint8 tensors (N, L) on the target device."""
    torch.manual_seed(seed)
    model = VQVAE(**cfg).to(train.device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg['learning_rate'])
    shuffle = torch.Generator().manual_seed(seed)
    if cfg.get('codebook_init') == 'encoder':
        model.init_codebook_from_encoder(train[torch.randperm(len(train), generator=shuffle)[:256].to(train.device)].long(), shuffle)
    step, best, reference, bad, best_state, best_step, history, reason = 0, math.inf, math.inf, 0, None, 0, [], None
    started = time.time()
    running = 0.0
    while reason is None:
        order = torch.randperm(len(train), generator=shuffle).to(train.device)
        for i in range(0, len(order), cfg['batch_size']):
            x = train[order[i:i + cfg['batch_size']]].long()
            model.train()
            logits, vq_loss, _ = model(x)
            reconstruction = F.cross_entropy(logits, x)
            loss = reconstruction + vq_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite VQ-VAE loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            running += float(reconstruction.detach())
            if step % cfg['eval_every_steps'] == 0:
                metrics = evaluate_vqvae(model, heldout)
                metrics.update(step=step, train_cross_entropy=running / cfg['eval_every_steps'], seconds=time.time() - started)
                running = 0.0
                if metrics['cross_entropy'] < best:
                    best, best_state, best_step = metrics['cross_entropy'], cpu_state(model), step
                if metrics['cross_entropy'] < reference - cfg['min_delta']:
                    reference, bad = metrics['cross_entropy'], 0
                else:
                    bad += 1
                history.append(metrics)
                log(event='vqvae_eval', **metrics, evaluations_without_improvement=bad)
                if bad >= cfg['patience_evals']:
                    reason = f"held-out loss did not improve by {cfg['min_delta']} for {cfg['patience_evals']} evaluations"
                elif step >= cfg['max_steps']:
                    reason = f"reached {cfg['max_steps']} steps"
                if reason:
                    break
    model.load_state_dict(best_state)
    final = evaluate_vqvae(model, heldout)
    return model, dict(steps=step, selected_step=best_step, stop_reason=reason, heldout=final, train=evaluate_vqvae(model, train),
                       seconds=time.time() - started), history


@torch.no_grad()
def prior_nll(model, codes, batch=512):
    model.eval()
    total = 0.0
    for i in range(0, len(codes), batch):
        c = codes[i:i + batch]
        total += float(F.cross_entropy(model(c), c, reduction='sum'))
    return total / codes.numel()


def train_prior(train_codes, heldout_codes, cfg, num_embeddings, seed, log):
    torch.manual_seed(seed)
    model = CausalPrior(num_embeddings=num_embeddings, **cfg).to(train_codes.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    shuffle = torch.Generator().manual_seed(seed)
    best, reference, bad, best_state, best_epoch, history, reason = math.inf, math.inf, 0, None, 0, [], None
    started = time.time()
    for epoch in range(1, cfg['max_epochs'] + 1):
        order = torch.randperm(len(train_codes), generator=shuffle).to(train_codes.device)
        model.train()
        running, batches = 0.0, 0
        for i in range(0, len(order), cfg['batch_size']):
            c = train_codes[order[i:i + cfg['batch_size']]]
            loss = F.cross_entropy(model(c), c)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite prior loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        nll = prior_nll(model, heldout_codes)
        if nll < best:
            best, best_state, best_epoch = nll, cpu_state(model), epoch
        if nll < reference - cfg['min_delta']:
            reference, bad = nll, 0
        else:
            bad += 1
        record = dict(epoch=epoch, train_nll=running / batches, heldout_nll=nll, seconds=time.time() - started)
        history.append(record)
        log(event='prior_eval', **record, epochs_without_improvement=bad)
        if bad >= cfg['patience_epochs']:
            reason = f"held-out loss did not improve by {cfg['min_delta']} for {cfg['patience_epochs']} epochs"
            break
    else:
        reason = f"reached {cfg['max_epochs']} epochs"
    model.load_state_dict(best_state)
    return model, dict(epochs=len(history), selected_epoch=best_epoch, stop_reason=reason, heldout_nll=best,
                       train_nll=prior_nll(model, train_codes), uniform_nll=math.log(num_embeddings),
                       seconds=time.time() - started), history


@torch.no_grad()
def nearest_identity(query, reference, chunk=256):
    """Largest fraction of position-wise identical bases between each query row and any reference row."""
    length = query.shape[1]
    ref = F.one_hot(reference.long(), 4).reshape(len(reference), -1).float().t().contiguous()
    best = []
    for i in range(0, len(query), chunk):
        q = F.one_hot(query[i:i + chunk].long(), 4).reshape(-1, length * 4).float()
        best.append((q @ ref).max(1).values / length)
    return torch.cat(best)


def quantiles(values):
    v = np.asarray(values, dtype=float)
    return dict(zip(('min', 'q05', 'median', 'q95', 'max'), (round(float(x), 4) for x in np.quantile(v, [0, .05, .5, .95, 1]))))


def split_heldout(count, fraction, seed):
    order = list(range(count))
    random.Random(seed).shuffle(order)
    k = round(count * fraction)
    return sorted(order[k:]), sorted(order[:k])


def generate_label(sequences, label, directory, config, device, seed, used, log, save_weights=True):
    """Train VQ-VAE and prior on the sequences of one class, sample candidates. `used` holds the canonical keys that a
    candidate must not repeat (all generator training sequences and earlier candidates); it is updated in place."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    length = len(sequences[0])
    if length % 4:
        raise ValueError('Sequence length must be divisible by 4 (two stride-2 layers)')
    train_index, heldout_index = split_heldout(len(sequences), config['heldout_fraction'], seed)
    bases = encode(sequences).to(device)
    train, heldout = bases[train_index], bases[heldout_index]
    log(event='label_start', label=label, rows=len(sequences), train=len(train), heldout=len(heldout), length=length)

    vqvae, vq_info, vq_history = train_vqvae(train, heldout, config['vqvae'], seed, log)
    write_json(directory / 'vqvae_history.json', vq_history)
    train_codes, heldout_codes = vqvae.codes(train), vqvae.codes(heldout)
    prior, prior_info, prior_history = train_prior(train_codes, heldout_codes, config['prior'],
                                                   config['vqvae']['num_embeddings'], seed + 1, log)
    write_json(directory / 'prior_history.json', prior_history)
    if save_weights:
        torch.save(dict(vqvae=cpu_state(vqvae), prior=cpu_state(prior), config=config), directory / 'generator_weights.pt')

    sampling = config['sampling']
    generator = torch.Generator(device=device).manual_seed(seed + 2)
    accepted, accepted_bases = [], []
    counts = dict(sampled=0, rejected_training_or_duplicate=0)
    started = time.time()
    for _ in range(sampling['max_rounds']):
        need = sampling['candidates_per_label'] - len(accepted)
        if need <= 0:
            break
        codes = prior.sample(min(sampling['sample_batch'], max(need, 256)), train_codes.shape[1], generator)
        generated = vqvae.decode_codes(codes, generator)
        for row, sequence in zip(generated, decode(generated)):
            counts['sampled'] += 1
            key = canonical(sequence)
            if key in used:
                counts['rejected_training_or_duplicate'] += 1
            elif len(accepted) < sampling['candidates_per_label']:
                used.add(key)
                accepted.append(sequence)
                accepted_bases.append(row)
        log(event='sampling', label=label, accepted=len(accepted), **counts)
    if len(accepted) < sampling['candidates_per_label']:
        raise RuntimeError(f'Only {len(accepted)} unique candidates for label {label}')
    with (directory / 'candidates.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'label'])
        writer.writerows((s, label) for s in accepted)

    # Diagnostics only (never used to select or reject a sequence): are generated sequences copies of training rows?
    probe = torch.stack(accepted_bases[:1000])
    all_real = bases
    identity = dict(
        generated_vs_generator_training=quantiles(nearest_identity(probe, all_real).cpu()),
        heldout_real_vs_generator_training=quantiles(nearest_identity(heldout[:1000], train).cpu()),
        note='largest fraction of position-wise identical bases to any reference sequence; first 1,000 rows')
    result = dict(label=label, rows=len(sequences), train_rows=len(train), heldout_rows=len(heldout), length=length,
                  code_length=int(train_codes.shape[1]), seed=seed, vqvae=vq_info, prior=prior_info,
                  sampling=dict(counts, candidates=len(accepted), seconds=time.time() - started), identity=identity,
                  gpu_memory_reserved_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20) if bases.is_cuda else None)
    write_json(directory / 'result.json', result)
    log(event='label_complete', label=label, vqvae=vq_info, prior=prior_info, identity=identity)
    del vqvae, prior, bases, train, heldout, train_codes, heldout_codes
    torch.cuda.empty_cache()
    return accepted, result


def generate_fold(train_rows, forbidden_exact, directory, config, device, seed, log, save_weights=True):
    """train_rows: [(sequence, label)] = the real training sequences this generator may see. forbidden_exact: sequences
    that a selected row must not equal (real pool and test set). Writes candidates_30000.csv and synthetic_27000.csv."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    used = {canonical(s) for s, _ in train_rows}
    candidates, labels = [], {}
    for label in (0, 1):
        sequences = [s for s, y in train_rows if y == label]
        accepted, labels[str(label)] = generate_label(sequences, label, directory / f'label_{label}', config, device,
                                                      seed + 100 * label, used, log, save_weights)
        candidates += [(s, label) for s in accepted]
    with (directory / 'candidates_30000.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'label'])
        writer.writerows(candidates)
    selection = config['selection']
    seen, eligible = set(), {0: [], 1: []}
    for i, (s, y) in enumerate(candidates):
        if s not in forbidden_exact and s not in seen:
            eligible[y].append(i)
            seen.add(s)
    rng = random.Random(selection['seed'])
    chosen = [i for y in (0, 1) for i in rng.sample(eligible[y], selection['per_label'])]
    rng.shuffle(chosen)
    with (directory / 'synthetic_27000.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'label'])
        writer.writerows(candidates[i] for i in chosen)
    return dict(candidate_rows=len(candidates), eligible_per_label={str(k): len(v) for k, v in eligible.items()},
                selected_rows=len(chosen), sampled_indices=chosen, labels=labels)


def main():
    parser = argparse.ArgumentParser(description='Development run of the generator on one task, fold and class.')
    parser.add_argument('--task', required=True)
    parser.add_argument('--fold', type=int, default=1)
    parser.add_argument('--label', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--candidates', type=int, default=2000)
    parser.add_argument('--set', nargs='*', default=[], help='overrides such as vqvae.learning_rate=1e-3')
    args = parser.parse_args()
    import copy
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from comparison_27000_common import LENGTHS, ROOT, read_rows
    config = copy.deepcopy(CONFIG)
    config['sampling']['candidates_per_label'] = args.candidates
    if args.max_steps:
        config['vqvae']['max_steps'] = args.max_steps
    for item in args.set:
        key, value = item.split('=', 1)
        section, name = key.split('.')
        try:
            config[section][name] = json.loads(value)
        except ValueError:
            config[section][name] = value
    manifest = json.loads((ROOT / 'outputs/comparison_27000_random90_cv10_20260920/experiment.json').read_text())
    base = ROOT / 'data/NT_real_plus_synthetic_kfold_dnabert2（100）' / args.task
    real = read_rows(base / 'real_kfold_pool.csv', LENGTHS[args.task])
    rows = [real[i] for i in manifest['clean_folds'][args.task][str(args.fold)]['train_indices']]

    def log(**event):
        print(json.dumps(event), flush=True)
    used = {canonical(s) for s, _ in rows}
    generate_label([s for s, y in rows if y == args.label], args.label, args.output, config, torch.device('cuda', 0),
                   42 + 1000 * args.fold + 100 * args.label, used, log)


if __name__ == '__main__':
    main()
