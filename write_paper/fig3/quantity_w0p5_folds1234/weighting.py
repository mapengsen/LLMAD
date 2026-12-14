"""Per-row loss weights for the Hugging Face trainers (DNABERT-2 engine, GROVER, HyenaDNA).

The training loss of a batch is sum_i w_i * CE_i / sum_i w_i (Methods eq. 1, same formula as the
Fig. 4a,b weighted joint training). Real rows have w = 1, generated rows w = 0.5.

Only batches that carry the key ``sample_weight`` take the weighted path. Batches without it (all
validation/test batches, and DNABERT-2 training batches that contain no generated row) use the
trainer's original loss, which is the plain mean cross-entropy and therefore equal to the weighted
loss with all weights 1 (checked numerically by check_weighted_loss.py).
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

KEY = "sample_weight"


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor,
                           bf16: bool = True) -> torch.Tensor:
    """In a BF16 Trainer the model's own loss is computed inside its autocast forward on BF16 logits, while
    compute_loss sees the logits already cast to float32 by accelerate. Recomputing the per-row loss on the
    BF16 logits under BF16 autocast reproduces the model's own loss exactly when all weights are 1
    (checked inside real Trainer steps for GROVER/transformers 4.56 and DNABERT-2/4.49)."""
    flat_logits, flat_labels = logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    if bf16:
        with torch.autocast(device_type=logits.device.type, dtype=torch.bfloat16):
            per_example = F.cross_entropy(flat_logits.to(torch.bfloat16), flat_labels, reduction="none")
    else:
        per_example = F.cross_entropy(flat_logits.float(), flat_labels, reduction="none")
    per_example = per_example.float()
    weights = weights.to(device=per_example.device, dtype=per_example.dtype).reshape(-1)
    if weights.shape != per_example.shape:
        raise ValueError(f"weight/batch size mismatch: {tuple(weights.shape)} vs {tuple(per_example.shape)}")
    return (per_example * weights).sum() / weights.sum()


def make_weighted_trainer(base):
    """Subclass of a transformers.Trainer class whose compute_loss honours ``sample_weight``."""

    class WeightedTrainer(base):
        _w0p5_logged = 0

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if KEY not in inputs:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            inputs = dict(inputs)
            weights = inputs.pop(KEY)
            # Labels stay in the forward call: the model also returns its own (unweighted) loss, which the
            # audit below compares with the weighted formula at w = 1 on the same forward pass.
            outputs = model(**inputs)
            labels = inputs["labels"]
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs[1]
            loss = weighted_cross_entropy(logits, labels, weights, bf16=bool(self.args.bf16))
            if self._w0p5_logged < 3:  # audit trail in the job log: the first weighted batches
                self._w0p5_logged += 1
                values = weights.detach().float().cpu()
                with torch.no_grad():
                    ones = weighted_cross_entropy(logits.detach(), labels, torch.ones_like(weights),
                                                  bf16=bool(self.args.bf16))
                own = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
                print(json.dumps(dict(event="weighted_batch", training=bool(model.training), rows=int(values.numel()),
                                      weight_values=sorted({round(float(v), 4) for v in values}),
                                      rows_below_1=int((values < 1).sum()), weighted_loss=float(loss.detach()),
                                      model_own_loss=float(own.detach()), formula_at_w1=float(ones),
                                      abs_diff_at_w1=abs(float(own.detach()) - float(ones)))), flush=True)
            return (loss, outputs) if return_outputs else loss

    WeightedTrainer.__name__ = WeightedTrainer.__qualname__ = "Weighted" + base.__name__
    return WeightedTrainer


def add_weights_to_batch(batch: dict, instances) -> dict:
    """Attach ``sample_weight`` when at least one instance of the batch carries a weight."""
    if any(KEY in instance for instance in instances):
        batch[KEY] = torch.tensor([float(instance.get(KEY, 1.0)) for instance in instances], dtype=torch.float32)
    return batch
