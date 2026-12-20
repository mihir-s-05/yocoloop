"""Replay queries with edited memory while leaving earlier writes intact."""

from collections import Counter

import torch
from torch import Tensor

from .data import Batch, Pairs
from .model import CED, QueryContext


def slot_mask(context: QueryContext, chunk: Tensor, slots: int) -> Tensor:
    """Map a one-based checkpoint per example to its group of slots in append-only memory."""
    memory = context.summaries
    count = memory.size(2)
    if chunk.shape != (memory.size(0),) or (chunk < 1).any() or (chunk * slots > count).any():
        raise ValueError("checkpoint must be present in each example's history")
    ids = torch.arange(count, device=memory.device) // slots + 1
    return ids[None, :] == chunk.to(memory.device)[:, None]


def transplant(a: QueryContext, b: QueryContext, selected: Tensor, *, values_only=False):
    """Preserve the recipient's keys when testing only the values' payload."""
    donor = b.summaries
    if values_only:
        donor = torch.cat((a.summaries.chunk(2, -1)[0], donor.chunk(2, -1)[1]), dim=-1)
    bank = torch.where(selected[:, None, :, None], donor, a.summaries)
    return a._replace(summaries=bank)


@torch.inference_mode()
def predictions(model: CED, batch: Batch) -> dict[str, Tensor]:
    """Score held-out queries with clean, absent, or length-matched shuffled feedback."""
    tokens = batch.tokens.to(model.embedding.weight.device)
    ctx = model(tokens, capture_queries=True)
    if ctx.encoded.size(1) != batch.targets.size(1):
        raise ValueError("operations must finish on a chunk boundary")
    outputs = {"normal": model.replay(ctx)}
    if ctx.summaries.size(2):
        if len(tokens) < 2:
            raise ValueError("shuffling requires at least two examples")
        removed = torch.zeros(
            len(tokens), ctx.summaries.size(2), dtype=torch.bool, device=tokens.device
        )
        outputs["masked"] = model.replay(ctx, removed)
        outputs["shuffled"] = model.replay(ctx._replace(summaries=ctx.summaries.roll(1, dims=0)))
    return {k: v.argmax(-1).cpu() for k, v in outputs.items()}


@torch.inference_mode()
def pair_predictions(model: CED, pairs: Pairs) -> dict[str, Tensor]:
    if model.cfg.arm != "F":
        raise ValueError("historical checkpoint swaps apply only to F")
    device = model.embedding.weight.device
    a = model(pairs.a.tokens.to(device), capture_queries=True)
    b = model(pairs.b.tokens.to(device), capture_queries=True)
    target = slot_mask(a, pairs.checkpoint, model.cfg.slots)
    # Use a distant real checkpoint, never the queried or adjacent checkpoint.
    count = a.summaries.size(2) // model.cfg.slots
    other_id = (pairs.checkpoint - 1 + count // 2) % count + 1
    other = slot_mask(a, other_id, model.cfg.slots)
    logits = {
        "normal": model.replay(a),
        "mask_target": model.replay(a, ~target),
        "mask_other": model.replay(a, ~other),
        "swap_target": model.replay(transplant(a, b, target)),
        "swap_other": model.replay(transplant(a, b, other)),
        "values_only": model.replay(transplant(a, b, target, values_only=True)),
    }
    return {name: x[:, -1].argmax(-1).cpu() for name, x in logits.items()}


def record_pairs(counts: Counter, pairs: Pairs, predicted: dict[str, Tensor], chunk_size: int):
    """Count correct-to-hybrid changes separately from coincidental target matches."""
    actual = pairs.a.targets.flatten()
    hybrid = pairs.hybrid.flatten()
    boundary = pairs.a.times.flatten() % chunk_size == 0
    counts["attempted"] += pairs.attempted
    counts["qualified"] += len(actual)
    for group, take in (("boundary", boundary), ("interior", ~boundary)):
        valid = (predicted["normal"] == actual) & take
        counts[f"{group}/examples"] += int(take.sum())
        counts[f"{group}/initially_correct"] += int(valid.sum())
        for name, pred in predicted.items():
            prefix = f"{group}/{name}"
            counts[f"{prefix}/correct"] += int(((pred == actual) & take).sum())
            counts[f"{prefix}/hybrid_hits"] += int(((pred == hybrid) & take).sum())
            counts[f"{prefix}/correct_to_hybrid"] += int(((pred == hybrid) & valid).sum())


def record_offsets(counts: Counter, times: Tensor, correct: Tensor, chunk_size: int, length: int):
    offsets = times % chunk_size
    both = (times >= chunk_size) & ((times // chunk_size + 1) * chunk_size <= length)
    for name, values, include in (
        ("offset", offsets, torch.ones_like(both)),
        ("nearest", torch.minimum(offsets, chunk_size - offsets), both),
    ):
        for x in values[include].unique().tolist():
            mask = (values == x) & include
            counts[f"{name}/{x}/queries"] += int(mask.sum())
            counts[f"{name}/{x}/correct"] += int(correct[mask].sum())
