"""Calibrate training throughput on one Colab T4 or G4.

Run from the project root with python -m scripts.calibrate_phase0a OUTPUT.jsonl [--gpu G4].
"""

import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from yocoloop.data import VOCAB_SIZE, make_batch
from yocoloop.model import CED, Config
from yocoloop.train import SCREEN_SEED, optimizer_for, train_step

BATCHES = {"T4": (2, 8, 16, 32), "G4": (32, 64, 128, 192, 256)}
CHUNKS = (16, 4)
WARMUP, SAMPLES = 1, 3


def cuda_check():
    """Compare chunked and tokenwise logits and gradients on the actual GPU."""
    torch.manual_seed(SCREEN_SEED)
    model = CED(Config(VOCAB_SIZE, "F", 4, dim=16, heads=2, hidden=32, window=3)).cuda()
    tokens = torch.randint(0, VOCAB_SIZE, (2, 11), device="cuda")
    ref = model(tokens, tokenwise=True)
    ref[:, -1].square().mean().backward()
    reference = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    result = model(tokens, checkpoint_chunks="reentrant")
    result[:, -1].square().mean().backward()
    torch.testing.assert_close(result, ref, rtol=1e-5, atol=1e-5)
    largest = 0.0
    for k, p in model.named_parameters():
        torch.testing.assert_close(p.grad, reference[k], rtol=1e-5, atol=1e-5, msg=k)
        largest = max(largest, (p.grad - reference[k]).abs().max().item())
    assert model.pooler.queries.grad.norm().item() > 0
    return {"logit_max_abs": (result - ref).abs().max().item(), "grad_max_abs": largest}


def measure(chunk, batch_size, task, length, arm="F"):
    torch.manual_seed(SCREEN_SEED)
    cfg = Config(VOCAB_SIZE, arm=arm, chunk_size=chunk)
    model = CED(cfg).cuda()
    opt = optimizer_for(model, 3e-4, 2e-4)
    steps = []
    for step in range(WARMUP + SAMPLES):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        batch = make_batch(task, batch_size, length, step * 4 + SCREEN_SEED, cfg.window)
        loss, grad_norm = train_step(model, opt, batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not (math.isfinite(loss) and math.isfinite(grad_norm)):
            raise ArithmeticError("nonfinite loss or gradient")
        steps.append(
            {
                "seconds": elapsed,
                "loss": loss,
                "grad_norm": grad_norm,
                "allocated_bytes": torch.cuda.max_memory_allocated(),
                "reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        )
        print(
            f"{arm} C={chunk} B={batch_size} T={length} update {step + 1}: "
            f"{elapsed:.3f}s loss={loss:.4f}",
            flush=True,
        )

    measured = [s["seconds"] for s in steps[WARMUP:]]
    median = statistics.median(measured)
    return {
        "steps": steps,
        "median_s": median,
        "tokens_per_s": batch.tokens.numel() / median,
        "samples_per_s": batch_size / median,
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_allocated_bytes": max(s["allocated_bytes"] for s in steps),
        "peak_reserved_bytes": max(s["reserved_bytes"] for s in steps),
    }


def run(log, target="T4"):
    def emit(kind, **values):
        row = dict(event=kind, time=datetime.now(timezone.utc).isoformat(), **values)
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        print(kind, {k: v for k, v in values.items() if k not in ("steps", "sources")}, flush=True)

    gpu = torch.cuda.get_device_properties(0)
    expected = "RTX PRO 6000 BLACKWELL" if target == "G4" else "T4"
    if expected not in gpu.name.upper():
        raise RuntimeError(f"Expected {target} ({expected}), got {gpu.name}")
    batches = BATCHES[target]
    torch.set_num_threads(4)
    sources = {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*Path("yocoloop").glob("*.py"), Path("scripts/calibrate_phase0a.py")]
    }
    emit(
        "environment",
        target=target,
        batches=batches,
        gpu=gpu.name,
        total_bytes=gpu.total_memory,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=platform.python_version(),
        dtype=str(torch.get_default_dtype()),
        seed=SCREEN_SEED,
        warmup=WARMUP,
        measured=SAMPLES,
        sources=sources,
    )
    emit("cuda_check", **cuda_check())

    def benchmark(c, b, task, length, arm="F"):
        gc.collect()
        torch.cuda.empty_cache()
        args = {"chunk": c, "batch": b, "task": task, "length": length, "arm": arm}
        try:
            row = measure(c, b, task, length, arm)
        except torch.cuda.OutOfMemoryError:
            emit("oom", **args)
            return None
        emit("timing", **args, **row)
        return row

    feasible = {}
    for c in CHUNKS:
        for b in batches:
            row = benchmark(c, b, "history", 512)
            if row is None:
                break
            if row["peak_reserved_bytes"] <= 0.85 * gpu.total_memory:
                feasible[c, b] = row["median_s"]

    common = [b for b in batches if all((c, b) in feasible for c in CHUNKS)]
    if not common:
        raise RuntimeError("No common batch size with at least 15% memory headroom")
    best = max(common, key=lambda b: b / sum(feasible[c, b] for c in CHUNKS))
    emit("selected", batch=best)
    for c in CHUNKS:
        for length in (64, 256, 512):
            benchmark(c, best, "swaps", length)
    emit("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", choices=BATCHES, default="T4")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        run(output, args.gpu)
