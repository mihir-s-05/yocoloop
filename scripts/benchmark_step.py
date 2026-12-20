"""Paired FP32 timing of a training step against a trusted source archive."""

import argparse
import hashlib
import importlib
import json
import math
import statistics
import sys
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from yocoloop import train


def load_reference(archive, directory):
    """Import just the original package under a separate name for paired measurements."""
    root = directory / "baseline"
    root.mkdir()
    with zipfile.ZipFile(archive) as z:
        for module in ("__init__", "data", "diagnostics", "layers", "model", "train"):
            (root / f"{module}.py").write_bytes(z.read(f"yocoloop/{module}.py"))
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module("baseline.train")
    finally:
        sys.path.pop(0)


def setup(code, arm, chunk, device):
    torch.manual_seed(train.SCREEN_SEED)
    model = code.CED(code.Config(code.VOCAB_SIZE, arm, chunk)).to(device)
    return model, code.optimizer_for(model, 3e-4, 2e-4)


def compare(a, b):
    """Check gradients, including unused weights. Record AdamW update rounding separately."""
    max_grad, max_weight = 0.0, 0.0
    for (name, p), (other, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        if name != other or (p.grad is None) != (q.grad is None):
            raise AssertionError(f"Parameter or gradient mismatch at {name}, {other}")
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-5, msg=name)
            max_grad = max(max_grad, (p.grad - q.grad).abs().max().item())
        max_weight = max(max_weight, (p.detach() - q.detach()).abs().max().item())
    return {"max_abs_clipped_grad": max_grad, "max_abs_weight": max_weight}


def bench(reference, args, length):
    implementations = (reference, train)
    pairs = [setup(code, args.arm, args.chunk, args.device) for code in implementations]
    initial = [model.state_dict() for model, _ in pairs]
    torch.testing.assert_close(*initial, atol=0, rtol=0)
    cuda = args.device == "cuda"
    rows = []
    for step in range(args.steps + args.warmup):
        row = {}
        for idx in (0, 1) if step % 2 == 0 else (1, 0):
            code = implementations[idx]
            model, opt = pairs[idx]
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_bytes = torch.cuda.memory_allocated()
            start = time.perf_counter()
            batch = code.make_batch(args.task, args.batch_size, length, step << 2, model.cfg.window)
            loss, norm = code.train_step(model, opt, batch)
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not math.isfinite(loss) or not math.isfinite(norm):
                raise ArithmeticError("Non-finite loss or gradient")
            record = {"seconds": elapsed, "loss": loss, "norm": norm}
            if cuda:
                record["extra_peak_bytes"] = torch.cuda.max_memory_allocated() - start_bytes
            row[("reference", "candidate")[idx]] = record
        if step == 0:
            for key in ("loss", "norm"):
                torch.testing.assert_close(
                    row["reference"][key], row["candidate"][key], atol=1e-5, rtol=1e-5
                )
            first = compare(pairs[0][0], pairs[1][0])
        rows.append(row)
    timed = rows[args.warmup :]
    medians = {
        key: statistics.median(r[key]["seconds"] for r in timed)
        for key in ("reference", "candidate")
    }
    ratios = [r["reference"]["seconds"] / r["candidate"]["seconds"] for r in timed]
    paired = statistics.median(ratios)
    return {
        "length": length,
        "first_step": first,
        "median_s": medians,
        "speedup": medians["reference"] / medians["candidate"],
        "paired_speedup": paired,
        "paired_mad": statistics.median(abs(ratio - paired) for ratio in ratios),
        "candidate_wins": sum(r["reference"]["seconds"] > r["candidate"]["seconds"] for r in timed),
        "steps": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="trusted source zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--arm", choices=train.ARMS, default="F")
    parser.add_argument("--task", choices=train.TASKS, default="parity")
    parser.add_argument("--lengths", nargs="+", type=int, default=[16, 512])
    parser.add_argument("--chunk", type=int, choices=(4, 16), default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.batch_size, *args.lengths) < 1:
        parser.error("Lengths, batch size, warmup and steps must be positive")
    if args.task in train.HISTORY_TASKS and min(args.lengths) < 67:
        parser.error("Historical queries need at least 67 operations with W=64")
    torch.set_num_threads(4)
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(train.__file__).parent.glob("*.py")
    }
    with TemporaryDirectory() as tmp, args.output.open("x", encoding="utf8") as f:
        ref = load_reference(args.reference, Path(tmp))
        meta = {
            "args": vars(args),
            "hardware": hardware,
            "torch": torch.__version__,
            "baseline_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            "sources": sources,
        }
        print(json.dumps(meta, default=str), file=f, flush=True)
        for length in args.lengths:
            result = bench(ref, args, length)
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            print({k: v for k, v in result.items() if k != "steps"}, flush=True)


if __name__ == "__main__":
    main()
