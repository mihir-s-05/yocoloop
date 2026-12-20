"""Train and compare model variants on synthetic sequence tasks."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from . import data
from .data import HISTORY_TASKS, TASKS, VOCAB_SIZE, make_batch, make_pairs
from .diagnostics import pair_predictions, predictions, record_offsets, record_pairs
from .model import ARMS, CED, Config

SCREEN_SEED = 0
FINAL_SEEDS = (1, 2, 3)


def lengths(task):
    return (512,) if task in HISTORY_TASKS else (64, 256, 512)


def optimizer_for(model, encoder_lr, decoder_lr):
    groups = {"encoder": [], "decoder": []}
    for name, p in model.named_parameters():
        enc = name.startswith(("embedding.", "encoder.", "global_kv."))
        groups["encoder" if enc else "decoder"].append(p)
    return torch.optim.AdamW(
        [
            {"params": groups["encoder"], "lr": encoder_lr},
            {"params": groups["decoder"], "lr": decoder_lr},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )


def train_step(model, opt, batch):
    device = model.embedding.weight.device
    opt.zero_grad(set_to_none=True)
    target = batch.targets.to(device)
    logits = model(
        batch.tokens.to(device), score_last=target.size(1), checkpoint_chunks="reentrant"
    )
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.item(), norm.item()


def evaluate(model, task, length, batch_size, eval_batches, *, final):
    """Independent evaluation stream, identical across training seeds and variants."""
    model.eval()
    c, w = model.cfg.chunk_size, model.cfg.window
    answers = Counter()
    offsets = Counter()
    swaps = Counter()
    queries = 0
    for i in range(eval_batches):
        seed = -(2 * i + 1 + int(final))
        batch = make_batch(task, batch_size, length, seed, w)
        pred = predictions(model, batch)
        for name, y in pred.items():
            answers[name] += int((y == batch.targets).sum())
        queries += batch.targets.numel()
        if task not in HISTORY_TASKS:
            continue
        record_offsets(offsets, batch.times, pred["normal"] == batch.targets, c, length)
        if model.cfg.arm == "F":
            pairs = make_pairs(task, batch_size, length, seed, c, w)
            record_pairs(swaps, pairs, pair_predictions(model, pairs), c)
    accuracy = {name: count / queries for name, count in answers.items()}
    return {
        "queries": queries,
        "accuracy": accuracy,
        "offsets": dict(offsets),
        "pairs": dict(swaps),
    }


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_one(args, task, arm, chunk, seed):
    path = args.output / f"{task}-{arm}-c{chunk}-s{seed}"
    path.mkdir()
    torch.manual_seed(seed)
    cfg = Config(VOCAB_SIZE, arm, chunk)
    model = CED(cfg).to(args.device)
    opt = optimizer_for(model, args.encoder_lr, args.decoder_lr)
    sizes = lengths(task)
    meta = {
        "task": task,
        "model": asdict(cfg),
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_lengths_cyclic": sizes,
        "eval_lengths": sizes,
        "examples": args.steps * args.batch_size,
    }
    save_json(path / "config.json", meta)
    print(path, meta["parameters"], "parameters", flush=True)

    total_tokens = 0
    start = time.perf_counter()
    with (path / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(args.steps):
            length = sizes[step % len(sizes)]
            batch = make_batch(task, args.batch_size, length, (step << 2) + seed, cfg.window)
            total_tokens += batch.tokens.numel()
            loss, grad_norm = train_step(model, opt, batch)
            record = {"step": step + 1, "length": length, "loss": loss, "grad_norm": grad_norm}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            if step == 0 or (step + 1) % 50 == 0 or step + 1 == args.steps:
                log.flush()
                print(record, flush=True)
    seconds = time.perf_counter() - start
    torch.save({"config": asdict(cfg), "weights": model.state_dict()}, path / "model.pt")
    results = {
        "train_seconds": seconds,
        "tokens": total_tokens,
        "tokens_per_second": total_tokens / seconds,
        "eval": {
            str(t): evaluate(
                model, task, t, args.batch_size, args.eval_batches, final=args.final is not None
            )
            for t in sizes
        },
    }
    save_json(path / "metrics.json", results)
    print("queries scored", sum(x["queries"] for x in results["eval"].values()), flush=True)
    return results


def summarize(runs):
    """Show paired seed results and descriptive ranges, never treating queries as seeds."""
    scores = defaultdict(dict)
    for (task, arm, c, seed), run in runs.items():
        for length, result in run["eval"].items():
            for condition, accuracy in result["accuracy"].items():
                scores[f"{task}/{length}/c{c}/{arm}/{condition}"][seed] = accuracy
    summary = {}
    for key, by_seed in scores.items():
        values = list(by_seed.values())
        summary[key] = {
            "per_seed": by_seed,
            "mean": statistics.mean(values),
            "min": min(values),
            "max": max(values),
        }
    return summary


def plot_offsets(output, runs):
    """Draw aggregate offset curves using the saved correct and total counts."""
    from matplotlib.figure import Figure

    groups = defaultdict(Counter)
    for (task, arm, c, _), run in runs.items():
        if task in HISTORY_TASKS:
            groups[task, arm, c].update(run["eval"]["512"]["offsets"])
    for task, c in sorted({(task, c) for task, _, c in groups}):
        fig = Figure(figsize=(9, 3.8), layout="constrained")
        for ax, name, label, size in zip(
            fig.subplots(1, 2),
            ("offset", "nearest"),
            ("Operation offset in chunk", "Distance to nearer checkpoint"),
            (c, c // 2 + 1),
            strict=True,
        ):
            for (family, arm, chunk), counts in sorted(groups.items()):
                if (family, chunk) != (task, c):
                    continue
                x = range(size)
                y = [
                    counts[f"{name}/{r}/correct"] / counts[f"{name}/{r}/queries"]
                    if counts[f"{name}/{r}/queries"]
                    else float("nan")
                    for r in x
                ]
                ax.plot(x, y, ".-", label=arm)
            ax.set(xlabel=label, ylabel="Accuracy", ylim=(-0.03, 1.03))
            ax.legend()
        fig.suptitle(f"{task} · C={c}")
        fig.savefig(output / f"{task}-c{c}-offsets.png", dpi=140)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["history"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["F"])
    parser.add_argument("--chunks", nargs="+", choices=[4, 16], default=[16], type=int)
    parser.add_argument("--steps", required=True, type=int, help="AdamW updates per run")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("--encoder-lr", type=float, default=3e-4)
    parser.add_argument("--decoder-lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--final",
        type=Path,
        metavar="PROTOCOL.json",
        help="use three final seeds and archive the preregistered protocol",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 2 or min(args.steps, args.eval_batches, args.threads) < 1:
        parser.error(
            "need batch size >=2 for shuffles and positive steps, eval batches and threads"
        )
    for options in (args.tasks, args.arms, args.chunks):
        if len(set(options)) != len(options):
            parser.error("do not repeat task, arm, or chunk values")
    if args.output.exists():
        parser.error("output directory exists, choose a new directory")
    torch.set_num_threads(args.threads)
    seeds = FINAL_SEEDS if args.final else (SCREEN_SEED,)
    protocol = json.loads(args.final.read_text(encoding="utf-8")) if args.final else None
    if args.final and not protocol:
        parser.error("final runs require a preregistered protocol")
    manifest = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "seeds": seeds,
        "split": "held-out" if args.final else "development",
        "protocol": protocol,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hardware": torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda")
        else platform.processor() or platform.machine(),
        "generator_sha256": hashlib.sha256(Path(data.__file__).read_bytes()).hexdigest(),
        "optimizer": "AdamW, constant learning rates, betas (0.9,0.95), decay 0.1, clip 1",
        "calibration": "learned beta per layer/head/bank, fixed lambda=1",
    }
    args.output.mkdir(parents=True)
    save_json(args.output / "manifest.json", manifest)
    runs = {}
    for task, chunk, seed, arm in product(args.tasks, args.chunks, seeds, args.arms):
        key = (task, arm, chunk, seed)
        runs[key] = run_one(args, *key)
        save_json(args.output / "summary.json", summarize(runs))
    if any(t in HISTORY_TASKS for t in args.tasks):
        plot_offsets(args.output, runs)


if __name__ == "__main__":
    main()
