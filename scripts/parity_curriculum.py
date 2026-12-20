"""Train parity on progressively longer sequences using the development split."""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from yocoloop import data
from yocoloop.diagnostics import predictions
from yocoloop.model import CED, Config
from yocoloop.train import SCREEN_SEED, optimizer_for, save_json, train_step

LENGTHS = (4, 8, 16, 32, 64, 128, 256, 512)
BATCH = 32
EVAL_BATCHES = 8
CHECK_EVERY = 25
MAX_STEPS = 600
THRESHOLD = 0.95
REQUIRED = 2
REVIEW_EVERY = 10


def training_length(stage, step):
    """One-based step within the stage. Cycle evenly through previously passed lengths."""
    if stage and step % REVIEW_EVERY == 0:
        return LENGTHS[(step // REVIEW_EVERY - 1) % stage]
    return LENGTHS[stage]


def short_cases(length):
    """All bit strings, with the same operation, query and answer IDs as make_batch."""
    if length not in (4, 8):
        raise ValueError("Exhaustive checks are only for lengths 4 and 8")
    bits = (torch.arange(1 << length)[:, None] >> torch.arange(length)) & 1
    query = torch.full((len(bits), 1), data.QUERY_FINAL)
    tokens = torch.cat([bits + data.OP_PARITY_OFFSET, query], dim=1)
    targets = data.STATE_PARITY_OFFSET + bits.sum(1) % 2
    return tokens, targets


@torch.inference_mode()
def score(model, length):
    """Use all short inputs or the original eight development batches at longer lengths."""
    model.eval()
    correct = Counter()
    votes = Counter()
    if length < model.cfg.chunk_size:
        # Operations and query share one partial chunk. No summary is readable.
        tokens, targets = short_cases(length)
        device = model.embedding.weight.device
        for x, y in zip(tokens.split(BATCH), targets.split(BATCH), strict=True):
            pred = model(x.to(device))[:, -1].argmax(-1).cpu()
            votes.update(pred.tolist())
            correct["normal"] += int((pred == y).sum())
    else:
        for i in range(EVAL_BATCHES):
            batch = data.make_batch("parity", BATCH, length, -(2 * i + 1), model.cfg.window)
            outputs = predictions(model, batch)
            votes.update(outputs["normal"].flatten().tolist())
            for key, pred in outputs.items():
                correct[key] += int((pred == batch.targets).sum())
    n = sum(votes.values())
    return {
        "length": length,
        "queries": n,
        "correct": dict(correct),
        "accuracy": correct["normal"] / n,
        "even": votes[data.STATE_PARITY_0],
        "odd": votes[data.STATE_PARITY_1],
    }


def run(model, optimizer, output):
    """One continuous run. Evaluate transfer before training at the next length."""
    output.mkdir(parents=True)
    device = model.embedding.weight.device
    cfg = asdict(model.cfg)
    save_json(
        output / "manifest.json",
        {
            "model": cfg,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seed": SCREEN_SEED,
            "split": "development",
            "lengths": LENGTHS,
            "batch_size": BATCH,
            "eval_batches_from_16": EVAL_BATCHES,
            "exhaustive": [4, 8],
            "check_every": CHECK_EVERY,
            "max_steps_per_stage": MAX_STEPS,
            "accuracy_strictly_above": THRESHOLD,
            "consecutive_checks": REQUIRED,
            "shorter_every": REVIEW_EVERY,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "torch": torch.__version__,
            "hardware": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device),
        },
    )
    summary = {"stages": []}
    total = 0
    start = time.monotonic()
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        for stage, length in enumerate(LENGTHS):
            streak = 0
            for step in range(1, MAX_STEPS + 1):
                model.train()
                size = training_length(stage, step)
                batch = data.make_batch(
                    "parity", BATCH, size, (total << 2) + SCREEN_SEED, model.cfg.window
                )
                loss, norm = train_step(model, optimizer, batch)
                total += 1
                record = {
                    "update": total,
                    "stage": length,
                    "step": step,
                    "length": size,
                    "loss": loss,
                    "grad_norm": norm,
                }
                if step % CHECK_EVERY == 0:
                    result = score(model, length)
                    record["eval"] = result
                    streak = streak + 1 if result["accuracy"] > THRESHOLD else 0
                    print(
                        f"T={length} update {step} accuracy={result['accuracy']:.2%} "
                        f"streak={streak}",
                        flush=True,
                    )
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if step % CHECK_EVERY == 0:
                    log.flush()
                if streak == REQUIRED:
                    break

            passed = streak == REQUIRED
            row = {"length": length, "steps": step, "passed": passed, "evaluation": result}
            if stage + 1 < len(LENGTHS):
                row["next_untrained"] = score(model, LENGTHS[stage + 1])
            torch.save({"config": cfg, "weights": model.state_dict()}, output / f"t{length}.pt")
            summary["stages"].append(row)
            print(row, flush=True)
            save_json(output / "summary.json", summary)
            if not passed:
                break

    summary["retention"] = [score(model, n) for n in LENGTHS[:stage]]
    summary["updates"] = total
    summary["elapsed_seconds"] = time.monotonic() - start
    save_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    torch.set_num_threads(4)
    torch.manual_seed(SCREEN_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CED(Config(data.VOCAB_SIZE, arm="F", chunk_size=16)).to(device)
    run(model, optimizer_for(model, 3e-4, 2e-4), args.output)
