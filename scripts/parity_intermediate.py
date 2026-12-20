"""Measure running parity and final answers on the CPU development split."""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch

from yocoloop import data
from yocoloop.diagnostics import predictions
from yocoloop.model import CED, Config
from yocoloop.train import SCREEN_SEED, optimizer_for, save_json, train_step

LENGTH, CHUNK, BATCH = 64, 16, 32
UPDATES, CHECK_EVERY, EVAL_BATCHES = 300, 50, 8
LRS = (3e-4, 2e-4)


def supervise(batch: data.Batch) -> data.Batch:
    """Score the state after each operation and keep the original final query."""
    running = batch.states[:, 1:]
    times = torch.arange(1, running.size(1) + 1).expand_as(running)
    return replace(
        batch,
        targets=torch.cat([running, batch.targets], dim=1),
        times=torch.cat([times, batch.times], dim=1),
    )


def paired_models():
    models = {}
    for arm in ("D", "F"):
        torch.manual_seed(SCREEN_SEED)
        models[arm] = CED(Config(data.VOCAB_SIZE, arm, CHUNK)).cpu()
    shared = models["F"].state_dict()
    for name, param in models["D"].state_dict().items():
        if not torch.equal(param, shared[name]):
            raise RuntimeError(f"Different initial weights for {name}")
    return models


@torch.inference_mode()
def score(model, batches, *, interventions=False):
    """Keep operation accuracy, exact traces, and query readout separate."""
    model.eval()
    correct = []
    counts = Counter()
    for batch in batches:
        pred = model(batch.tokens).argmax(-1)
        correct.append(pred[:, :-1] == batch.states[:, 1:])
        query = pred[:, -1:]
        counts["query_correct"] += int((query == batch.targets).sum())
        counts["query_even"] += int((query == data.STATE_PARITY_0).sum())
        counts["query_odd"] += int((query == data.STATE_PARITY_1).sum())
        if interventions and model.cfg.arm == "F":
            replay = predictions(model, batch)
            if not torch.equal(query, replay["normal"]):
                raise RuntimeError("Normal query replay does not match full forward")
            for key in ("masked", "shuffled"):
                counts[key + "_correct"] += int((replay[key] == batch.targets).sum())
                counts[key + "_changed"] += int((replay[key] != query).sum())
    hits = torch.cat(correct)
    return {
        "sequences": len(hits),
        "running_accuracy": hits.double().mean().item(),
        "exact_traces": int(hits.all(dim=1).sum()),
        "correct_per_position": hits.sum(0).tolist(),
        "chunk_accuracy": hits.double().view(len(hits), -1, CHUNK).mean((0, 2)).tolist(),
        **counts,
    }


def save_training_state(output, step, models, opts):
    """Keep one complete paired checkpoint, replacing it only after a successful save."""
    tmp = output / "training_state.tmp"
    torch.save(
        {
            "step": step,
            "rng_state": torch.get_rng_state(),
            "models": {arm: model.state_dict() for arm, model in models.items()},
            "optimizers": {arm: opt.state_dict() for arm, opt in opts.items()},
        },
        tmp,
    )
    tmp.replace(output / "training_state.pt")


def run(output, *, updates=None):
    updates = UPDATES if updates is None else updates
    if updates < 1:
        raise ValueError("Expected a positive update count")
    output.mkdir(parents=True)
    models = paired_models()
    opts = {arm: optimizer_for(model, *LRS) for arm, model in models.items()}
    dev = [data.make_batch("parity", BATCH, LENGTH, -(2 * i + 1)) for i in range(EVAL_BATCHES)]
    settings = {
        "split": "development",
        "device": "cpu",
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "seed": SCREEN_SEED,
        "length": LENGTH,
        "batch": BATCH,
        "updates": updates,
        "learning_rates": LRS,
        "objective": "Mean full-vocabulary CE across all 64 operation states and the final query",
        "models": {a: asdict(m.cfg) for a, m in models.items()},
        "parameters": {a: sum(p.numel() for p in m.parameters()) for a, m in models.items()},
        "identical_shared_weights": True,
        "evaluation_batches": len(dev),
        "check_every": CHECK_EVERY,
        "evaluation_even": sum(int((b.targets == data.STATE_PARITY_0).sum()) for b in dev),
    }
    save_json(output / "manifest.json", settings)
    print(settings, flush=True)
    start = time.monotonic()
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, updates + 1):
            seed = ((step - 1) << 2) + SCREEN_SEED
            batch = supervise(data.make_batch("parity", BATCH, LENGTH, seed))
            record = {"step": step, "batch_seed": seed}
            for arm, model in models.items():
                model.train()
                loss, norm = train_step(model, opts[arm], batch)
                record[arm] = {"loss": loss, "grad_norm": norm}
                if step % CHECK_EVERY == 0 or step == updates:
                    record[arm]["eval"] = score(model, dev, interventions=step == updates)
            record["elapsed_s"] = time.monotonic() - start
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if step % 100 == 0 or step == updates:
                save_training_state(output, step, models, opts)
            if step == 1 or "eval" in record["D"]:
                print(record, flush=True)

    scores = {}
    for arm, model in models.items():
        path = output / f"{arm}.pt"
        torch.save({"config": asdict(model.cfg), "weights": model.state_dict()}, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restored = CED(Config(**saved["config"]))
        restored.load_state_dict(saved["weights"])
        scores[arm] = score(restored, dev, interventions=True)
        if scores[arm] != record[arm]["eval"]:
            raise RuntimeError(f"Checkpoint verification failed for {arm}")
    save_json(
        output / "summary.json",
        {
            "checkpoint_replay_verified": True,
            "updates_per_arm": updates,
            "elapsed_s": time.monotonic() - start,
            "scores": scores,
        },
    )
    print("Both checkpoints verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=UPDATES, help="Paired updates per model")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    torch.set_num_threads(4)
    run(args.output, updates=args.updates)
