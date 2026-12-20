import json
from collections import Counter

import pytest
import torch

from yocoloop import train
from yocoloop.data import VOCAB_SIZE, make_batch, make_pairs
from yocoloop.diagnostics import (
    pair_predictions,
    predictions,
    record_offsets,
    record_pairs,
    slot_mask,
    transplant,
)
from yocoloop.model import ARMS, CED, Config
from yocoloop.train import evaluate, optimizer_for, train_step


def small_model(arm, chunk):
    torch.manual_seed(123)
    return CED(Config(VOCAB_SIZE, arm, chunk, dim=16, heads=2, hidden=32, window=8))


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("chunk", [4, 16])
def test_training_and_replay(arm, chunk):
    model = small_model(arm, chunk)
    opt = optimizer_for(model, 3e-4, 2e-4)
    assert len({g["lr"] for g in opt.param_groups}) == 2
    task = "parity" if chunk == 4 else "reset"
    batch = make_batch(task, 2, 16, 17, 8)
    before = model.embedding.weight.detach().clone()
    loss, norm = train_step(model, opt, batch)
    assert 0 < loss < float("inf") and 0 < norm < float("inf")
    assert not torch.equal(before, model.embedding.weight)
    model.eval()
    with torch.inference_mode():
        ctx = model(batch.tokens, capture_queries=True)
        original = model(batch.tokens)[:, -batch.targets.size(1) :]
        torch.testing.assert_close(model.replay(ctx), original, rtol=1e-5, atol=1e-5)
        pred = predictions(model, batch)
        assert torch.equal(pred["normal"], original.argmax(-1))
        assert set(pred) == ({"normal"} if arm == "D" else {"normal", "masked", "shuffled"})


@pytest.mark.parametrize("queries", [1, 3])
@torch.inference_mode()
def test_replay_intervenes_before_first_query_read(monkeypatch, queries):
    model = small_model("F", 4).double().eval()
    batch = make_batch("history", 2, 32, 17, window=8)
    tokens = batch.tokens[:, : 32 + queries]
    ctx = model(tokens, capture_queries=True)
    removed = torch.zeros(len(tokens), ctx.summaries.size(2), dtype=torch.bool)
    masked = model.replay(ctx, removed)
    donor = ctx.summaries.roll(1, dims=0)
    swapped = model.replay(ctx._replace(summaries=donor))

    # Reference: run the whole sequence and change only the memory presented
    # to the last block, before any query can publish its own local keys.
    decode = model._decode

    def intervene(h, global_kv, history, local, rotary):
        if global_kv.size(2) == tokens.size(1):
            history = replacement
        return decode(h, global_kv, history, local, rotary)

    monkeypatch.setattr(model, "_decode", intervene)
    replacement = ()
    torch.testing.assert_close(masked, model(tokens)[:, -queries:], rtol=1e-11, atol=1e-11)
    replacement = (donor,)
    torch.testing.assert_close(swapped, model(tokens)[:, -queries:], rtol=1e-11, atol=1e-11)
    assert all(kv.size(2) == model.cfg.window for kv in ctx.local)


@torch.inference_mode()
def test_memory_surgery_is_confined_to_selected_slots():
    model = small_model("F", 4).eval()
    pairs = make_pairs("history", 4, 32, 14, 4, window=8)
    a = model(pairs.a.tokens, capture_queries=True)
    b = model(pairs.b.tokens, capture_queries=True)
    saved = a.summaries.clone()
    selected = slot_mask(a, pairs.checkpoint, 2)
    full = transplant(a, b, selected)
    values = transplant(a, b, selected, values_only=True)
    assert torch.equal(values.summaries.chunk(2, -1)[0], a.summaries.chunk(2, -1)[0])
    assert torch.equal(values.summaries.chunk(2, -1)[1], full.summaries.chunk(2, -1)[1])
    for i, k in enumerate(pairs.checkpoint):
        start = 2 * (int(k) - 1)
        assert selected[i].nonzero().flatten().tolist() == [start, start + 1]
        for mask, src in ((selected[i], b), (~selected[i], a)):
            assert torch.equal(full.summaries[i, :, mask], src.summaries[i, :, mask])
    for changed in (full, values):
        assert changed.encoded is a.encoded
        assert changed.global_kv is a.global_kv
        assert changed.local is a.local
        assert not torch.equal(model.replay(changed), model.replay(a))
    assert torch.equal(saved, a.summaries)
    with pytest.raises(ValueError):
        slot_mask(a, torch.zeros(4, dtype=torch.long), 2)


def test_hybrid_counts_exclude_initially_wrong_predictions():
    pairs = make_pairs("reset", 4, 32, 45, 4, 8)
    normal = pairs.a.targets.flatten().clone()
    normal[0] = pairs.hybrid[0]
    counts = Counter()
    record_pairs(counts, pairs, {"normal": normal, "swap_target": pairs.hybrid}, 4)
    assert counts["qualified"] == 4
    assert counts["boundary/examples"] == 1
    assert counts["interior/examples"] == 3
    assert sum(counts[f"{g}/swap_target/correct_to_hybrid"] for g in ("boundary", "interior")) == 3
    assert sum(counts[f"{g}/swap_target/hybrid_hits"] for g in ("boundary", "interior")) == 4


def test_offset_and_nearest_counts():
    counts = Counter()
    record_offsets(
        counts,
        torch.tensor([[2, 4, 7, 10]]),
        torch.tensor([[True, True, False, True]]),
        chunk_size=4,
        length=12,
    )
    assert counts["offset/2/queries"] == 2
    assert counts["offset/2/correct"] == 2
    assert counts["nearest/2/queries"] == 1
    assert counts["nearest/1/queries"] == 1
    assert counts["nearest/1/correct"] == 0


def test_evaluation_is_repeatable_and_preserves_parameters():
    model = small_model("F", 4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = evaluate(model, "reset", 32, 2, 1, final=False)
    assert result == evaluate(model, "reset", 32, 2, 1, final=False)
    assert result["queries"] == 6
    assert result["pairs"]["qualified"] == 2
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
    assert result["offsets"] != evaluate(model, "reset", 32, 2, 1, final=True)["offsets"]


def test_latest_cannot_swap_old_history():
    model = small_model("E", 4).eval()
    with pytest.raises(ValueError, match="historical"):
        pair_predictions(model, make_pairs("reset", 2, 32, 6, 4, 8))


@pytest.mark.parametrize("final", [False, True])
def test_runner_outputs_and_seed_selection(tmp_path, monkeypatch, final):
    # Exercise the real runner with a reduced numerical fixture, never a new experiment arm.
    monkeypatch.setattr(train, "lengths", lambda task: (32,))
    monkeypatch.setattr(train, "Config", lambda vocab, arm, chunk: small_model(arm, chunk).cfg)
    path = tmp_path / "run"
    args = [
        "--output",
        str(path),
        "--steps",
        "1",
        "--threads",
        "1",
        "--tasks",
        "swaps",
        "--device",
        "cpu",
        "--chunks",
        "16",
    ]
    if final:
        protocol = tmp_path / "protocol.json"
        protocol.write_text('{"test": true}')
        args += ["--final", str(protocol)]
    train.main(args)
    manifest = json.loads((path / "manifest.json").read_text())
    expected = [1, 2, 3] if final else [0]
    assert manifest["seeds"] == expected
    assert manifest["split"] == ("held-out" if final else "development")
    summary = json.loads((path / "summary.json").read_text())
    assert list(summary["swaps/32/c16/F/normal"]["per_seed"]) == list(map(str, expected))
    for seed in expected:
        run = path / f"swaps-F-c16-s{seed}"
        saved = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
        CED(Config(**saved["config"])).load_state_dict(saved["weights"])
        assert json.loads((run / "metrics.json").read_text())["tokens"] == 66
    with pytest.raises(SystemExit):
        train.main(args)
