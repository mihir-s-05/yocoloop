"""Alignment, loss and full-run checks for the development-only parity probe."""

import json

import torch
from torch.nn import functional as F

from scripts import parity_intermediate as probe
from yocoloop import data
from yocoloop.model import CED, Config


def tiny(arm):
    return CED(Config(data.VOCAB_SIZE, arm, 16, dim=16, heads=2, hidden=32))


def test_running_targets_preserve_inputs_and_final_query():
    original = data.make_batch("parity", 3, 64, 3)
    tokens = original.tokens.clone()
    dense = probe.supervise(original)
    assert torch.equal(dense.tokens, tokens)
    assert original.targets.shape == (3, 1)
    assert torch.equal(dense.targets[:, -1:], original.targets)
    assert torch.equal(dense.times, torch.tensor([*range(1, 65), 64]).expand(3, -1))
    for ops, answers in zip(tokens.tolist(), dense.targets.tolist(), strict=True):
        parity = 0
        for i, op in enumerate(ops[:-1]):
            assert op in (data.OP_PARITY_0, data.OP_PARITY_1)
            parity ^= op - data.OP_PARITY_OFFSET
            assert answers[i] == data.STATE_PARITY_OFFSET + parity
        assert ops[-1] == data.QUERY_FINAL
        assert answers[-1] == answers[-2]


def test_intermediate_loss_and_causality():
    batch = data.make_batch("parity", 2, 64, 0)
    for arm in ("D", "F"):
        model = tiny(arm)
        alt = batch.tokens.clone()
        alt[:, 16] = data.OP_PARITY_0 + data.OP_PARITY_1 - alt[:, 16]
        with torch.no_grad():
            y = model(batch.tokens)
            torch.testing.assert_close(model(alt)[:, :16], y[:, :16], rtol=0, atol=0)
            running = F.cross_entropy(y[:, :-1].transpose(1, 2), batch.states[:, 1:])
            query = F.cross_entropy(y[:, -1], batch.targets[:, 0])
        opt = probe.optimizer_for(model, *probe.LRS)
        loss, _ = probe.train_step(model, opt, probe.supervise(batch))
        torch.testing.assert_close(torch.tensor(loss), (64 * running + query) / 65)
        if arm == "F":
            assert model.pooler.queries.grad.abs().sum() > 0


def test_paired_run_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "BATCH", 2)
    monkeypatch.setattr(probe, "EVAL_BATCHES", 1)
    monkeypatch.setattr(probe, "CHECK_EVERY", 3)

    # The reload path constructs Config from the saved fields.
    def config(vocab_size, arm, chunk_size, **kwargs):
        return Config(vocab_size, arm, chunk_size, dim=16, heads=2, hidden=32)

    monkeypatch.setattr(probe, "Config", config)
    out = tmp_path / "run"
    probe.run(out, updates=2)
    rows = [json.loads(row) for row in (out / "training.jsonl").read_text().splitlines()]
    assert [row["batch_seed"] for row in rows] == [0, 4]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["checkpoint_replay_verified"]
    assert summary["updates_per_arm"] == 2
    assert json.loads((out / "manifest.json").read_text())["updates"] == 2
    state = torch.load(out / "training_state.pt", map_location="cpu", weights_only=True)
    assert state["step"] == 2
    assert not (out / "training_state.tmp").exists()
    for arm in ("D", "F"):
        restored = tiny(arm)
        restored.load_state_dict(state["models"][arm])
        opt = probe.optimizer_for(restored, *probe.LRS)
        opt.load_state_dict(state["optimizers"][arm])
        assert opt.state[restored.embedding.weight]["step"].item() == 2
        assert opt.state[restored.embedding.weight]["exp_avg"].abs().sum() > 0
        final = torch.load(out / f"{arm}.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(restored.state_dict(), final["weights"], rtol=0, atol=0)
        scores = summary["scores"][arm]
        assert len(scores["correct_per_position"]) == 64
        assert len(scores["chunk_accuracy"]) == 4
        assert scores["sequences"] == 2
        assert ("masked_correct" in scores) == ("shuffled_correct" in scores) == (arm == "F")
