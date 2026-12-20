import json

import pytest
import torch

from scripts import parity_curriculum as parity
from yocoloop import data
from yocoloop.model import CED, Config
from yocoloop.train import optimizer_for


@pytest.mark.parametrize("length", [4, 8])
def test_short_cases_and_unrestricted_predictions(length):
    tokens, targets = parity.short_cases(length)
    assert tokens.unique(dim=0).size(0) == 2**length
    assert (tokens[:, -1] == data.QUERY_FINAL).all()
    assert targets.unique(return_counts=True)[1].tolist() == [2 ** (length - 1)] * 2
    batch = data.make_batch("parity", 32, length, 7)
    oracle = {tuple(x): y for x, y in zip(tokens.tolist(), targets.tolist(), strict=True)}
    assert [oracle[tuple(x)] for x in batch.tokens.tolist()] == batch.targets[:, 0].tolist()

    model = CED(Config(data.VOCAB_SIZE, dim=16, heads=2, hidden=32))
    with torch.no_grad():
        model.readout[-1].weight.zero_()  # Always emits ID 0, outside the parity labels.
    result = parity.score(model, length)
    assert result["queries"] == 2**length
    assert result["correct"] == {"normal": 0}
    assert result["even"] == result["odd"] == 0


def test_curriculum_progression_and_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(parity, "CHECK_EVERY", 1)
    monkeypatch.setattr(parity, "MAX_STEPS", 4)
    monkeypatch.setattr(parity, "REVIEW_EVERY", 2)
    # The first 95% interrupts the streak. The next-length probe must not count.
    scores = iter([1, 0.95, 1, 1, 1, 1, 0, 0, 0, 0.5, 0.75])
    calls = []

    def score(model, length):
        model.eval()
        calls.append(length)
        return {"length": length, "accuracy": next(scores)}

    monkeypatch.setattr(parity, "score", score)
    model = CED(Config(data.VOCAB_SIZE, dim=16, heads=2, hidden=32))
    opt = optimizer_for(model, 3e-4, 2e-4)
    path = tmp_path / "test"
    result = parity.run(model, opt, path)
    assert calls == [4] * 4 + [8] * 5 + [16, 4]
    assert [r["passed"] for r in result["stages"]] == [True, False]
    assert result["retention"] == [{"length": 4, "accuracy": 0.75}]
    steps = [json.loads(x) for x in (path / "training.jsonl").read_text().splitlines()]
    assert [s["length"] for s in steps] == [4] * 4 + [8, 4, 8, 4]
    assert opt.state[model.embedding.weight]["step"].item() == 8
    assert (path / "t4.pt").exists() and (path / "t8.pt").exists()
    assert not (path / "t16.pt").exists()
