"""Check the calibration schedule without allocating or timing a GPU."""

import json
from io import StringIO
from types import SimpleNamespace

import pytest
import torch

from scripts import calibrate_phase0a as calibration


def test_reject_wrong_device(monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="Tesla T4")
    )
    with pytest.raises(RuntimeError, match="Expected G4"):
        calibration.run(StringIO(), "G4")


@pytest.mark.parametrize(
    "target,device,batches",
    [
        ("T4", "Tesla T4", [2, 8, 16, 32]),
        ("G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition", [32, 64, 128, 192, 256]),
    ],
)
def test_common_batch_requires_both_chunks_and_memory_headroom(
    monkeypatch, target, device, batches
):
    gpu = SimpleNamespace(name=device, total_memory=100)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: gpu)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(calibration.gc, "collect", lambda: None)
    monkeypatch.setattr(calibration, "cuda_check", dict)

    def trial(c, b, task, length, arm):
        assert arm == "F"
        if c == 4 and b == batches[-1]:
            raise torch.cuda.OutOfMemoryError()
        return {"median_s": 1, "peak_reserved_bytes": 86 if c == 16 and b == batches[-2] else 85}

    monkeypatch.setattr(calibration, "measure", trial)
    log = StringIO()
    calibration.run(log, target)
    events = [json.loads(line) for line in log.getvalue().splitlines()]
    assert events[0]["batches"] == batches
    assert events[1]["event"] == "cuda_check"
    assert [(r["chunk"], r["batch"]) for r in events if r.get("task") == "history"] == [
        (c, b) for c in (16, 4) for b in batches
    ]
    assert [r["batch"] for r in events if r["event"] == "oom"] == [batches[-1]]
    assert [r["batch"] for r in events if r["event"] == "selected"] == [batches[-3]]
    assert [(r["chunk"], r["length"], r["batch"]) for r in events if r.get("task") == "swaps"] == [
        (c, t, batches[-3]) for c in (16, 4) for t in (64, 256, 512)
    ]
    assert events[-1]["event"] == "complete"
