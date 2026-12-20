"""Focused correctness tests for suffix-only coda/readout scoring and train_step."""

import copy

import pytest
import torch
from torch.nn import functional as F

from yocoloop.data import VOCAB_SIZE, Batch, make_batch
from yocoloop.model import ARMS, CED, Config
from yocoloop.train import optimizer_for, train_step


def make_model(arm: str, chunk: int, *, window: int = 8, dtype: torch.dtype = torch.float64) -> CED:
    torch.manual_seed(42)
    model = CED(
        Config(VOCAB_SIZE, arm=arm, chunk_size=chunk, dim=16, heads=2, hidden=32, window=window)
    ).to(dtype)
    for layer in model.decoder:
        torch.nn.init.uniform_(layer.attention.beta, -0.3, 0.3)
    return model


def make_synthetic_batch(
    seq_len: int, num_queries: int, *, batch_size: int = 2, seed: int = 7
) -> Batch:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len), generator=gen, dtype=torch.long)
    targets = torch.randint(0, 120, (batch_size, num_queries), generator=gen, dtype=torch.long)
    times = torch.ones((batch_size, num_queries), dtype=torch.long)
    states = torch.zeros((batch_size, seq_len - num_queries + 1), dtype=torch.long)
    return Batch(tokens=tokens, targets=targets, times=times, states=states)


def full_scoring_train_step(
    model: CED, opt: torch.optim.Optimizer, batch: Batch
) -> tuple[float, float]:
    """Reference training step scoring every position before slicing the tail."""
    device = model.embedding.weight.device
    opt.zero_grad(set_to_none=True)
    target = batch.targets.to(device)
    logits = model(batch.tokens.to(device))[:, -target.size(1) :]
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.item(), norm.item()


def summary_param_names(model: CED) -> set[str]:
    return {
        name
        for name, _ in model.named_parameters()
        if name.startswith(("pooler.", "summary_kv.")) or name == "decoys"
    }


def assert_score_last_matches_full(
    model: CED, batch: Batch, *, expects_summary: bool, tol: float
) -> None:
    num_queries = batch.targets.size(1)

    model.zero_grad(set_to_none=True)
    ref_logits = model(batch.tokens)[:, -num_queries:]
    ref_loss = F.cross_entropy(ref_logits.flatten(0, 1), batch.targets.flatten())
    ref_loss.backward()
    ref_grads = {k: None if p.grad is None else p.grad.clone() for k, p in model.named_parameters()}

    model.zero_grad(set_to_none=True)
    cand_logits = model(batch.tokens, score_last=num_queries)
    cand_loss = F.cross_entropy(cand_logits.flatten(0, 1), batch.targets.flatten())
    cand_loss.backward()
    cand_grads = {
        k: None if p.grad is None else p.grad.clone() for k, p in model.named_parameters()
    }

    assert cand_logits.shape == ref_logits.shape
    torch.testing.assert_close(cand_logits, ref_logits, atol=tol, rtol=tol)
    torch.testing.assert_close(cand_loss, ref_loss, atol=tol, rtol=tol)

    for name, ref_g in ref_grads.items():
        cand_g = cand_grads[name]
        assert (cand_g is None) == (ref_g is None), f"None-grad mismatch on {name}"
        if ref_g is not None:
            torch.testing.assert_close(cand_g, ref_g, atol=tol, rtol=tol, msg=name)

    s_params = summary_param_names(model)
    if model.cfg.arm == "D":
        assert not s_params
    elif expects_summary:
        assert all(cand_grads[k] is not None for k in s_params)
        assert sum(cand_grads[k].abs().sum().item() for k in s_params) > 0
    else:
        assert all(cand_grads[k] is None for k in s_params)


LENGTH_CASES = [
    # (label, chunk, seq_len, num_queries, expects_readable_summary)
    ("t4_before_summary", 16, 5, 1, False),
    ("t8_before_summary", 16, 9, 1, False),
    ("op_aligned_1q_c16", 16, 17, 1, True),
    ("op_aligned_3q_c16", 16, 19, 3, True),
    ("op_aligned_1q_c4", 4, 17, 1, True),
    ("op_aligned_3q_c4", 4, 19, 3, True),
    ("partial_chunk_1q", 16, 21, 1, True),
    ("partial_chunk_3q", 16, 23, 3, True),
    ("seq_aligned_1q_no_summary_c16", 16, 16, 1, False),
    ("seq_aligned_3q_c16", 16, 32, 3, True),
    ("seq_aligned_1q_c4", 4, 12, 1, True),
    ("seq_aligned_3q_c4", 4, 12, 3, True),
    ("cross_chunk_boundary_3q", 16, 17, 3, True),
]


@pytest.mark.parametrize("case", LENGTH_CASES, ids=lambda c: c[0])
def test_score_last_logits_loss_and_grads_across_lengths_fp64(case):
    _, chunk, seq_len, num_queries, expects_summary = case
    model = make_model("F", chunk, dtype=torch.float64)
    batch = make_synthetic_batch(seq_len, num_queries)
    assert_score_last_matches_full(model, batch, expects_summary=expects_summary, tol=1e-11)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize(
    "label,chunk,seq_len,num_queries,expects_summary",
    [
        ("before_summary_t4", 16, 5, 1, False),
        ("partial_3q_c4", 4, 11, 3, True),
        ("seq_aligned_1q_c4", 4, 12, 1, True),
    ],
)
def test_score_last_all_arms_fp64(arm, label, chunk, seq_len, num_queries, expects_summary):
    model = make_model(arm, chunk, dtype=torch.float64)
    batch = make_synthetic_batch(seq_len, num_queries, seed=19)
    assert_score_last_matches_full(model, batch, expects_summary=expects_summary, tol=1e-11)


@pytest.mark.parametrize(
    "arm,chunk,seq_len,num_queries,expects_summary",
    [
        ("D", 16, 19, 3, False),
        ("E", 16, 19, 3, True),
        ("F", 16, 5, 1, False),
        ("F", 16, 19, 3, True),
        ("G", 16, 19, 3, True),
        ("I", 16, 19, 3, True),
    ],
)
def test_score_last_fp32_parity(arm, chunk, seq_len, num_queries, expects_summary):
    model = make_model(arm, chunk, dtype=torch.float32)
    batch = make_synthetic_batch(seq_len, num_queries, seed=23)
    assert_score_last_matches_full(model, batch, expects_summary=expects_summary, tol=1e-5)


@pytest.mark.parametrize("arm", ["D", "G", "I"])
@pytest.mark.parametrize("window,chunk,total", [(1, 4, 19), (3, 4, 25), (6, 16, 67)])
def test_local_prefix_keeps_all_query_gradients(arm, window, chunk, total):
    # Include a suffix spanning two chunks, and a span wider than four windows.
    model = make_model(arm, chunk, window=window)
    assert_score_last_matches_full(
        model, make_synthetic_batch(total, 3), expects_summary=arm != "D", tol=1e-11
    )


@pytest.mark.parametrize("arm", ARMS)
def test_only_omit_prefix_work_without_a_feedback_path(arm):
    model = make_model(arm, 4, window=3)
    visits = []
    handle = model.decoder[0].query.register_forward_pre_hook(
        lambda module, args: visits.append(args[0].size(1))
    )
    tokens = make_synthetic_batch(23, 3).tokens
    with torch.no_grad():
        model(tokens, score_last=3)
    handle.remove()
    # For W=3 each of four layers extends the local dependency by two tokens.
    prefix = [4] * (2 if arm in ("D", "G", "I") else 5 * 3)
    assert visits == prefix + [3] * 3


@pytest.mark.parametrize("arm", ["D", "G", "I"])
def test_prefix_uses_only_layers_in_reach_of_queries(arm):
    model = make_model(arm, 4, window=8)
    batch = make_synthetic_batch(35, 3)
    queries, writes = [], []
    for i, layer in enumerate(model.decoder):
        layer.query.register_forward_pre_hook(lambda m, args, i=i: queries.append(i))
        layer.local_kv.register_forward_pre_hook(lambda m, args, i=i: writes.append(i))
    with torch.no_grad():
        actual = model(batch.tokens, score_last=3)
        # Each shallower layer reads two more prefix chunks. The last
        # necessary publication for each span needs no query or FFN.
        assert [queries.count(i) for i in range(4)] == [9, 7, 5, 3]
        assert [writes.count(i) for i in range(4)] == [8, 7, 5, 3]
        torch.testing.assert_close(actual, model(batch.tokens)[:, -3:], atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("window,origin", [(8, 0), (5, 2)])
def test_flat_training_checkpoints_keep_all_cross_chunk_gradients(arm, window, origin):
    model = make_model(arm, 4, window=window)
    tokens = make_synthetic_batch(35, 3).tokens
    y = model(tokens, chunk_origin=origin, checkpoint_chunks=False)[:, -3:]
    y.square().mean().backward()
    grads = {k: p.grad for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    actual = model(tokens, score_last=3, chunk_origin=origin, checkpoint_chunks="reentrant")
    actual.square().mean().backward()
    torch.testing.assert_close(actual, y, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        {k: p.grad for k, p in model.named_parameters()}, grads, atol=1e-11, rtol=1e-11
    )


TRAIN_SCENARIOS = [
    ("D_history_t16_c4_fp64", "D", "history", 16, 4, torch.float64, 1e-11),
    ("E_history_t16_c4_fp64", "E", "history", 16, 4, torch.float64, 1e-11),
    ("F_history_t16_c4_fp64", "F", "history", 16, 4, torch.float64, 1e-11),
    ("G_history_t16_c4_fp64", "G", "history", 16, 4, torch.float64, 1e-11),
    ("I_history_t16_c4_fp64", "I", "history", 16, 4, torch.float64, 1e-11),
    ("F_parity_t4_before_summary_fp64", "F", "parity", 4, 16, torch.float64, 1e-11),
    ("F_parity_t8_before_summary_fp64", "F", "parity", 8, 16, torch.float64, 1e-11),
    ("F_parity_t20_partial_fp64", "F", "parity", 20, 16, torch.float64, 1e-11),
    ("F_seq_aligned_1q_c16_fp64", "F", None, (16, 1), 16, torch.float64, 1e-11),
    ("F_seq_aligned_3q_c4_fp64", "F", None, (12, 3), 4, torch.float64, 1e-11),
    ("F_parity_t16_c16_fp32", "F", "parity", 16, 16, torch.float32, 1e-5),
    ("F_history_t16_c16_fp32", "F", "history", 16, 16, torch.float32, 1e-5),
]


@pytest.mark.parametrize("scenario", TRAIN_SCENARIOS, ids=lambda s: s[0])
def test_train_step_matches_full_scoring_reference(scenario):
    _, arm, task, spec, chunk, dtype, tol = scenario
    ref_model = make_model(arm, chunk, dtype=dtype)
    cand_model = copy.deepcopy(ref_model)
    ref_opt = optimizer_for(ref_model, 3e-4, 2e-4)
    cand_opt = optimizer_for(cand_model, 3e-4, 2e-4)

    for step in range(2):
        if task is None:
            seq_len, num_queries = spec
            batch = make_synthetic_batch(seq_len, num_queries, seed=100 + step)
        else:
            batch = make_batch(task, 2, spec, seed=100 + step, window=8)
        ref_loss, ref_norm = full_scoring_train_step(ref_model, ref_opt, batch)
        cand_loss, cand_norm = train_step(cand_model, cand_opt, batch)
        assert cand_loss == pytest.approx(ref_loss, rel=tol, abs=tol)
        assert cand_norm == pytest.approx(ref_norm, rel=tol, abs=tol)

    for (name, p_ref), (_, p_cand) in zip(
        ref_model.named_parameters(), cand_model.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p_cand, p_ref, atol=tol, rtol=tol, msg=name)
        in_ref = p_ref in ref_opt.state
        in_cand = p_cand in cand_opt.state
        assert in_cand == in_ref, f"optimizer state presence mismatch on {name}"
        if in_ref:
            for key, ref_val in ref_opt.state[p_ref].items():
                torch.testing.assert_close(
                    cand_opt.state[p_cand][key],
                    ref_val,
                    atol=tol,
                    rtol=tol,
                    msg=f"{name}.{key}",
                )


def test_coda_and_readout_only_process_supervised_tail():
    model = make_model("F", 16, dtype=torch.float32)
    seen_coda: list[int] = []
    seen_readout: list[int] = []
    h1 = model.coda.register_forward_pre_hook(lambda m, args: seen_coda.append(args[0].size(1)))
    h2 = model.readout.register_forward_pre_hook(
        lambda m, args: seen_readout.append(args[0].size(1))
    )
    try:
        for seq_len, num_queries in [(5, 1), (9, 1), (17, 1), (19, 3), (32, 3)]:
            tokens = make_synthetic_batch(seq_len, num_queries).tokens
            seen_coda.clear()
            seen_readout.clear()
            out_tail = model(tokens, score_last=num_queries)
            assert out_tail.shape == (2, num_queries, VOCAB_SIZE)
            assert seen_coda == [num_queries]
            assert seen_readout == [num_queries]

            # Default full-forward path must remain unchanged.
            seen_coda.clear()
            seen_readout.clear()
            out_full = model(tokens)
            assert out_full.shape == (2, seq_len, VOCAB_SIZE)
            assert seen_coda == [seq_len]
            assert seen_readout == [seq_len]
    finally:
        h1.remove()
        h2.remove()


def test_score_last_modes_replay_and_validation():
    model = make_model("I", 4, dtype=torch.float64)
    tokens = make_synthetic_batch(11, 3).tokens

    # tokenwise, chunk_origin, checkpoint_chunks=False, and score_last == length all match.
    ref = model(tokens)
    torch.testing.assert_close(model(tokens, score_last=11), ref, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        model(tokens, tokenwise=True, score_last=3), ref[:, -3:], atol=1e-11, rtol=1e-11
    )
    torch.testing.assert_close(
        model(tokens, checkpoint_chunks=False, score_last=3), ref[:, -3:], atol=1e-11, rtol=1e-11
    )
    ref_origin = model(tokens, chunk_origin=2)
    torch.testing.assert_close(
        model(tokens, chunk_origin=2, score_last=3), ref_origin[:, -3:], atol=1e-11, rtol=1e-11
    )

    # Query replay remains exact with single-slice precomputed history on I/G.
    for arm in ("G", "I"):
        m = make_model(arm, 4, dtype=torch.float64).eval()
        with torch.inference_mode():
            ctx = m(tokens, capture_queries=True)
            torch.testing.assert_close(m.replay(ctx), m(tokens)[:, -3:], atol=1e-11, rtol=1e-11)

    for bad in (0, -1, 12, True, 1.5):
        with pytest.raises(ValueError):
            model(tokens, score_last=bad)
    with pytest.raises(ValueError):
        model(tokens, capture_queries=True, score_last=3)
