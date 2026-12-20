"""Deterministic tests for synthetic sequences and paired interventions."""

from __future__ import annotations

import itertools
import random

import pytest
import torch

from yocoloop import data as data_mod
from yocoloop.data import (
    MAX_QUERY_TIME,
    NUM_S5_STATES,
    OP_PARITY_0,
    OP_PARITY_1,
    OP_S5_IDENTITY,
    OP_S5_OFFSET,
    OP_S5_RESET,
    OP_S5_SWAP_OFFSET,
    QUERY_FINAL,
    QUERY_TIME_OFFSET,
    S5_SWAPS,
    STATE_PARITY_0,
    STATE_PARITY_1,
    STATE_S5_OFFSET,
    TASKS,
    VOCAB_SIZE,
    Batch,
    Pairs,
    _compensating_tail,
    apply_s5_op,
    decode_query_time,
    decode_token,
    encode_query_time,
    make_batch,
    make_pairs,
)

# Completely independent S5 permutation tables built from scratch for oracle tests.
_ORACLE_PERMS = list(itertools.permutations(range(5)))
_ORACLE_PERM_TO_ID = {perm: idx + STATE_S5_OFFSET for idx, perm in enumerate(_ORACLE_PERMS)}
_ORACLE_SWAPS = [(i, j) for i in range(5) for j in range(i + 1, 5)]


def _oracle_step_s5(perm: list[int], op_token: int) -> list[int]:
    """Independent pure-Python S5 transition oracle (does not use data_mod tables)."""
    if op_token == OP_S5_IDENTITY:
        return list(perm)
    if op_token == OP_S5_RESET:
        return [0, 1, 2, 3, 4]
    swap_idx = op_token - OP_S5_SWAP_OFFSET
    assert 0 <= swap_idx < len(_ORACLE_SWAPS), f"Unexpected S5 op token: {op_token}"
    i, j = _ORACLE_SWAPS[swap_idx]
    nxt = list(perm)
    nxt[i], nxt[j] = nxt[j], nxt[i]
    return nxt


def _oracle_trace_s5(op_tokens: list[int]) -> list[int]:
    perm = [0, 1, 2, 3, 4]
    trace = [_ORACLE_PERM_TO_ID[tuple(perm)]]
    for tok in op_tokens:
        perm = _oracle_step_s5(perm, tok)
        trace.append(_ORACLE_PERM_TO_ID[tuple(perm)])
    return trace


def _oracle_trace_parity(op_tokens: list[int]) -> list[int]:
    parity = 0
    trace = [STATE_PARITY_0]
    for tok in op_tokens:
        if tok == OP_PARITY_0:
            pass
        elif tok == OP_PARITY_1:
            parity ^= 1
        else:
            raise AssertionError(f"Unexpected parity op token: {tok}")
        trace.append(STATE_PARITY_0 + parity)
    return trace


def _oracle_hybrid_s5(b_ckpt_state_id: int, a_suffix_op_tokens: list[int]) -> int:
    """Independent oracle for s_hybrid from B's checkpoint and A's suffix ops."""
    perm = list(_ORACLE_PERMS[b_ckpt_state_id - STATE_S5_OFFSET])
    for tok in a_suffix_op_tokens:
        perm = _oracle_step_s5(perm, tok)
    return _ORACLE_PERM_TO_ID[tuple(perm)]


def test_constants_and_vocab_decoding() -> None:
    assert TASKS == ("parity", "swaps", "history", "reset")
    assert VOCAB_SIZE == QUERY_TIME_OFFSET + MAX_QUERY_TIME

    decoded = [decode_token(i) for i in range(VOCAB_SIZE)]
    assert len(set(decoded)) == VOCAB_SIZE

    for t in (1, 2, 32, 512, MAX_QUERY_TIME):
        tok = encode_query_time(t)
        assert QUERY_TIME_OFFSET <= tok < VOCAB_SIZE
        assert decode_query_time(tok) == t

    with pytest.raises(ValueError):
        decode_token(-1)
    with pytest.raises(ValueError):
        decode_token(VOCAB_SIZE)
    with pytest.raises(ValueError):
        encode_query_time(0)
    with pytest.raises(ValueError):
        encode_query_time(MAX_QUERY_TIME + 1)
    with pytest.raises(ValueError):
        decode_query_time(QUERY_FINAL)


def test_apply_s5_op_matches_oracle() -> None:
    all_ops = (
        [OP_S5_IDENTITY] + [OP_S5_SWAP_OFFSET + i for i in range(len(S5_SWAPS))] + [OP_S5_RESET]
    )
    for state_id in range(STATE_S5_OFFSET, STATE_S5_OFFSET + NUM_S5_STATES):
        perm = list(_ORACLE_PERMS[state_id - STATE_S5_OFFSET])
        for op_tok in all_ops:
            expected = _ORACLE_PERM_TO_ID[tuple(_oracle_step_s5(perm, op_tok))]
            assert apply_s5_op(state_id, op_tok) == expected


@pytest.mark.parametrize(
    ("length", "window"),
    [(32, 8), (512, 64)],
)
@pytest.mark.parametrize("task", TASKS)
def test_make_batch_shapes_oracle_and_no_answer_leak(
    task: str,
    length: int,
    window: int,
) -> None:
    batch_size = 6
    batch = make_batch(task, batch_size=batch_size, length=length, seed=123, window=window)
    assert isinstance(batch, Batch)

    expected_q = 1 if task in ("parity", "swaps") else 3
    assert batch.tokens.shape == (batch_size, length + expected_q)
    assert batch.targets.shape == (batch_size, expected_q)
    assert batch.times.shape == (batch_size, expected_q)
    assert batch.states.shape == (batch_size, length + 1)

    for tensor in (batch.tokens, batch.targets, batch.times, batch.states):
        assert tensor.dtype == torch.long
        assert tensor.device.type == "cpu"

    assert int(batch.tokens.min()) >= 0
    assert int(batch.tokens.max()) < VOCAB_SIZE
    assert int(batch.targets.min()) >= 0
    assert int(batch.targets.max()) < VOCAB_SIZE
    assert int(batch.states.min()) >= 0
    assert int(batch.states.max()) < VOCAB_SIZE

    # Ground-truth targets match states indexed by 1-based times.
    assert torch.equal(batch.targets, batch.states.gather(1, batch.times))

    # No state answer token ID may ever appear in input tokens.
    state_ids_set = set(range(STATE_S5_OFFSET, STATE_PARITY_1 + 1))
    input_ids_set = set(batch.tokens.reshape(-1).tolist())
    assert input_ids_set.isdisjoint(state_ids_set)

    ops = batch.tokens[:, :length]
    queries = batch.tokens[:, length:]

    if task == "parity":
        assert set(ops.reshape(-1).tolist()).issubset({OP_PARITY_0, OP_PARITY_1})
        assert torch.all(queries == QUERY_FINAL)
        assert torch.all(batch.times == length)
        assert set(batch.states.reshape(-1).tolist()).issubset({STATE_PARITY_0, STATE_PARITY_1})
        for row in range(batch_size):
            expected_trace = _oracle_trace_parity(ops[row].tolist())
            assert batch.states[row].tolist() == expected_trace
    else:
        allowed_ops = set(range(OP_S5_OFFSET, OP_S5_RESET + (1 if task == "reset" else 0)))
        assert set(ops.reshape(-1).tolist()).issubset(allowed_ops)
        assert int(batch.states.min()) >= STATE_S5_OFFSET
        assert int(batch.states.max()) < STATE_S5_OFFSET + NUM_S5_STATES
        if task == "swaps":
            assert torch.all(queries == QUERY_FINAL)
            assert torch.all(batch.times == length)
        else:
            max_t = length - window
            assert int(batch.times.min()) >= 1
            assert int(batch.times.max()) <= max_t
            for row in range(batch_size):
                row_times = batch.times[row].tolist()
                assert len(set(row_times)) == 3
                expected_q_toks = [encode_query_time(t) for t in row_times]
                assert queries[row].tolist() == expected_q_toks
        for row in range(batch_size):
            expected_trace = _oracle_trace_s5(ops[row].tolist())
            assert batch.states[row].tolist() == expected_trace


def test_reset_task_contains_resets_and_history_does_not() -> None:
    b_hist = make_batch("history", batch_size=16, length=512, seed=7, window=64)
    b_reset = make_batch("reset", batch_size=16, length=512, seed=7, window=64)

    assert not torch.any(b_hist.tokens[:, :512] == OP_S5_RESET)
    reset_mask = b_reset.tokens[:, :512] == OP_S5_RESET
    assert int(reset_mask.sum()) > 50  # ~256 expected at p=1/32 over 16*512 ops

    # Every reset operation must immediately yield the identity state.
    reset_rows, reset_cols = torch.where(reset_mask)
    assert torch.all(b_reset.states[reset_rows, reset_cols + 1] == STATE_S5_OFFSET)


def test_determinism_rng_isolation_and_domain_separation() -> None:
    py_before = random.getstate()
    torch_before = torch.get_rng_state()

    for task in TASKS:
        b1 = make_batch(task, batch_size=4, length=32, seed=42, window=8)
        b2 = make_batch(task, batch_size=4, length=32, seed=42, window=8)
        b3 = make_batch(task, batch_size=4, length=32, seed=43, window=8)
        assert torch.equal(b1.tokens, b2.tokens)
        assert torch.equal(b1.targets, b2.targets)
        assert torch.equal(b1.times, b2.times)
        assert torch.equal(b1.states, b2.states)
        assert not torch.equal(b1.tokens, b3.tokens)

    for task in ("history", "reset"):
        p1 = make_pairs(task, batch_size=6, length=32, seed=42, chunk_size=4, window=8)
        p2 = make_pairs(task, batch_size=6, length=32, seed=42, chunk_size=4, window=8)
        p3 = make_pairs(task, batch_size=6, length=32, seed=43, chunk_size=4, window=8)
        assert p1.attempted == p2.attempted
        assert torch.equal(p1.a.tokens, p2.a.tokens)
        assert torch.equal(p1.b.tokens, p2.b.tokens)
        assert torch.equal(p1.checkpoint, p2.checkpoint)
        assert torch.equal(p1.hybrid, p2.hybrid)
        assert not torch.equal(p1.a.tokens, p3.a.tokens)

    # Same integer seed across different tasks / batch-vs-pairs must not leak sequences.
    b_swaps = make_batch("swaps", batch_size=4, length=32, seed=42, window=8)
    b_hist = make_batch("history", batch_size=4, length=32, seed=42, window=8)
    p_hist = make_pairs("history", batch_size=4, length=32, seed=42, chunk_size=4, window=8)
    assert not torch.equal(b_swaps.tokens[:, :32], b_hist.tokens[:, :32])
    assert not torch.equal(b_hist.tokens[:, :32], p_hist.a.tokens[:, :32])

    assert random.getstate() == py_before
    assert torch.equal(torch.get_rng_state(), torch_before)


@pytest.mark.parametrize("task", ("history", "reset"))
@pytest.mark.parametrize(
    ("length", "window", "chunk_size", "batch_size"),
    [
        (32, 8, 4, 8),
        (35, 8, 4, 8),
        (512, 64, 4, 16),
        (512, 64, 16, 32),
    ],
)
def test_make_pairs_identifiability_final_equality_and_independent_oracle(
    task: str,
    length: int,
    window: int,
    chunk_size: int,
    batch_size: int,
) -> None:
    pairs = make_pairs(
        task,
        batch_size=batch_size,
        length=length,
        seed=99,
        chunk_size=chunk_size,
        window=window,
    )
    assert isinstance(pairs, Pairs)
    assert isinstance(pairs.attempted, int)
    assert pairs.attempted >= batch_size

    a, b = pairs.a, pairs.b
    assert a.tokens.shape == (batch_size, length + 1)
    assert b.tokens.shape == (batch_size, length + 1)
    assert a.targets.shape == (batch_size, 1)
    assert b.targets.shape == (batch_size, 1)
    assert a.times.shape == (batch_size, 1)
    assert b.times.shape == (batch_size, 1)
    assert a.states.shape == (batch_size, length + 1)
    assert b.states.shape == (batch_size, length + 1)
    assert pairs.checkpoint.shape == (batch_size,)
    assert pairs.hybrid.shape == (batch_size,)

    for tensor in (
        a.tokens,
        a.targets,
        a.times,
        a.states,
        b.tokens,
        b.targets,
        b.times,
        b.states,
        pairs.checkpoint,
        pairs.hybrid,
    ):
        assert tensor.dtype == torch.long
        assert tensor.device.type == "cpu"

    # Both sequences share the identical single diagnostic query.
    assert torch.equal(a.times, b.times)
    assert torch.equal(a.tokens[:, length], b.tokens[:, length])
    assert torch.equal(a.targets, a.states.gather(1, a.times))
    assert torch.equal(b.targets, b.states.gather(1, b.times))

    # Final states must match exactly after compensating tail operations.
    assert torch.equal(a.states[:, length], b.states[:, length])

    # Unrelated earlier checkpoint j < k must be available (k >= 2).
    assert int(pairs.checkpoint.min()) >= 2

    offsets: list[int] = []
    for row in range(batch_size):
        k = int(pairs.checkpoint[row])
        t_star = int(a.times[row, 0])
        ckpt_pos = k * chunk_size
        r = t_star - ckpt_pos
        offsets.append(r)

        assert 0 <= r < chunk_size
        assert t_star <= length - window
        assert int(a.tokens[row, length]) == encode_query_time(t_star)

        # Verify full state trajectories with independent oracle.
        a_ops = a.tokens[row, :length].tolist()
        b_ops = b.tokens[row, :length].tolist()
        assert a.states[row].tolist() == _oracle_trace_s5(a_ops)
        assert b.states[row].tolist() == _oracle_trace_s5(b_ops)

        # Distinct states at intervened checkpoint kC.
        s_a_ckpt = int(a.states[row, ckpt_pos])
        s_b_ckpt = int(b.states[row, ckpt_pos])
        assert s_a_ckpt != s_b_ckpt

        # Independent hybrid oracle check.
        a_suffix_ops = a_ops[ckpt_pos:t_star]
        expected_hybrid = _oracle_hybrid_s5(s_b_ckpt, a_suffix_ops)
        got_hybrid = int(pairs.hybrid[row])
        assert got_hybrid == expected_hybrid

        s_a_t = int(a.targets[row, 0])
        s_b_t = int(b.targets[row, 0])
        if r == 0:
            assert got_hybrid == s_b_t
            assert got_hybrid != s_a_t
        else:
            assert got_hybrid != s_a_t
            assert got_hybrid != s_b_t
            if task == "reset":
                assert OP_S5_RESET not in a_suffix_ops

    # Must include both r == 0 and r > 0.
    assert 0 in offsets
    assert any(r > 0 for r in offsets)
    # When batch_size >= chunk_size, all offsets 0..chunk_size-1 are represented.
    if batch_size >= chunk_size:
        assert set(offsets) == set(range(chunk_size))


@pytest.mark.parametrize("task", ("history", "reset"))
def test_make_pairs_small_batch_sizes(task: str) -> None:
    p1 = make_pairs(task, batch_size=1, length=32, seed=5, chunk_size=4, window=8)
    assert p1.a.tokens.shape == (1, 33)
    assert p1.checkpoint.shape == (1,)
    assert int(p1.checkpoint[0]) >= 2

    p2 = make_pairs(task, batch_size=2, length=32, seed=5, chunk_size=4, window=8)
    r_vals = (p2.a.times[:, 0] % 4).tolist()
    assert 0 in r_vals
    assert any(r > 0 for r in r_vals)


def test_compensating_tail_exhaustive_all_s5_pairs() -> None:
    rng = random.Random(0)
    for src in range(NUM_S5_STATES):
        for dst in range(NUM_S5_STATES):
            tail = _compensating_tail(src, dst, rng)
            assert len(tail) == 4
            perm = list(_ORACLE_PERMS[src])
            for op_idx in tail:
                perm = _oracle_step_s5(perm, OP_S5_OFFSET + op_idx)
            assert _ORACLE_PERM_TO_ID[tuple(perm)] == dst + STATE_S5_OFFSET


def test_invalid_arguments_rejected() -> None:
    with pytest.raises(ValueError):
        make_batch("unknown", 2, 32, seed=0, window=8)
    with pytest.raises(ValueError):
        make_batch("parity", 0, 32, seed=0, window=8)
    with pytest.raises(TypeError):
        make_batch("parity", True, 32, seed=0, window=8)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_batch("parity", 2, 0, seed=0, window=8)
    with pytest.raises(ValueError):
        make_batch("parity", 2, 32, seed=0, window=0)
    with pytest.raises(TypeError):
        make_batch("parity", 2, 32, seed=False, window=8)  # type: ignore[arg-type]

    # Historical queries require length - window >= 3 and <= MAX_QUERY_TIME.
    with pytest.raises(ValueError):
        make_batch("history", 2, 10, seed=0, window=8)  # max_t = 2 < 3
    with pytest.raises(ValueError):
        make_batch("reset", 2, 8, seed=0, window=8)
    with pytest.raises(ValueError):
        make_batch("history", 2, MAX_QUERY_TIME + 65, seed=0, window=64)

    # make_pairs rejects final-state tasks and invalid chunk/length/window combos.
    for t0 in ("parity", "swaps"):
        with pytest.raises(ValueError):
            make_pairs(t0, 4, 32, seed=0, chunk_size=4, window=8)
    with pytest.raises(ValueError):
        make_pairs("history", 4, 32, seed=0, chunk_size=1, window=8)
    with pytest.raises(ValueError):
        make_pairs("history", 4, 16, seed=0, chunk_size=4, window=8)  # 16-8=8 < 2*4+1=9
    with pytest.raises(ValueError):
        make_pairs("reset", 4, 12, seed=0, chunk_size=4, window=2)  # 12-max(2,4)=8 < 9
    with pytest.raises(ValueError):
        make_pairs("history", 4, MAX_QUERY_TIME + 65, seed=0, chunk_size=16, window=64)


def test_make_pairs_bounds_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force all sampled ops to identity so checkpoints always collide (0 == 0).
    monkeypatch.setattr(
        data_mod,
        "_sample_s5_op_indices_seq",
        lambda task, length, rng: [0] * length,
    )
    monkeypatch.setattr(data_mod, "MAX_ATTEMPTS_PER_PAIR", 7)
    with pytest.raises(RuntimeError, match="within 7 attempts"):
        make_pairs("history", batch_size=2, length=32, seed=0, chunk_size=4, window=8)
