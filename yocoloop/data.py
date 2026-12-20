"""Generate parity and permutation sequences with final or historical queries.

Each operation takes one token. Query tokens follow the operations and never
include answers. A timestamp t refers to the state after t operations.
Swaps exchange positions in the permutation. A reset returns it to identity.
All randomness uses local generators seeded separately by task and purpose.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass
from typing import Final

import torch

FINAL_STATE_TASKS: Final[tuple[str, ...]] = ("parity", "swaps")
HISTORY_TASKS: Final[tuple[str, ...]] = ("history", "reset")
TASKS: Final = FINAL_STATE_TASKS + HISTORY_TASKS

# Disjoint vocabulary partitions.
NUM_S5_STATES: Final[int] = 120
STATE_S5_OFFSET: Final[int] = 0

STATE_PARITY_OFFSET: Final[int] = STATE_S5_OFFSET + NUM_S5_STATES  # 120
STATE_PARITY_0: Final[int] = STATE_PARITY_OFFSET
STATE_PARITY_1: Final[int] = STATE_PARITY_OFFSET + 1

OP_PARITY_OFFSET: Final[int] = STATE_PARITY_OFFSET + 2  # 122
OP_PARITY_0: Final[int] = OP_PARITY_OFFSET
OP_PARITY_1: Final[int] = OP_PARITY_OFFSET + 1

OP_S5_OFFSET: Final[int] = OP_PARITY_OFFSET + 2  # 124
OP_S5_IDENTITY: Final[int] = OP_S5_OFFSET  # 124
OP_S5_SWAP_OFFSET: Final[int] = OP_S5_OFFSET + 1  # 125
NUM_S5_SWAPS: Final[int] = 10
NUM_S5_INVERTIBLE_OPS: Final[int] = 1 + NUM_S5_SWAPS  # 11
OP_S5_RESET: Final[int] = OP_S5_SWAP_OFFSET + NUM_S5_SWAPS  # 135
NUM_S5_OPS: Final[int] = NUM_S5_INVERTIBLE_OPS + 1  # 12

QUERY_FINAL: Final[int] = OP_S5_RESET + 1  # 136
QUERY_TIME_OFFSET: Final[int] = QUERY_FINAL + 1  # 137
MAX_QUERY_TIME: Final[int] = 1024
VOCAB_SIZE: Final[int] = QUERY_TIME_OFFSET + MAX_QUERY_TIME  # 1161

# Historical queries.
HISTORY_QUERIES: Final[int] = 3
RESET_DENOM: Final[int] = 32
RESET_PROB: Final[float] = 1.0 / RESET_DENOM
COMPENSATING_TAIL_LEN: Final[int] = 4
MAX_ATTEMPTS_PER_PAIR: Final[int] = 512

# Canonical S5 tables.
S5_PERMS: Final[tuple[tuple[int, ...], ...]] = tuple(itertools.permutations(range(5)))
_PERM_TO_STATE: Final[dict[tuple[int, ...], int]] = {perm: idx for idx, perm in enumerate(S5_PERMS)}
S5_SWAPS: Final[tuple[tuple[int, int], ...]] = tuple(
    (i, j) for i in range(5) for j in range(i + 1, 5)
)
_SWAP_TO_OP_IDX: Final[dict[tuple[int, int], int]] = {
    swap: 1 + idx for idx, swap in enumerate(S5_SWAPS)
}
_S5_IDENTITY_OP_IDX: Final[int] = 0
_S5_RESET_OP_IDX: Final[int] = NUM_S5_INVERTIBLE_OPS  # 11


def _build_s5_transition_lists() -> tuple[tuple[int, ...], ...]:
    table: list[tuple[int, ...]] = []
    # Op 0: identity
    table.append(tuple(range(NUM_S5_STATES)))
    # Ops 1..10: transpositions (i, j) acting on positions
    for i, j in S5_SWAPS:
        row: list[int] = []
        for perm in S5_PERMS:
            lst = list(perm)
            lst[i], lst[j] = lst[j], lst[i]
            row.append(_PERM_TO_STATE[tuple(lst)])
        table.append(tuple(row))
    # Op 11: reset to identity state 0
    table.append((0,) * NUM_S5_STATES)
    return tuple(table)


_S5_TRANSITION_LISTS: Final[tuple[tuple[int, ...], ...]] = _build_s5_transition_lists()
_S5_TRANSITION: Final[torch.Tensor] = torch.tensor(_S5_TRANSITION_LISTS, dtype=torch.long)


@dataclass
class Batch:
    """A batch of operation sequences, query tokens, targets, and full state traces."""

    tokens: torch.Tensor
    targets: torch.Tensor
    times: torch.Tensor
    states: torch.Tensor


@dataclass
class Pairs:
    """Diagnostic sequence pairs for historical checkpoint transplants."""

    a: Batch
    b: Batch
    checkpoint: torch.Tensor
    hybrid: torch.Tensor
    attempted: int


def _validate_int(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")


def _derive_seed(*parts: object) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def encode_query_time(time_step: int) -> int:
    """Encode a 1-based operation timestamp into its historical query token ID."""
    _validate_int("time_step", time_step, 1)
    if time_step > MAX_QUERY_TIME:
        raise ValueError(f"time_step must be <= {MAX_QUERY_TIME}, got {time_step}")
    return QUERY_TIME_OFFSET + (time_step - 1)


def decode_query_time(token_id: int) -> int:
    """Decode a historical query token ID back to its 1-based operation timestamp."""
    _validate_int("token_id", token_id, QUERY_TIME_OFFSET)
    if token_id >= VOCAB_SIZE:
        raise ValueError(f"token_id {token_id} is not a query-time token")
    return (token_id - QUERY_TIME_OFFSET) + 1


def apply_s5_op(state_id: int, op_token_id: int) -> int:
    """Apply a single S5 operation token ID to an S5 state ID."""
    _validate_int("state_id", state_id, STATE_S5_OFFSET)
    if state_id >= STATE_S5_OFFSET + NUM_S5_STATES:
        raise ValueError(f"Invalid S5 state_id: {state_id}")
    _validate_int("op_token_id", op_token_id, OP_S5_OFFSET)
    op_idx = op_token_id - OP_S5_OFFSET
    if op_idx >= NUM_S5_OPS:
        raise ValueError(f"Invalid S5 op_token_id: {op_token_id}")
    return _S5_TRANSITION_LISTS[op_idx][state_id - STATE_S5_OFFSET] + STATE_S5_OFFSET


def decode_token(token_id: int) -> str:
    """Return a human-readable description for any token ID in ``[0, VOCAB_SIZE)``."""
    _validate_int("token_id", token_id, 0)
    if token_id >= VOCAB_SIZE:
        raise ValueError(f"token_id must be < {VOCAB_SIZE}, got {token_id}")
    if token_id < STATE_S5_OFFSET + NUM_S5_STATES:
        return f"STATE_S5({S5_PERMS[token_id - STATE_S5_OFFSET]})"
    if token_id == STATE_PARITY_0:
        return "STATE_PARITY(0)"
    if token_id == STATE_PARITY_1:
        return "STATE_PARITY(1)"
    if token_id == OP_PARITY_0:
        return "OP_PARITY(0)"
    if token_id == OP_PARITY_1:
        return "OP_PARITY(1)"
    if token_id == OP_S5_IDENTITY:
        return "OP_S5_ID"
    if OP_S5_SWAP_OFFSET <= token_id < OP_S5_RESET:
        i, j = S5_SWAPS[token_id - OP_S5_SWAP_OFFSET]
        return f"OP_S5_SWAP({i},{j})"
    if token_id == OP_S5_RESET:
        return "OP_S5_RESET"
    if token_id == QUERY_FINAL:
        return "QUERY_FINAL"
    return f"QUERY_TIME({decode_query_time(token_id)})"


def _simulate_s5_batch(op_indices: torch.Tensor) -> torch.Tensor:
    batch_size, length = op_indices.shape
    states = torch.empty((batch_size, length + 1), dtype=torch.long)
    # Zero-copy CPU views avoid dispatching a chain of tiny torch ops for every
    # timestamp. All random sampling still uses the original seeded generators.
    table = _S5_TRANSITION.numpy()
    path = states.numpy()
    path[:, 0] = 0
    for step, ops in enumerate(op_indices.numpy().T):
        path[:, step + 1] = table[ops, path[:, step]]
    if STATE_S5_OFFSET != 0:
        states = states + STATE_S5_OFFSET
    return states


def _sample_s5_op_indices_batch(
    task: str,
    batch_size: int,
    length: int,
    gen: torch.Generator,
) -> torch.Tensor:
    inv_idx = torch.randint(
        0,
        NUM_S5_INVERTIBLE_OPS,
        (batch_size, length),
        generator=gen,
        dtype=torch.long,
    )
    if task != "reset":
        return inv_idx
    is_reset = (
        torch.randint(0, RESET_DENOM, (batch_size, length), generator=gen, dtype=torch.long) == 0
    )
    return torch.where(is_reset, torch.full_like(inv_idx, _S5_RESET_OP_IDX), inv_idx)


def _sample_s5_op_indices_seq(task: str, length: int, rng: random.Random) -> list[int]:
    if task != "reset":
        return [rng.randrange(NUM_S5_INVERTIBLE_OPS) for _ in range(length)]
    return [
        _S5_RESET_OP_IDX
        if rng.randrange(RESET_DENOM) == 0
        else rng.randrange(NUM_S5_INVERTIBLE_OPS)
        for _ in range(length)
    ]


def _swaps_between(src_state: int, dst_state: int) -> list[int]:
    """Return <= 4 swap op indices mapping ``src_state`` to ``dst_state``."""
    cur = list(S5_PERMS[src_state])
    goal = S5_PERMS[dst_state]
    swaps: list[int] = []
    for i in range(4):
        if cur[i] != goal[i]:
            j = cur.index(goal[i], i + 1)
            cur[i], cur[j] = cur[j], cur[i]
            swaps.append(_SWAP_TO_OP_IDX[(i, j)])
    return swaps


def _compensating_tail(src_state: int, dst_state: int, rng: random.Random) -> list[int]:
    """Return ``COMPENSATING_TAIL_LEN`` (4) S5 op indices steering ``src_state`` -> ``dst_state``."""
    swaps = _swaps_between(src_state, dst_state)
    tail = [_S5_IDENTITY_OP_IDX] * COMPENSATING_TAIL_LEN
    if swaps:
        positions = sorted(rng.sample(range(COMPENSATING_TAIL_LEN), len(swaps)))
        for pos, op_idx in zip(positions, swaps, strict=True):
            tail[pos] = op_idx
    return tail


def make_batch(
    task: str,
    batch_size: int,
    length: int,
    seed: int,
    window: int = 64,
) -> Batch:
    """Generate a deterministic CPU batch of operation sequences and queries.

    Args:
        task: One of ``'parity'``, ``'swaps'``, ``'history'``, ``'reset'``.
        batch_size: Number of independent sequences ``B >= 1``.
        length: Number of operations ``T >= 1`` per sequence (one token per op).
        seed: Integer seed (domain-separated; global RNG is not modified).
        window: Local decoder window ``W >= 1``. Historical queries are
            sampled uniformly without replacement from ``[1, length - window]``.

    Returns:
        ``Batch`` with CPU ``torch.long`` tensors:
        - ``tokens``: ``[B, length + Q]`` (``Q = 1`` for final states, ``Q = 3`` for history).
        - ``targets``: ``[B, Q]`` state answer IDs directly in ``[0, VOCAB_SIZE)``.
        - ``times``: ``[B, Q]`` 1-based operation timestamps.
        - ``states``: ``[B, length + 1]`` full ground-truth state trajectory including
          initial state at index 0, using the same encoding as ``targets``.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
    _validate_int("batch_size", batch_size, 1)
    _validate_int("length", length, 1)
    _validate_int("window", window, 1)
    _validate_seed(seed)

    if task in HISTORY_TASKS:
        max_query_t = length - window
        if max_query_t < HISTORY_QUERIES:
            raise ValueError(
                f"Task {task!r} requires length - window >= {HISTORY_QUERIES}, "
                f"got length={length}, window={window}"
            )
        if max_query_t > MAX_QUERY_TIME:
            raise ValueError(
                f"Task {task!r} requires length - window <= {MAX_QUERY_TIME}, "
                f"got length={length}, window={window}"
            )

    op_seed = _derive_seed("make_batch:ops", task, length, window, seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(op_seed)

    if task == "parity":
        bits = torch.randint(0, 2, (batch_size, length), generator=gen, dtype=torch.long)
        ops = OP_PARITY_OFFSET + bits
        cum = torch.cumsum(bits, dim=1) & 1
        states = torch.empty((batch_size, length + 1), dtype=torch.long)
        states[:, 0] = STATE_PARITY_0
        states[:, 1:] = STATE_PARITY_OFFSET + cum
    else:
        op_indices = _sample_s5_op_indices_batch(task, batch_size, length, gen)
        ops = OP_S5_OFFSET + op_indices
        states = _simulate_s5_batch(op_indices)

    if task in FINAL_STATE_TASKS:
        times = torch.full((batch_size, 1), length, dtype=torch.long)
        queries = torch.full_like(times, QUERY_FINAL)
    else:
        time_rng = random.Random(_derive_seed("make_batch:times", task, length, window, seed))
        available = range(1, length - window + 1)
        sampled_times = [time_rng.sample(available, HISTORY_QUERIES) for _ in range(batch_size)]
        times = torch.tensor(sampled_times, dtype=torch.long)
        queries = QUERY_TIME_OFFSET + (times - 1)

    targets = states.gather(1, times)
    tokens = torch.cat([ops, queries], dim=1)
    return Batch(tokens=tokens, targets=targets, times=times, states=states)


def _sample_pair_schedule(
    batch_size: int,
    chunk_size: int,
    max_query_t: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Choose ``(k, r)`` pairs with ``k >= 2``, ``k*C + r <= max_query_t``, covering ``r = 0`` and ``r > 0``."""
    feasible_r = [r for r in range(chunk_size) if 2 * chunk_size + r <= max_query_t]
    if batch_size == 1:
        r_values = [rng.choice(feasible_r)]
    else:
        r_values: list[int] = []
        nonzero_r = feasible_r[1:]
        while len(r_values) < batch_size:
            cycle_nonzero = list(nonzero_r)
            rng.shuffle(cycle_nonzero)
            r_values.append(0)
            r_values.extend(cycle_nonzero)
        r_values = r_values[:batch_size]
        rng.shuffle(r_values)

    schedule: list[tuple[int, int]] = []
    for r in r_values:
        max_k = (max_query_t - r) // chunk_size
        k = rng.randint(2, max_k)
        schedule.append((k, r))
    return schedule


def make_pairs(
    task: str,
    batch_size: int,
    length: int,
    seed: int,
    chunk_size: int,
    window: int = 64,
) -> Pairs:
    """Generate identifiable diagnostic sequence pairs for historical checkpoint swaps.

    Constructs ``batch_size`` pairs ``(A, B)`` with one identical query per sequence
    at ``t* = k * chunk_size + r`` where:
        - ``k >= 2`` (so at least one unrelated earlier checkpoint ``j < k`` exists),
        - ``0 <= r < chunk_size`` with both ``r = 0`` and ``r > 0`` included when
          ``batch_size >= 2``,
        - ``t* <= length - max(window, 4)`` (keeping ``t* <= length - window`` and
          leaving at least 4 post-query operations for final-state equalization),
        - ``s_A(kC) != s_B(kC)`` (distinct states at the intervened checkpoint),
        - ``s_A(length) == s_B(length)`` (matched final states via compensating ops
          strictly after ``t*`` in ``B``),
        - for ``r > 0``, ``s_hybrid != s_A(t*)`` and ``s_hybrid != s_B(t*)``, where
          ``s_hybrid`` starts at ``s_B(kC)`` and applies A's operations
          ``kC + 1 .. kC + r`` in chronological order; for ``r = 0``,
          ``s_hybrid == s_B(kC)``.

    Args:
        task: ``'history'`` (invertible) or ``'reset'`` (non-invertible).
        batch_size: Number of qualifying pairs ``B >= 1``.
        length: Number of operations ``T`` per sequence.
        seed: Integer seed (domain-separated; global RNG is not modified).
        chunk_size: Consolidation chunk size ``C >= 2``.
        window: Local decoder window ``W >= 1``.

    Returns:
        ``Pairs`` containing ``a``, ``b``, ``checkpoint`` (1-based ``k``),
        ``hybrid`` (target state IDs in ``[0, VOCAB_SIZE)``), and ``attempted``
        (total candidate pairs evaluated).
    """
    if task not in HISTORY_TASKS:
        raise ValueError(f"make_pairs only supports {HISTORY_TASKS}, got {task!r}")
    _validate_int("batch_size", batch_size, 1)
    _validate_int("length", length, 1)
    _validate_int("chunk_size", chunk_size, 2)
    _validate_int("window", window, 1)
    _validate_seed(seed)

    max_query_t = length - max(window, COMPENSATING_TAIL_LEN)
    min_required_t = 2 * chunk_size + 1  # k >= 2 with both r = 0 and r >= 1 feasible
    if max_query_t < min_required_t:
        raise ValueError(
            f"Invalid sizes for make_pairs: need length - max(window, {COMPENSATING_TAIL_LEN}) "
            f">= 2 * chunk_size + 1 ({min_required_t}), got length={length}, "
            f"window={window}, chunk_size={chunk_size}"
        )
    if length - window > MAX_QUERY_TIME:
        raise ValueError(
            f"Task {task!r} requires length - window <= {MAX_QUERY_TIME}, "
            f"got length={length}, window={window}"
        )

    rng = random.Random(_derive_seed("make_pairs", task, length, window, chunk_size, seed))
    schedule = _sample_pair_schedule(batch_size, chunk_size, max_query_t, rng)

    tokens_a = torch.empty((batch_size, length + 1), dtype=torch.long)
    tokens_b = torch.empty((batch_size, length + 1), dtype=torch.long)
    states_a = torch.empty((batch_size, length + 1), dtype=torch.long)
    states_b = torch.empty((batch_size, length + 1), dtype=torch.long)
    targets_a = torch.empty((batch_size, 1), dtype=torch.long)
    targets_b = torch.empty((batch_size, 1), dtype=torch.long)
    times = torch.empty((batch_size, 1), dtype=torch.long)
    checkpoints = torch.empty((batch_size,), dtype=torch.long)
    hybrids = torch.empty((batch_size,), dtype=torch.long)

    trans = _S5_TRANSITION_LISTS
    prefix_b_len = length - COMPENSATING_TAIL_LEN
    attempted = 0

    for idx, (k, r) in enumerate(schedule):
        ckpt_pos = k * chunk_size
        t_star = ckpt_pos + r

        for _ in range(MAX_ATTEMPTS_PER_PAIR):
            attempted += 1
            ops_a = _sample_s5_op_indices_seq(task, length, rng)
            ops_b_prefix = _sample_s5_op_indices_seq(task, prefix_b_len, rng)

            # Simulate A and B through t_star first to filter cheaply.
            st_a = [0] * (length + 1)
            cur_a = 0
            for step in range(t_star):
                cur_a = trans[ops_a[step]][cur_a]
                st_a[step + 1] = cur_a

            st_b = [0] * (length + 1)
            cur_b = 0
            for step in range(t_star):
                cur_b = trans[ops_b_prefix[step]][cur_b]
                st_b[step + 1] = cur_b

            s_a_ckpt = st_a[ckpt_pos]
            s_b_ckpt = st_b[ckpt_pos]
            if s_a_ckpt == s_b_ckpt:
                continue

            s_hybrid = s_b_ckpt
            for step in range(ckpt_pos, t_star):
                s_hybrid = trans[ops_a[step]][s_hybrid]

            if r > 0 and s_hybrid in (cur_a, cur_b):
                continue

            # Finish A to length and B to length - 4, then equalize final states.
            for step in range(t_star, length):
                cur_a = trans[ops_a[step]][cur_a]
                st_a[step + 1] = cur_a

            for step in range(t_star, prefix_b_len):
                cur_b = trans[ops_b_prefix[step]][cur_b]
                st_b[step + 1] = cur_b

            tail_b = _compensating_tail(cur_b, cur_a, rng)
            ops_b = ops_b_prefix + tail_b
            for offset, op_idx in enumerate(tail_b):
                cur_b = trans[op_idx][cur_b]
                st_b[prefix_b_len + offset + 1] = cur_b

            query_tok = QUERY_TIME_OFFSET + (t_star - 1)
            tokens_a[idx, :length] = torch.tensor(ops_a, dtype=torch.long) + OP_S5_OFFSET
            tokens_a[idx, length] = query_tok
            tokens_b[idx, :length] = torch.tensor(ops_b, dtype=torch.long) + OP_S5_OFFSET
            tokens_b[idx, length] = query_tok

            states_a[idx] = torch.tensor(st_a, dtype=torch.long) + STATE_S5_OFFSET
            states_b[idx] = torch.tensor(st_b, dtype=torch.long) + STATE_S5_OFFSET
            targets_a[idx, 0] = st_a[t_star] + STATE_S5_OFFSET
            targets_b[idx, 0] = st_b[t_star] + STATE_S5_OFFSET
            times[idx, 0] = t_star
            checkpoints[idx] = k
            hybrids[idx] = s_hybrid + STATE_S5_OFFSET
            break
        else:
            raise RuntimeError(
                f"Failed to construct identifiable pair for task={task!r}, k={k}, r={r} "
                f"within {MAX_ATTEMPTS_PER_PAIR} attempts"
            )

    batch_a = Batch(tokens=tokens_a, targets=targets_a, times=times.clone(), states=states_a)
    batch_b = Batch(tokens=tokens_b, targets=targets_b, times=times.clone(), states=states_b)
    return Pairs(
        a=batch_a,
        b=batch_b,
        checkpoint=checkpoints,
        hybrid=hybrids,
        attempted=attempted,
    )
