"""Tests for prepared JointAttention reuse and stateless RoPE/mask helpers."""

from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from yocoloop.layers import (
    JointAttention,
    LocalBlock,
    apply_rope,
    rope_cos_sin,
    sliding_window_mask,
)


def _make_three_pass_inputs(
    *,
    batch: int = 2,
    heads: int = 3,
    seq_len: int = 6,
    head_dim: int = 8,
    lengths: tuple[int, int, int] = (7, 4, 5),
    dtype: torch.dtype = torch.float64,
    seed: int = 101,
):
    torch.manual_seed(seed)
    qs = tuple(
        torch.randn(batch, heads, seq_len, head_dim, dtype=dtype, requires_grad=True)
        for _ in range(3)
    )
    ks = tuple(
        torch.randn(batch, heads, n, head_dim, dtype=dtype, requires_grad=True) for n in lengths
    )
    vs = tuple(
        torch.randn(batch, heads, n, head_dim, dtype=dtype, requires_grad=True) for n in lengths
    )
    return qs, ks, vs


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
@pytest.mark.parametrize("return_weights", [False, True])
def test_prepared_three_passes_forward_and_gradients_match(dtype, tol, return_weights):
    batch, heads, seq_len, head_dim = 2, 3, 6, 8
    n1, n2, n3 = 9, 4, 6

    attn_ref = JointAttention(heads=heads).to(dtype)
    attn_opt = JointAttention(heads=heads).to(dtype)
    with torch.no_grad():
        beta_init = torch.tensor(
            [[0.3, -0.7, 0.2], [-0.4, 0.9, -0.1], [0.1, 0.5, -0.6]], dtype=dtype
        )
        attn_ref.beta.copy_(beta_init)
        attn_opt.beta.copy_(beta_init)

    qs_ref, ks_ref, vs_ref = _make_three_pass_inputs(
        batch=batch,
        heads=heads,
        seq_len=seq_len,
        head_dim=head_dim,
        lengths=(n1, n2, n3),
        dtype=dtype,
    )
    qs_opt = tuple(q.detach().clone().requires_grad_(True) for q in qs_ref)
    ks_opt = tuple(k.detach().clone().requires_grad_(True) for k in ks_ref)
    vs_opt = tuple(v.detach().clone().requires_grad_(True) for v in vs_ref)

    m1 = torch.ones(1, seq_len, n1, dtype=torch.bool)
    m1[0, 0, 3:] = False
    m1[0, 1, 5:] = False
    m2 = torch.zeros(batch, seq_len, n2, dtype=torch.bool)
    m2[0, 2:, :2] = True
    m2[0, 4:, 2:] = True
    m2[1, 1:, :] = True
    m3 = torch.ones(1, seq_len, n3, dtype=torch.bool)
    m3[0, 0, 1:] = False
    m3[0, 3, :] = False
    masks = (m1, m2, m3)

    outs_ref = []
    weights_ref = []
    for q in qs_ref:
        res = attn_ref(q, ks_ref, vs_ref, masks, return_weights=return_weights)
        if return_weights:
            outs_ref.append(res[0])
            weights_ref.append(res[1])
        else:
            outs_ref.append(res)

    prepared: list = []
    outs_opt = []
    weights_opt = []
    cached_entry = None
    for idx, q in enumerate(qs_opt):
        res = attn_opt(q, ks_opt, vs_opt, masks, return_weights=return_weights, prepared=prepared)
        assert len(prepared) == 1
        if idx == 0:
            cached_entry = prepared[0]
        else:
            assert prepared[0] is cached_entry
        if return_weights:
            outs_opt.append(res[0])
            weights_opt.append(res[1])
        else:
            outs_opt.append(res)

    # No persistent state attached to module
    assert list(attn_opt.state_dict().keys()) == ["beta"]
    assert list(attn_opt.named_buffers()) == []

    torch.manual_seed(202)
    grad_weights = [torch.randn_like(o) for o in outs_ref]
    loss_ref = sum((o * g).sum() for o, g in zip(outs_ref, grad_weights, strict=True))
    loss_opt = sum((o * g).sum() for o, g in zip(outs_opt, grad_weights, strict=True))
    loss_ref.backward()
    loss_opt.backward()

    torch.testing.assert_close(outs_opt, outs_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(weights_opt, weights_ref, atol=tol, rtol=tol)
    inputs = (*qs_opt, *ks_opt, *vs_opt, attn_opt.beta)
    reference = (*qs_ref, *ks_ref, *vs_ref, attn_ref.beta)
    for actual, expected in zip(inputs, reference, strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=tol, rtol=tol)


def test_prepared_mixed_return_weights_across_visits():
    torch.manual_seed(102)
    attn = JointAttention(heads=2).double()
    with torch.no_grad():
        attn.beta.copy_(torch.tensor([[0.2, -0.3, 0.5], [-0.1, 0.4, -0.2]], dtype=torch.float64))
    qs, ks, vs = _make_three_pass_inputs(batch=2, heads=2, seq_len=4, head_dim=6, lengths=(5, 2, 3))
    masks = tuple(torch.ones(1, 4, n, dtype=torch.bool) for n in (5, 2, 3))

    prep: list = []
    o0 = attn(qs[0], ks, vs, masks, return_weights=False, prepared=prep)
    o1, w1 = attn(qs[1], ks, vs, masks, return_weights=True, prepared=prep)
    o2 = attn(qs[2], ks, vs, masks, return_weights=False, prepared=prep)

    ref0 = attn(qs[0], ks, vs, masks, return_weights=False)
    ref1, ref_w1 = attn(qs[1], ks, vs, masks, return_weights=True)
    ref2 = attn(qs[2], ks, vs, masks, return_weights=False)
    torch.testing.assert_close(o0, ref0, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(o1, ref1, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(w1, ref_w1, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(o2, ref2, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize(
    "lengths",
    [
        (4, 0, 0),
        (0, 3, 0),
        (0, 0, 5),
        (4, 3, 0),
        (4, 0, 5),
        (0, 3, 5),
        (4, 3, 5),
    ],
)
def test_prepared_all_active_bank_subsets_preserve_beta_gradients(lengths):
    batch, heads, seq_len, head_dim = 2, 3, 4, 6
    attn_ref = JointAttention(heads=heads).double()
    attn_opt = JointAttention(heads=heads).double()
    with torch.no_grad():
        beta_init = torch.tensor(
            [[0.5, -0.4, 0.2], [-0.3, 0.6, -0.1], [0.2, 0.1, -0.7]], dtype=torch.float64
        )
        attn_ref.beta.copy_(beta_init)
        attn_opt.beta.copy_(beta_init)

    qs_ref, ks_ref, vs_ref = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=seq_len, head_dim=head_dim, lengths=lengths, seed=103
    )
    qs_opt = tuple(q.detach().clone().requires_grad_(True) for q in qs_ref)
    ks_opt = tuple(k.detach().clone().requires_grad_(True) for k in ks_ref)
    vs_opt = tuple(v.detach().clone().requires_grad_(True) for v in vs_ref)
    masks = tuple(torch.ones(1, seq_len, n, dtype=torch.bool) for n in lengths)

    out_ref = sum(attn_ref(q, ks_ref, vs_ref, masks) for q in qs_ref)
    prep: list = []
    out_opt = sum(attn_opt(q, ks_opt, vs_opt, masks, prepared=prep) for q in qs_opt)
    assert len(prep) == 1

    torch.testing.assert_close(out_opt, out_ref, atol=1e-12, rtol=1e-12)
    out_ref.square().sum().backward()
    out_opt.square().sum().backward()

    torch.testing.assert_close(attn_opt.beta.grad, attn_ref.beta.grad, atol=1e-12, rtol=1e-12)
    for b, n in enumerate(lengths):
        if n == 0:
            assert torch.equal(attn_opt.beta.grad[:, b], torch.zeros(heads, dtype=torch.float64))


def test_prepared_empty_banks_zero_seq_and_all_masked_rows():
    batch, heads, seq_len, head_dim = 2, 2, 3, 4
    attn = JointAttention(heads=heads).double()

    # 1. All banks empty (total_keys == 0) across 3 visits
    qs, ks, vs = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=seq_len, head_dim=head_dim, lengths=(0, 0, 0), seed=104
    )
    masks = tuple(torch.empty(1, seq_len, 0, dtype=torch.bool) for _ in range(3))
    prep: list = []
    total = 0
    for q in qs:
        o, w = attn(q, ks, vs, masks, return_weights=True, prepared=prep)
        assert torch.equal(o, torch.zeros_like(o))
        assert w.shape == (batch, heads, seq_len, 0)
        total = total + o.sum()
    total.backward()
    assert attn.beta.grad is not None and not attn.beta.grad.isnan().any()
    for q in qs:
        assert q.grad is not None and torch.equal(q.grad, torch.zeros_like(q))

    # 2. Zero query length (seq_len == 0) with non-empty banks across 3 visits
    attn.zero_grad(set_to_none=True)
    qs0, ks0, vs0 = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=0, head_dim=head_dim, lengths=(3, 2, 1), seed=105
    )
    masks0 = tuple(torch.empty(1, 0, n, dtype=torch.bool) for n in (3, 2, 1))
    prep0: list = []
    for q in qs0:
        o, w = attn(q, ks0, vs0, masks0, return_weights=True, prepared=prep0)
        assert o.shape == (batch, heads, 0, head_dim)
        assert w.shape == (batch, heads, 0, 6)

    # 3. Partial all-masked row (t=1) across 3 visits
    attn.zero_grad(set_to_none=True)
    qs_m, ks_m, vs_m = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=seq_len, head_dim=head_dim, lengths=(3, 2, 2), seed=106
    )
    masks_m = (
        torch.tensor([[[True, True, False], [False, False, False], [True, True, True]]]),
        torch.tensor([[[False, False], [False, False], [True, False]]]),
        torch.tensor([[[True, False], [False, False], [False, True]]]),
    )
    prep_m: list = []
    outs_m = [attn(q, ks_m, vs_m, masks_m, prepared=prep_m) for q in qs_m]
    assert len(prep_m) == 1
    for o in outs_m:
        assert torch.equal(
            o[:, :, 1, :], torch.zeros((batch, heads, head_dim), dtype=torch.float64)
        )
    sum(o.square().sum() for o in outs_m).backward()
    assert not attn.beta.grad.isnan().any()
    for q in qs_m:
        assert not q.grad.isnan().any()
        assert torch.equal(
            q.grad[:, :, 1, :], torch.zeros((batch, heads, head_dim), dtype=torch.float64)
        )
    for t_k, t_v in zip(ks_m, vs_m, strict=True):
        assert not t_k.grad.isnan().any()
        assert not t_v.grad.isnan().any()

    # 4. Every row masked across every bank (non-empty keys) across 3 visits
    attn.zero_grad(set_to_none=True)
    qs_all, ks_all, vs_all = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=seq_len, head_dim=head_dim, lengths=(3, 2, 2), seed=107
    )
    masks_all = tuple(torch.zeros(1, seq_len, n, dtype=torch.bool) for n in (3, 2, 2))
    prep_all: list = []
    outs_all = [attn(q, ks_all, vs_all, masks_all, prepared=prep_all) for q in qs_all]
    assert len(prep_all) == 1
    for o in outs_all:
        assert torch.equal(o, torch.zeros_like(o))
    sum(o.square().sum() for o in outs_all).backward()
    assert attn.beta.grad is not None and torch.equal(attn.beta.grad, torch.zeros_like(attn.beta))
    for q in qs_all:
        assert torch.equal(q.grad, torch.zeros_like(q))
    for t_k, t_v in zip(ks_all, vs_all, strict=True):
        assert torch.equal(t_k.grad, torch.zeros_like(t_k))
        assert torch.equal(t_v.grad, torch.zeros_like(t_v))


def test_prepared_three_passes_gradcheck_fp64():
    torch.manual_seed(108)
    batch, heads, seq_len, head_dim = 1, 2, 3, 4
    attn = JointAttention(heads=heads).double()
    beta_in = torch.tensor(
        [[0.2, -0.3, 0.1], [-0.1, 0.4, -0.2]], dtype=torch.float64, requires_grad=True
    )
    qs, ks, vs = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=seq_len, head_dim=head_dim, lengths=(3, 2, 2), seed=108
    )
    masks = (
        torch.tensor([[[True, False, False], [True, True, False], [True, True, True]]]),
        torch.tensor([[[False, False], [True, False], [True, True]]]),
        torch.tensor([[[True, False], [True, True], [False, True]]]),
    )

    def three_pass_fn(q0, q1, q2, k1, k2, k3, v1, v2, v3, beta):
        prep: list = []
        y0 = torch.func.functional_call(
            attn, {"beta": beta}, (q0, (k1, k2, k3), (v1, v2, v3), masks), {"prepared": prep}
        )
        y1 = torch.func.functional_call(
            attn, {"beta": beta}, (q1, (k1, k2, k3), (v1, v2, v3), masks), {"prepared": prep}
        )
        y2 = torch.func.functional_call(
            attn, {"beta": beta}, (q2, (k1, k2, k3), (v1, v2, v3), masks), {"prepared": prep}
        )
        return y0 + y1 + y2

    assert torch.autograd.gradcheck(three_pass_fn, (*qs, *ks, *vs, beta_in), eps=1e-6, atol=1e-9)


def test_prepared_rebuilt_on_checkpoint_recomputation():
    torch.manual_seed(109)
    batch, heads, seq_len, head_dim = 2, 3, 4, 8
    attn_ref = JointAttention(heads=heads).double()
    attn_ckpt = JointAttention(heads=heads).double()
    with torch.no_grad():
        beta = torch.randn(heads, 3, dtype=torch.float64)
        attn_ref.beta.copy_(beta)
        attn_ckpt.beta.copy_(beta)

    qs_ref, ks_ref, vs_ref = _make_three_pass_inputs(
        batch=batch, heads=heads, seq_len=seq_len, head_dim=head_dim, lengths=(6, 4, 4), seed=109
    )
    qs_ckpt = tuple(q.detach().clone().requires_grad_(True) for q in qs_ref)
    ks_ckpt = tuple(k.detach().clone().requires_grad_(True) for k in ks_ref)
    vs_ckpt = tuple(v.detach().clone().requires_grad_(True) for v in vs_ref)
    masks = (
        torch.ones(1, seq_len, 6, dtype=torch.bool),
        torch.ones(1, seq_len, 4, dtype=torch.bool),
        torch.tril(torch.ones(seq_len, 4, dtype=torch.bool)).unsqueeze(0),
    )

    seen_prep_ids: list[int] = []

    def decode_block(q0, q1, q2, k1, k2, k3, v1, v2, v3):
        prep: list = []
        seen_prep_ids.append(id(prep))
        y = attn_ckpt(q0, (k1, k2, k3), (v1, v2, v3), masks, prepared=prep)
        y = y + attn_ckpt(q1, (k1, k2, k3), (v1, v2, v3), masks, prepared=prep)
        y = y + attn_ckpt(q2, (k1, k2, k3), (v1, v2, v3), masks, prepared=prep)
        return y

    out_ref = sum(attn_ref(q, ks_ref, vs_ref, masks) for q in qs_ref)
    out_ckpt = checkpoint(
        decode_block,
        *qs_ckpt,
        *ks_ckpt,
        *vs_ckpt,
        use_reentrant=False,
        preserve_rng_state=False,
    )
    torch.testing.assert_close(out_ckpt, out_ref, atol=1e-12, rtol=1e-12)
    assert len(seen_prep_ids) == 1

    out_ref.square().sum().backward()
    out_ckpt.square().sum().backward()
    assert len(seen_prep_ids) == 2

    torch.testing.assert_close(attn_ckpt.beta.grad, attn_ref.beta.grad, atol=1e-12, rtol=1e-12)
    for r, c in zip((*qs_ref, *ks_ref, *vs_ref), (*qs_ckpt, *ks_ckpt, *vs_ckpt), strict=True):
        torch.testing.assert_close(c.grad, r.grad, atol=1e-12, rtol=1e-12)


def test_prepared_keeps_forward_pre_hook_positional_args_unchanged():
    attn = JointAttention(heads=2).double()
    qs, ks, vs = _make_three_pass_inputs(batch=1, heads=2, seq_len=3, head_dim=4, lengths=(4, 2, 3))
    masks = tuple(torch.ones(1, 3, n, dtype=torch.bool) for n in (4, 2, 3))

    observed = []

    def pre_hook(module, args):
        assert len(args) == 4
        q_arg, ks_arg, vs_arg, masks_arg = args
        observed.append((q_arg.data_ptr(), len(ks_arg), len(vs_arg), len(masks_arg)))

    handle = attn.register_forward_pre_hook(pre_hook)
    try:
        prep: list = []
        for q in qs:
            attn(q, ks, vs, masks, prepared=prep)
    finally:
        handle.remove()

    assert observed == [(q.data_ptr(), 3, 3, 3) for q in qs]


def test_prepared_validation_errors():
    attn = JointAttention(heads=2).double()
    qs, ks, vs = _make_three_pass_inputs(batch=2, heads=2, seq_len=3, head_dim=4, lengths=(4, 2, 3))
    masks = tuple(torch.ones(1, 3, n, dtype=torch.bool) for n in (4, 2, 3))

    with pytest.raises(TypeError):
        attn(qs[0], ks, vs, masks, prepared=())  # type: ignore[arg-type]

    prep: list = []
    attn(qs[0], ks, vs, masks, prepared=prep)

    with pytest.raises(ValueError):
        attn(qs[1], ks, vs, masks, prepared=[prep[0], prep[0]])

    # Mismatched sequence length
    q_bad_t = torch.randn(2, 2, 4, 4, dtype=torch.float64)
    with pytest.raises(ValueError):
        attn(q_bad_t, ks, vs, masks, prepared=prep)

    # Mismatched dtype
    with pytest.raises(ValueError):
        attn(qs[1].float(), ks, vs, masks, prepared=prep)


def test_rope_cos_sin_slicing_matches_apply_rope_fp64_and_fp32():
    for dtype, tol in ((torch.float64, 1e-13), (torch.float32, 1e-6)):
        torch.manual_seed(110)
        x = torch.randn(2, 4, 16, 12, dtype=dtype, requires_grad=True)
        positions = torch.arange(16, dtype=torch.int64)
        cos, sin = rope_cos_sin(positions, 12, dtype=dtype, device=x.device)

        full_ref = apply_rope(x, positions)
        full_opt = apply_rope(x, cos_sin=(cos, sin))
        torch.testing.assert_close(full_opt, full_ref, atol=tol, rtol=tol)

        # Slice arbitrary chunk [5:11]
        sub_x = x[:, :, 5:11, :]
        sub_ref = apply_rope(sub_x, positions[5:11])
        sub_opt = apply_rope(sub_x, cos_sin=(cos[:, :, 5:11, :], sin[:, :, 5:11, :]))
        torch.testing.assert_close(sub_opt, sub_ref, atol=tol, rtol=tol)

        # A squared norm is invariant to rotation and can hide a wrong backward angle.
        upstream = torch.randn_like(full_ref)
        grad_ref = torch.autograd.grad(full_ref, x, upstream)
        grad_opt = torch.autograd.grad(full_opt, x, upstream)
        torch.testing.assert_close(grad_opt, grad_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("seq_len,window", [(8, 16), (8, 8), (12, 4)])
def test_local_block_shared_rope_and_mask_match_default_fp64(seq_len, window):
    torch.manual_seed(111 + seq_len + window)
    block = LocalBlock(dim=16, heads=4, hidden=24, window=window).double()
    x_a = torch.randn(2, seq_len, 16, dtype=torch.float64, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)

    positions = torch.arange(seq_len)
    cos_sin = rope_cos_sin(positions, 4, dtype=torch.float64)
    mask = sliding_window_mask(seq_len, window)
    if seq_len <= window:
        assert mask is None
    else:
        assert mask is not None and mask.shape == (seq_len, seq_len)

    y_default = block(x_a)
    y_shared = block(x_b, cos_sin=cos_sin, attn_mask=mask)
    torch.testing.assert_close(y_shared, y_default, atol=1e-13, rtol=1e-13)

    y_default.square().sum().backward()
    g_default = {k: p.grad.clone() for k, p in block.named_parameters()}
    block.zero_grad(set_to_none=True)
    y_shared.square().sum().backward()

    torch.testing.assert_close(x_b.grad, x_a.grad, atol=1e-12, rtol=1e-12)
    for k, p in block.named_parameters():
        torch.testing.assert_close(p.grad, g_default[k], atol=1e-12, rtol=1e-12)
