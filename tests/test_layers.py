"""Independent exact numeric tests for yocoloop.layers primitives."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from yocoloop.layers import JointAttention, LocalBlock, Pooler, SwiGLU, apply_rope


def _reference_joint_attention_scalar(
    q: torch.Tensor,
    ks: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    vs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    masks: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar reference for joint attention with per-bank length correction."""
    batch, heads, seq_len, head_dim = q.shape
    lengths = [k.shape[2] for k in ks]
    total_keys = sum(lengths)
    offsets = [0, lengths[0], lengths[0] + lengths[1]]

    out = torch.zeros_like(q)
    weights = torch.zeros((batch, heads, seq_len, total_keys), dtype=q.dtype, device=q.device)
    scale = 1.0 / math.sqrt(head_dim)

    for b_idx in range(batch):
        for h_idx in range(heads):
            for t_idx in range(seq_len):
                q_vec = q[b_idx, h_idx, t_idx]  # [D]
                visible_positions: list[int] = []
                visible_logits: list[torch.Tensor] = []
                visible_values: list[torch.Tensor] = []

                for bank in range(3):
                    n_b = lengths[bank]
                    if n_b == 0:
                        continue
                    m_b = masks[bank]
                    mb_row = m_b[0, t_idx] if m_b.shape[0] == 1 else m_b[b_idx, t_idx]
                    vis_idx = [i for i in range(n_b) if bool(mb_row[i].item())]
                    count = len(vis_idx)
                    if count == 0:
                        # Skip empty banks before taking logarithms.
                        continue
                    log_n = math.log(count)
                    beta_hb = beta[h_idx, bank]
                    for i in vis_idx:
                        k_vec = ks[bank][b_idx, h_idx, i]
                        v_vec = vs[bank][b_idx, h_idx, i]
                        logit = torch.dot(q_vec, k_vec) * scale + beta_hb - log_n
                        visible_positions.append(offsets[bank] + i)
                        visible_logits.append(logit)
                        visible_values.append(v_vec)

                if not visible_logits:
                    continue

                logit_vec = torch.stack(visible_logits)
                w_vis = torch.softmax(logit_vec, dim=0)
                for pos, w_i, v_i in zip(visible_positions, w_vis, visible_values, strict=True):
                    weights[b_idx, h_idx, t_idx, pos] = w_i
                    out[b_idx, h_idx, t_idx] += w_i * v_i

    return out, weights


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * weight


# SwiGLU tests


def test_swiglu_shapes_and_exact_fp64():
    torch.manual_seed(11)
    layer = SwiGLU(dim=12, hidden=32).double()

    for shape in [(12,), (3, 12), (2, 5, 12), (2, 3, 4, 12)]:
        x = torch.randn(*shape, dtype=torch.float64)
        y = layer(x)
        assert y.shape == shape
        assert y.dtype == torch.float64

        w_gate, w_up = layer.w_gate_up.weight.chunk(2, dim=0)
        w_down = layer.w_down.weight
        ref = (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
        torch.testing.assert_close(y, ref, atol=1e-13, rtol=1e-13)


def test_swiglu_gradcheck_fp64():
    torch.manual_seed(12)
    layer = SwiGLU(dim=6, hidden=10).double()
    x = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-9)


# RoPE tests


def test_rope_exact_rotation_matrix_and_arbitrary_positions_fp64():
    torch.manual_seed(21)
    B, H, T, D = 2, 3, 5, 8
    x = torch.randn(B, H, T, D, dtype=torch.float64)
    positions = torch.tensor([17, 0, 512, -5, 3], dtype=torch.int64)
    out = apply_rope(x, positions)

    assert out.shape == x.shape
    assert out.dtype == torch.float64

    # Independent explicit 2D rotation per pair (i, i + D//2)
    half = D // 2
    ref = torch.empty_like(x)
    for t_idx in range(T):
        p = float(positions[t_idx].item())
        for i in range(half):
            theta = p / (10000.0 ** (2.0 * i / D))
            c = math.cos(theta)
            s = math.sin(theta)
            x1 = x[:, :, t_idx, i]
            x2 = x[:, :, t_idx, i + half]
            ref[:, :, t_idx, i] = c * x1 - s * x2
            ref[:, :, t_idx, i + half] = s * x1 + c * x2

    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


def test_rope_relative_inner_product_norm_and_additivity_fp64():
    torch.manual_seed(22)
    B, H, T, D = 2, 4, 6, 16
    q = torch.randn(B, H, T, D, dtype=torch.float64)
    k = torch.randn(B, H, T, D, dtype=torch.float64)

    pos_q = torch.tensor([0, 4, 15, 16, 31, 64], dtype=torch.int64)
    pos_k = torch.tensor([1, 2, 10, 16, 40, 60], dtype=torch.int64)
    shift = 317

    q1 = apply_rope(q, pos_q)
    k1 = apply_rope(k, pos_k)
    q2 = apply_rope(q, pos_q + shift)
    k2 = apply_rope(k, pos_k + shift)

    # 1. Norm preservation
    torch.testing.assert_close(q1.norm(dim=-1), q.norm(dim=-1), atol=1e-12, rtol=1e-12)

    # 2. Exact relative-position inner product invariance
    dots1 = torch.matmul(q1, k1.transpose(-2, -1))
    dots2 = torch.matmul(q2, k2.transpose(-2, -1))
    torch.testing.assert_close(dots1, dots2, atol=1e-11, rtol=1e-11)

    # 3. Identity at 0 and group additivity RoPE(RoPE(x, p1), p2) == RoPE(x, p1 + p2)
    zeros = torch.zeros(T, dtype=torch.int32)
    torch.testing.assert_close(apply_rope(q, zeros), q, atol=1e-13, rtol=1e-13)
    p1 = torch.tensor([3, -7, 12, 0, 5, 19], dtype=torch.int64)
    p2 = torch.tensor([8, 7, -2, 11, 4, -9], dtype=torch.int64)
    torch.testing.assert_close(
        apply_rope(apply_rope(q, p1), p2),
        apply_rope(q, p1 + p2),
        atol=1e-12,
        rtol=1e-12,
    )

    # 4. Chunk-parallel vs single-token slice exact match
    full_pos = torch.arange(T, dtype=torch.int64)
    full_rot = apply_rope(q, full_pos)
    for t in range(T):
        single_rot = apply_rope(q[:, :, t : t + 1, :], torch.tensor([t], dtype=torch.int64))
        torch.testing.assert_close(full_rot[:, :, t : t + 1, :], single_rot, atol=1e-13, rtol=1e-13)


def test_rope_empty_and_validation():
    x_empty = torch.randn(2, 2, 0, 8, dtype=torch.float64)
    pos_empty = torch.empty(0, dtype=torch.int64)
    out = apply_rope(x_empty, pos_empty)
    assert out.shape == (2, 2, 0, 8)
    assert out.dtype == torch.float64

    x = torch.randn(1, 2, 3, 8, dtype=torch.float32)
    with pytest.raises(TypeError):
        apply_rope(x, torch.tensor([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError):
        apply_rope(torch.randn(1, 2, 3, 7), torch.arange(3))
    with pytest.raises(ValueError):
        apply_rope(x, torch.arange(4))


# LocalBlock (causal SWA + RoPE) tests


def test_local_block_exact_numeric_reference_fp64():
    torch.manual_seed(31)
    B, T, D, H, hidden, W = 2, 9, 16, 4, 24, 3
    block = LocalBlock(dim=D, heads=H, hidden=hidden, window=W).double()
    x = torch.randn(B, T, D, dtype=torch.float64)
    out = block(x)
    assert out.shape == (B, T, D)
    assert out.dtype == torch.float64

    # Independent manual reference
    h = _reference_rms_norm(x, block.norm1.weight)
    qkv = h @ block.qkv.weight.T
    q, k, v = qkv.view(B, T, 3, H, D // H).unbind(dim=2)
    q = apply_rope(q.transpose(1, 2), torch.arange(T))
    k = apply_rope(k.transpose(1, 2), torch.arange(T))
    v = v.transpose(1, 2)

    attn_ref = torch.zeros_like(q)
    scale = 1.0 / math.sqrt(D // H)
    for t in range(T):
        lo = max(0, t - W + 1)
        scores = (
            torch.matmul(q[:, :, t : t + 1, :], k[:, :, lo : t + 1, :].transpose(-2, -1)) * scale
        )
        probs = torch.softmax(scores, dim=-1)
        attn_ref[:, :, t : t + 1, :] = torch.matmul(probs, v[:, :, lo : t + 1, :])

    x1 = x + attn_ref.transpose(1, 2).reshape(B, T, D) @ block.out_proj.weight.T
    h2 = _reference_rms_norm(x1, block.norm2.weight)
    ref = x1 + block.ffn(h2)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("window", [1, 3, 4, 12])
def test_local_block_swa_causal_and_window_leakage(window: int):
    torch.manual_seed(32 + window)
    B, T, D, H, hidden = 2, 10, 16, 4, 24
    block = LocalBlock(dim=D, heads=H, hidden=hidden, window=window).double()
    x = torch.randn(B, T, D, dtype=torch.float64)
    base_out = block(x)

    # 1. Forward perturbation: changing any future position j > t OR out-of-window j <= t - window
    #    must leave base_out[:, t] strictly unchanged.
    for t in range(T):
        for j in range(T):
            x_pert = x.clone()
            x_pert[:, j, :] += 5.0
            pert_out = block(x_pert)
            diff = (pert_out[:, t, :] - base_out[:, t, :]).abs().max().item()
            in_window = (t - window + 1) <= j <= t
            if not in_window:
                assert diff == 0.0, f"Leakage at t={t} from j={j} with window={window}: diff={diff}"
            else:
                assert diff > 1e-6, f"Expected dependency at t={t} from j={j} with window={window}"

    # 2. Backward leakage check: gradient of out[:, t] w.r.t. x[:, j] must be exactly 0 outside [t-W+1, t]
    for t in [0, T // 2, T - 1]:
        x_req = x.clone().detach().requires_grad_(True)
        y = block(x_req)
        y[:, t, :].sum().backward()
        grad_norms = x_req.grad.abs().amax(dim=(0, 2))  # [T]
        for j in range(T):
            in_window = (t - window + 1) <= j <= t
            if not in_window:
                assert grad_norms[j].item() == 0.0
            else:
                assert grad_norms[j].item() > 1e-8

    # 3. Prefix equivalence (parallel vs incremental)
    for t in range(T):
        prefix_out = block(x[:, : t + 1, :])
        torch.testing.assert_close(prefix_out[:, t, :], base_out[:, t, :], atol=1e-12, rtol=1e-12)


# Pooler tests


@pytest.mark.parametrize("slots,chunk_len", [(1, 1), (2, 4), (2, 16), (4, 8)])
def test_pooler_shapes_content_dependence_and_fp64_reference(slots: int, chunk_len: int):
    torch.manual_seed(41 + slots * 10 + chunk_len)
    B, D, H, hidden = 2, 16, 4, 24
    pooler = Pooler(dim=D, heads=H, hidden=hidden, slots=slots).double()
    x = torch.randn(B, chunk_len, D, dtype=torch.float64)

    out = pooler(x)
    assert out.shape == (B, slots, D)
    assert out.dtype == torch.float64

    # Batch independence
    for b_idx in range(B):
        single = pooler(x[b_idx : b_idx + 1])
        torch.testing.assert_close(single[0], out[b_idx], atol=1e-12, rtol=1e-12)

    # Content dependence
    x_other = x + torch.randn_like(x)
    out_other = pooler(x_other)
    assert (out - out_other).abs().max().item() > 1e-3

    # Distinct slots when slots > 1
    if slots > 1:
        assert (out[:, 0, :] - out[:, 1, :]).abs().max().item() > 1e-3

    # Independent exact 2-layer cross-attention reference
    u = pooler.queries.unsqueeze(0).expand(B, -1, -1)
    scale = 1.0 / math.sqrt(D // H)
    for layer in pooler.layers:
        q_in = _reference_rms_norm(u, layer["norm_q"].weight)
        kv_in = _reference_rms_norm(x, layer["norm_kv"].weight)
        q = (q_in @ layer["q_proj"].weight.T).view(B, slots, H, D // H).transpose(1, 2)
        k, v = (kv_in @ layer["kv_proj"].weight.T).view(B, chunk_len, 2, H, D // H).unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        w = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        attn = torch.matmul(w, v).transpose(1, 2).reshape(B, slots, D)
        u = u + attn @ layer["out_proj"].weight.T
        u = u + layer["ffn"](_reference_rms_norm(u, layer["norm_ffn"].weight))
    ref = _reference_rms_norm(u, pooler.norm_out.weight)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


def test_pooler_gradcheck_and_full_gradient_flow_fp64():
    torch.manual_seed(42)
    B, C, D, H, hidden, s = 2, 4, 8, 2, 12, 2
    pooler = Pooler(dim=D, heads=H, hidden=hidden, slots=s).double()
    x = torch.randn(B, C, D, dtype=torch.float64, requires_grad=True)

    out = pooler(x)
    out.pow(2).sum().backward()
    assert x.grad is not None and not x.grad.isnan().any() and x.grad.abs().max().item() > 0
    for name, p in pooler.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert not p.grad.isnan().any(), f"NaN grad for {name}"
        assert p.grad.abs().max().item() > 0, f"Zero grad for {name}"

    x_gc = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(pooler, (x_gc,), eps=1e-6, atol=1e-9)


# JointAttention tests


def test_joint_attention_parameter_contract():
    attn = JointAttention(heads=6)
    params = dict(attn.named_parameters())
    assert list(params.keys()) == ["beta"]
    assert isinstance(attn.beta, torch.nn.Parameter)
    assert attn.beta.shape == (6, 3)
    assert torch.equal(attn.beta.detach(), torch.zeros(6, 3))


def test_joint_attention_exact_scalar_reference_and_sdpa_agreement():
    torch.manual_seed(51)
    B, H, T, D = 2, 3, 6, 8
    N1, N2, N3 = 7, 4, 5

    attn = JointAttention(heads=H).double()
    with torch.no_grad():
        attn.beta.copy_(
            torch.tensor(
                [[0.3, -0.7, 0.2], [-0.4, 0.9, -0.1], [0.0, 0.5, -0.6]], dtype=torch.float64
            )
        )

    q = torch.randn(B, H, T, D, dtype=torch.float64)
    ks = (
        torch.randn(B, H, N1, D, dtype=torch.float64),
        torch.randn(B, H, N2, D, dtype=torch.float64),
        torch.randn(B, H, N3, D, dtype=torch.float64),
    )
    vs = (
        torch.randn(B, H, N1, D, dtype=torch.float64),
        torch.randn(B, H, N2, D, dtype=torch.float64),
        torch.randn(B, H, N3, D, dtype=torch.float64),
    )

    # Mix [1, T, N_b] and [B, T, N_b] masks, including fully masked Bank 2 rows and partially masked banks
    m1 = torch.ones(1, T, N1, dtype=torch.bool)
    m1[0, 0, 2:] = False
    m1[0, 1, 4:] = False

    m2 = torch.zeros(B, T, N2, dtype=torch.bool)
    m2[0, 2:, :2] = True
    m2[0, 4:, 2:] = True
    m2[1, 3:, :] = True  # batch 0 and batch 1 have different visible Bank 2 counts!

    m3 = torch.zeros(1, T, N3, dtype=torch.bool)
    for t in range(T):
        lo = max(0, min(t, N3 - 1) - 1)
        hi = min(t + 1, N3)
        m3[0, t, lo:hi] = True
    m3[0, 0, :] = False  # Bank 3 completely masked at t=0

    masks = (m1, m2, m3)

    out_sdpa = attn(q, ks, vs, masks)
    out_w, weights = attn(q, ks, vs, masks, return_weights=True)
    ref_out, ref_weights = _reference_joint_attention_scalar(q, ks, vs, masks, attn.beta)

    assert out_sdpa.dtype == torch.float64
    assert out_w.dtype == torch.float64
    assert weights.shape == (B, H, T, N1 + N2 + N3)

    torch.testing.assert_close(out_w, ref_out, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(weights, ref_weights, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out_sdpa, ref_out, atol=1e-12, rtol=1e-12)

    # Also check FP32 SDPA vs explicit agreement
    attn32 = JointAttention(heads=H)
    with torch.no_grad():
        attn32.beta.copy_(attn.beta.float())
    out32_sdpa = attn32(
        q.float(),
        tuple(k.float() for k in ks),
        tuple(v.float() for v in vs),
        masks,
    )
    out32_w, _ = attn32(
        q.float(),
        tuple(k.float() for k in ks),
        tuple(v.float() for v in vs),
        masks,
        return_weights=True,
    )
    assert out32_sdpa.dtype == torch.float32
    torch.testing.assert_close(out32_sdpa, out32_w, atol=1e-5, rtol=1e-5)


def test_joint_attention_calibration_mass_balance_and_recalibration_on_slot_removal():
    """Verify lambda=1 length calibration balances bank mass and recounts after masking."""
    torch.manual_seed(52)
    B, H, T, D = 1, 3, 4, 8
    N1, N2, N3 = 17, 6, 9

    attn = JointAttention(heads=H).double()
    # Zero queries make all dot-product logits identically 0, isolating calibration bias.
    q = torch.zeros(B, H, T, D, dtype=torch.float64)
    ks = (
        torch.randn(B, H, N1, D, dtype=torch.float64),
        torch.randn(B, H, N2, D, dtype=torch.float64),
        torch.randn(B, H, N3, D, dtype=torch.float64),
    )
    vs = (
        torch.randn(B, H, N1, D, dtype=torch.float64),
        torch.randn(B, H, N2, D, dtype=torch.float64),
        torch.randn(B, H, N3, D, dtype=torch.float64),
    )

    m1 = torch.zeros(1, T, N1, dtype=torch.bool)
    m2 = torch.zeros(1, T, N2, dtype=torch.bool)
    m3 = torch.zeros(1, T, N3, dtype=torch.bool)
    # Row 0: all 3 banks non-empty with very different visible counts (17, 2, 7)
    m1[0, 0, :17] = True
    m2[0, 0, :2] = True
    m3[0, 0, :7] = True
    # Row 1: Bank 2 has 4 visible slots -> then we will mask 2 of them in row 2
    m1[0, 1, :10] = True
    m2[0, 1, :4] = True
    m3[0, 1, :0] = False  # Bank 3 completely masked
    # Row 2: Same Bank 1 (10), Bank 2 reduced from 4 visible to 2 visible, Bank 3 masked
    m1[0, 2, :10] = True
    m2[0, 2, [1, 4]] = True
    # Row 3: Bank 1 has 5 visible, Bank 2 completely masked, Bank 3 has 3 visible
    m1[0, 3, :5] = True
    m3[0, 3, :3] = True

    _, w = attn(q, ks, vs, (m1, m2, m3), return_weights=True)
    m_b1 = w[:, :, :, :N1].sum(dim=-1)
    m_b2 = w[:, :, :, N1 : N1 + N2].sum(dim=-1)
    m_b3 = w[:, :, :, N1 + N2 :].sum(dim=-1)

    # With beta=0 and lambda=1, every active bank gets exact equal total mass!
    torch.testing.assert_close(
        m_b1[:, :, 0], torch.full((B, H), 1.0 / 3.0, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b2[:, :, 0], torch.full((B, H), 1.0 / 3.0, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b3[:, :, 0], torch.full((B, H), 1.0 / 3.0, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )

    # Row 1 (4 visible Bank 2 slots) vs Row 2 (2 visible Bank 2 slots after masking 2):
    # Both rows must give exact 0.5 total mass to Bank 2, proving N_2(t) is recounted after masking!
    torch.testing.assert_close(
        m_b1[:, :, 1], torch.full((B, H), 0.5, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b2[:, :, 1], torch.full((B, H), 0.5, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b3[:, :, 1], torch.zeros((B, H), dtype=torch.float64), atol=1e-14, rtol=1e-14
    )

    torch.testing.assert_close(
        m_b1[:, :, 2], torch.full((B, H), 0.5, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b2[:, :, 2], torch.full((B, H), 0.5, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    # Each remaining visible slot in Bank 2 row 2 must have weight 0.25 (vs 0.125 in row 1)
    torch.testing.assert_close(
        w[:, :, 2, N1 + 1], torch.full((B, H), 0.25, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        w[:, :, 2, N1 + 4], torch.full((B, H), 0.25, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        w[:, :, 2, N1 + 0], torch.zeros((B, H), dtype=torch.float64), atol=1e-14, rtol=1e-14
    )

    # Row 3: Bank 2 fully masked -> Bank 1 and Bank 3 each get 0.5
    torch.testing.assert_close(
        m_b1[:, :, 3], torch.full((B, H), 0.5, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b2[:, :, 3], torch.zeros((B, H), dtype=torch.float64), atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        m_b3[:, :, 3], torch.full((B, H), 0.5, dtype=torch.float64), atol=1e-14, rtol=1e-14
    )

    # Now set non-zero per-head beta: per-bank total mass must equal softmax(beta[h]) over active banks!
    beta_vals = torch.tensor(
        [[1.2, -0.5, 0.3], [-0.8, 0.0, 1.5], [0.4, 0.4, -1.0]], dtype=torch.float64
    )
    with torch.no_grad():
        attn.beta.copy_(beta_vals)
    _, w_beta = attn(q, ks, vs, (m1, m2, m3), return_weights=True)

    # Row 0: all 3 banks active -> exact softmax(beta)
    expected_row0 = torch.softmax(beta_vals, dim=-1)  # [H, 3]
    torch.testing.assert_close(
        w_beta[0, :, 0, :N1].sum(dim=-1), expected_row0[:, 0], atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        w_beta[0, :, 0, N1 : N1 + N2].sum(dim=-1), expected_row0[:, 1], atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        w_beta[0, :, 0, N1 + N2 :].sum(dim=-1), expected_row0[:, 2], atol=1e-14, rtol=1e-14
    )

    # Row 3: Bank 1 and Bank 3 active -> exact softmax([beta[:, 0], beta[:, 2]])
    expected_row3 = torch.softmax(beta_vals[:, [0, 2]], dim=-1)  # [H, 2]
    torch.testing.assert_close(
        w_beta[0, :, 3, :N1].sum(dim=-1), expected_row3[:, 0], atol=1e-14, rtol=1e-14
    )
    torch.testing.assert_close(
        w_beta[0, :, 3, N1 : N1 + N2].sum(dim=-1),
        torch.zeros(H, dtype=torch.float64),
        atol=1e-14,
        rtol=1e-14,
    )
    torch.testing.assert_close(
        w_beta[0, :, 3, N1 + N2 :].sum(dim=-1), expected_row3[:, 1], atol=1e-14, rtol=1e-14
    )


def test_joint_attention_empty_bank_and_removed_masked_slots_equivalence():
    """Empty bank (N_b=0) == all-masked bank; physically removing masked slots == keeping them masked."""
    torch.manual_seed(53)
    B, H, T, D = 2, 3, 4, 8
    N1, N2, N3 = 5, 4, 3

    attn_a = JointAttention(heads=H).double()
    attn_b = JointAttention(heads=H).double()
    with torch.no_grad():
        beta_init = torch.randn(H, 3, dtype=torch.float64)
        attn_a.beta.copy_(beta_init)
        attn_b.beta.copy_(beta_init)

    q_base = torch.randn(B, H, T, D, dtype=torch.float64)
    k1_base = torch.randn(B, H, N1, D, dtype=torch.float64)
    v1_base = torch.randn(B, H, N1, D, dtype=torch.float64)
    k2_base = torch.randn(B, H, N2, D, dtype=torch.float64) * 50.0  # large values in masked bank
    v2_base = torch.randn(B, H, N2, D, dtype=torch.float64) * 50.0
    k3_base = torch.randn(B, H, N3, D, dtype=torch.float64)
    v3_base = torch.randn(B, H, N3, D, dtype=torch.float64)

    m1 = torch.ones(B, T, N1, dtype=torch.bool)
    m2_all_false = torch.zeros(B, T, N2, dtype=torch.bool)
    m3 = torch.ones(1, T, N3, dtype=torch.bool)
    m3[0, 0, 1:] = False

    # Case 1: N2=0 empty bank vs N2=4 all-False masked bank (forward + backward)
    q_a = q_base.clone().requires_grad_(True)
    k1_a = k1_base.clone().requires_grad_(True)
    v1_a = v1_base.clone().requires_grad_(True)
    k2_empty = torch.empty(B, H, 0, D, dtype=torch.float64, requires_grad=True)
    v2_empty = torch.empty(B, H, 0, D, dtype=torch.float64, requires_grad=True)
    k3_a = k3_base.clone().requires_grad_(True)
    v3_a = v3_base.clone().requires_grad_(True)
    m2_empty = torch.empty(B, T, 0, dtype=torch.bool)

    out_empty = attn_a(q_a, (k1_a, k2_empty, k3_a), (v1_a, v2_empty, v3_a), (m1, m2_empty, m3))
    out_empty_w, w_empty = attn_a(
        q_a, (k1_a, k2_empty, k3_a), (v1_a, v2_empty, v3_a), (m1, m2_empty, m3), return_weights=True
    )
    assert w_empty.shape == (B, H, T, N1 + N3)
    torch.testing.assert_close(out_empty, out_empty_w, atol=1e-13, rtol=1e-13)

    q_b = q_base.clone().requires_grad_(True)
    k1_b = k1_base.clone().requires_grad_(True)
    v1_b = v1_base.clone().requires_grad_(True)
    k2_b = k2_base.clone().requires_grad_(True)
    v2_b = v2_base.clone().requires_grad_(True)
    k3_b = k3_base.clone().requires_grad_(True)
    v3_b = v3_base.clone().requires_grad_(True)

    out_masked = attn_b(q_b, (k1_b, k2_b, k3_b), (v1_b, v2_b, v3_b), (m1, m2_all_false, m3))
    out_masked_w, w_masked = attn_b(
        q_b, (k1_b, k2_b, k3_b), (v1_b, v2_b, v3_b), (m1, m2_all_false, m3), return_weights=True
    )
    assert w_masked.shape == (B, H, T, N1 + N2 + N3)
    torch.testing.assert_close(out_empty, out_masked, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(out_empty_w, out_masked_w, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(
        w_empty[:, :, :, :N1], w_masked[:, :, :, :N1], atol=1e-13, rtol=1e-13
    )
    torch.testing.assert_close(
        w_masked[:, :, :, N1 : N1 + N2],
        torch.zeros((B, H, T, N2), dtype=torch.float64),
        atol=1e-14,
        rtol=1e-14,
    )
    torch.testing.assert_close(
        w_empty[:, :, :, N1:], w_masked[:, :, :, N1 + N2 :], atol=1e-13, rtol=1e-13
    )

    # Check backward equivalence and zero gradient on empty/masked Bank 2
    grad_out = torch.randn_like(out_empty)
    (out_empty * grad_out).sum().backward()
    (out_masked * grad_out).sum().backward()

    torch.testing.assert_close(q_a.grad, q_b.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k1_a.grad, k1_b.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(v1_a.grad, v1_b.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k3_a.grad, k3_b.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(v3_a.grad, v3_b.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(attn_a.beta.grad, attn_b.beta.grad, atol=1e-12, rtol=1e-12)
    assert attn_a.beta.grad[:, 0].abs().max().item() > 1e-6
    assert attn_a.beta.grad[:, 2].abs().max().item() > 1e-6
    assert torch.equal(attn_a.beta.grad[:, 1], torch.zeros(H, dtype=torch.float64))
    assert torch.equal(attn_b.beta.grad[:, 1], torch.zeros(H, dtype=torch.float64))
    assert torch.equal(k2_b.grad, torch.zeros_like(k2_b))
    assert torch.equal(v2_b.grad, torch.zeros_like(v2_b))

    # Case 2: Physically removing 2 masked slots from Bank 2 (indices 1 and 3 are masked for all rows)
    keep_idx = [0, 2]
    m2_partial = torch.zeros(1, T, N2, dtype=torch.bool)
    m2_partial[0, :, keep_idx] = True
    m2_compact = torch.ones(1, T, len(keep_idx), dtype=torch.bool)

    out_with_masked, w_with_masked = attn_a(
        q_base,
        (k1_base, k2_base, k3_base),
        (v1_base, v2_base, v3_base),
        (m1, m2_partial, m3),
        return_weights=True,
    )
    out_compact, w_compact = attn_a(
        q_base,
        (k1_base, k2_base[:, :, keep_idx, :], k3_base),
        (v1_base, v2_base[:, :, keep_idx, :], v3_base),
        (m1, m2_compact, m3),
        return_weights=True,
    )
    torch.testing.assert_close(out_with_masked, out_compact, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        w_with_masked[:, :, :, [N1 + 0, N1 + 2]],
        w_compact[:, :, :, N1 : N1 + 2],
        atol=1e-12,
        rtol=1e-12,
    )
    torch.testing.assert_close(
        w_with_masked[:, :, :, [N1 + 1, N1 + 3]],
        torch.zeros((B, H, T, 2), dtype=torch.float64),
        atol=1e-14,
        rtol=1e-14,
    )


def test_joint_attention_all_empty_and_all_masked_rows_differentiable():
    torch.manual_seed(54)
    B, H, T, D = 2, 2, 3, 4
    attn = JointAttention(heads=H).double()

    # Case 1: All three banks have N_b = 0
    q = torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True)
    empty_k = tuple(
        torch.empty(B, H, 0, D, dtype=torch.float64, requires_grad=True) for _ in range(3)
    )
    empty_v = tuple(
        torch.empty(B, H, 0, D, dtype=torch.float64, requires_grad=True) for _ in range(3)
    )
    empty_m = tuple(torch.empty(1, T, 0, dtype=torch.bool) for _ in range(3))

    out, w = attn(q, empty_k, empty_v, empty_m, return_weights=True)
    assert out.shape == (B, H, T, D)
    assert w.shape == (B, H, T, 0)
    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert not q.grad.isnan().any()
    assert not attn.beta.grad.isnan().any()

    # Case 2: Non-empty banks, but row t=1 is completely masked across ALL 3 banks
    attn.zero_grad()
    q2 = torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True)
    ks = tuple(torch.randn(B, H, n, D, dtype=torch.float64, requires_grad=True) for n in (3, 2, 2))
    vs = tuple(torch.randn(B, H, n, D, dtype=torch.float64, requires_grad=True) for n in (3, 2, 2))
    masks = (
        torch.tensor([[[True, True, False], [False, False, False], [True, True, True]]]),
        torch.tensor([[[False, False], [False, False], [True, False]]]),
        torch.tensor([[[True, False], [False, False], [False, True]]]),
    )

    out_sdpa = attn(q2, ks, vs, masks)
    out_w, weights = attn(q2, ks, vs, masks, return_weights=True)
    torch.testing.assert_close(out_sdpa, out_w, atol=1e-13, rtol=1e-13)
    assert torch.equal(out_sdpa[:, :, 1, :], torch.zeros((B, H, D), dtype=torch.float64))
    assert torch.equal(weights[:, :, 1, :], torch.zeros((B, H, 7), dtype=torch.float64))

    (out_sdpa.pow(2).sum()).backward()
    assert not q2.grad.isnan().any()
    assert not attn.beta.grad.isnan().any()
    for t_k, t_v in zip(ks, vs, strict=True):
        assert not t_k.grad.isnan().any()
        assert not t_v.grad.isnan().any()
    assert torch.equal(q2.grad[:, :, 1, :], torch.zeros((B, H, D), dtype=torch.float64))


def test_joint_attention_gradcheck_sdpa_and_explicit_fp64():
    torch.manual_seed(55)
    B, H, T, D = 1, 2, 3, 4
    attn = JointAttention(heads=H).double()
    with torch.no_grad():
        attn.beta.copy_(torch.tensor([[0.2, -0.3, 0.1], [-0.1, 0.4, -0.2]], dtype=torch.float64))

    q = torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True)
    k1 = torch.randn(B, H, 3, D, dtype=torch.float64, requires_grad=True)
    k2 = torch.randn(B, H, 2, D, dtype=torch.float64, requires_grad=True)
    k3 = torch.randn(B, H, 2, D, dtype=torch.float64, requires_grad=True)
    v1 = torch.randn(B, H, 3, D, dtype=torch.float64, requires_grad=True)
    v2 = torch.randn(B, H, 2, D, dtype=torch.float64, requires_grad=True)
    v3 = torch.randn(B, H, 2, D, dtype=torch.float64, requires_grad=True)

    # Row 0 has Bank 2 completely masked; row 1 has Bank 2 partially visible; row 2 has all visible
    m1 = torch.tensor([[[True, False, False], [True, True, False], [True, True, True]]])
    m2 = torch.tensor([[[False, False], [True, False], [True, True]]])
    m3 = torch.tensor([[[True, False], [True, True], [False, True]]])
    masks = (m1, m2, m3)

    def fn_sdpa(q_, k1_, k2_, k3_, v1_, v2_, v3_, beta_):
        return torch.func.functional_call(
            attn,
            {"beta": beta_},
            (q_, (k1_, k2_, k3_), (v1_, v2_, v3_), masks),
            {"return_weights": False},
        )

    def fn_explicit(q_, k1_, k2_, k3_, v1_, v2_, v3_, beta_):
        out, _ = torch.func.functional_call(
            attn,
            {"beta": beta_},
            (q_, (k1_, k2_, k3_), (v1_, v2_, v3_), masks),
            {"return_weights": True},
        )
        return out

    beta_in = attn.beta.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        fn_sdpa, (q, k1, k2, k3, v1, v2, v3, beta_in), eps=1e-6, atol=1e-9
    )
    assert torch.autograd.gradcheck(
        fn_explicit, (q, k1, k2, k3, v1, v2, v3, beta_in), eps=1e-6, atol=1e-9
    )

    # Also verify SDPA and explicit produce identical gradients w.r.t. beta and all inputs
    grads_sdpa = torch.autograd.grad(
        fn_sdpa(q, k1, k2, k3, v1, v2, v3, beta_in).pow(2).sum(),
        (q, k1, k2, k3, v1, v2, v3, beta_in),
    )
    grads_exp = torch.autograd.grad(
        fn_explicit(q, k1, k2, k3, v1, v2, v3, beta_in).pow(2).sum(),
        (q, k1, k2, k3, v1, v2, v3, beta_in),
    )
    for g_s, g_e in zip(grads_sdpa, grads_exp, strict=True):
        torch.testing.assert_close(g_s, g_e, atol=1e-12, rtol=1e-12)


def test_joint_attention_chunk_parallel_vs_step_by_step():
    """Compare chunked and tokenwise query execution."""
    torch.manual_seed(56)
    B, H, D = 2, 3, 8
    C, s, W = 4, 2, 3
    # Evaluating chunk 2 (1-indexed token positions t in {5, 6, 7, 8}; chunk 1 completed at t=4 -> 2 slots)
    t_start = C + 1  # 5 (1-indexed)
    n_bank1 = t_start + C - 1  # 8 tokens in Bank 1
    n_bank2 = s * 1  # 2 slots from completed chunk 1
    n_bank3 = t_start + C - 1  # 8 local entries in Bank 3

    attn = JointAttention(heads=H).double()
    with torch.no_grad():
        attn.beta.copy_(torch.randn(H, 3, dtype=torch.float64) * 0.5)

    q_chunk = torch.randn(B, H, C, D, dtype=torch.float64)
    k1 = torch.randn(B, H, n_bank1, D, dtype=torch.float64)
    v1 = torch.randn(B, H, n_bank1, D, dtype=torch.float64)
    k2 = torch.randn(B, H, n_bank2, D, dtype=torch.float64)
    v2 = torch.randn(B, H, n_bank2, D, dtype=torch.float64)
    k3 = torch.randn(B, H, n_bank3, D, dtype=torch.float64)
    v3 = torch.randn(B, H, n_bank3, D, dtype=torch.float64)

    # Visibility masks for chunk tokens t = 5, 6, 7, 8 (1-indexed)
    m1 = torch.zeros(1, C, n_bank1, dtype=torch.bool)
    m2 = torch.ones(1, C, n_bank2, dtype=torch.bool)  # all chunk-2 tokens see chunk-1 summaries
    m3 = torch.zeros(1, C, n_bank3, dtype=torch.bool)
    for idx in range(C):
        t = t_start + idx  # 1-indexed
        m1[0, idx, :t] = True
        lo = max(1, t - W + 1) - 1  # 0-indexed inclusive
        m3[0, idx, lo:t] = True

    out_parallel = attn(q_chunk, (k1, k2, k3), (v1, v2, v3), (m1, m2, m3))

    # One-token-at-a-time execution with only causally available Bank 1 / Bank 3 entries
    step_outputs = []
    for idx in range(C):
        t = t_start + idx
        lo = max(1, t - W + 1) - 1
        step_k1 = k1[:, :, :t, :]
        step_v1 = v1[:, :, :t, :]
        step_k3 = k3[:, :, lo:t, :]
        step_v3 = v3[:, :, lo:t, :]
        step_m1 = torch.ones(1, 1, t, dtype=torch.bool)
        step_m2 = torch.ones(1, 1, n_bank2, dtype=torch.bool)
        step_m3 = torch.ones(1, 1, t - lo, dtype=torch.bool)
        step_out = attn(
            q_chunk[:, :, idx : idx + 1, :],
            (step_k1, k2, step_k3),
            (step_v1, v2, step_v3),
            (step_m1, step_m2, step_m3),
        )
        step_outputs.append(step_out)

    out_sequential = torch.cat(step_outputs, dim=2)
    torch.testing.assert_close(out_parallel, out_sequential, atol=1e-12, rtol=1e-12)
