"""Local attention, summary pooling, and joint attention over memory banks."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "JointAttention",
    "LocalBlock",
    "Pooler",
    "SwiGLU",
    "apply_rope",
    "prepare_masks",
    "rope_cos_sin",
    "sliding_window_mask",
]


def rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    base: float = 10000.0,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rotary `(cos, sin)` tables of shape `[1, 1, T, head_dim // 2]`."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    if positions.ndim != 1:
        raise ValueError(f"Expected 1D positions tensor [T], got shape {tuple(positions.shape)}")
    if positions.is_floating_point() or positions.is_complex() or positions.dtype == torch.bool:
        raise TypeError(f"positions must be an integer tensor, got dtype {positions.dtype}")

    target_device = positions.device if device is None else device
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    seq_len = positions.shape[0]
    half = head_dim // 2
    if seq_len == 0:
        empty = torch.empty((1, 1, 0, half), device=target_device, dtype=compute_dtype)
        return empty, empty

    freq_idx = torch.arange(0, head_dim, 2, device=target_device, dtype=compute_dtype)
    inv_freq = 1.0 / (base ** (freq_idx / head_dim))
    pos = positions.to(device=target_device, dtype=compute_dtype)
    angles = pos[:, None] * inv_freq[None, :]  # [T, half]
    cos = angles.cos().view(1, 1, seq_len, half)
    sin = angles.sin().view(1, 1, seq_len, half)
    return cos, sin


def sliding_window_mask(
    seq_len: int,
    window: int,
    *,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """Return `[T, T]` causal sliding-window bool mask, or `None` when `T <= window`."""
    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}")
    if window <= 0:
        raise ValueError(f"window must be >= 1, got {window}")
    if seq_len <= window:
        return None
    positions = torch.arange(seq_len, device=device)
    diff = positions[:, None] - positions[None, :]
    return (diff >= 0) & (diff < window)


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor | None = None,
    base: float = 10000.0,
    *,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply rotary position embeddings to `x` at arbitrary 1D integer `positions`.

    Args:
        x: Tensor of shape `[B, H, T, head_dim]` with even `head_dim`.
        positions: 1D integer tensor of shape `[T]` with arbitrary absolute positions.
            Optional when precomputed `cos_sin` is provided.
        base: Rotary frequency base.
        cos_sin: Optional precomputed `(cos, sin)` pair from `rope_cos_sin`, each of shape
            `[1, 1, T, head_dim // 2]`.

    Returns:
        Tensor of the same shape and dtype as `x`.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected x with shape [B, H, T, head_dim], got {tuple(x.shape)}")
    _, _, seq_len, head_dim = x.shape
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")

    half = head_dim // 2
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

    if cos_sin is not None:
        if len(cos_sin) != 2:
            raise ValueError(f"Expected cos_sin to be a 2-tuple, got length {len(cos_sin)}")
        cos, sin = cos_sin
        expected_shape = (1, 1, seq_len, half)
        if tuple(cos.shape) != expected_shape or tuple(sin.shape) != expected_shape:
            raise ValueError(
                f"Expected cos and sin with shape {expected_shape}, "
                f"got {tuple(cos.shape)} and {tuple(sin.shape)}"
            )
        if seq_len == 0:
            return x.clone()
        if cos.dtype != compute_dtype or cos.device != x.device:
            cos = cos.to(device=x.device, dtype=compute_dtype)
        if sin.dtype != compute_dtype or sin.device != x.device:
            sin = sin.to(device=x.device, dtype=compute_dtype)
    else:
        if positions is None:
            raise ValueError("Either positions or cos_sin must be provided")
        if positions.ndim != 1:
            raise ValueError(
                f"Expected 1D positions tensor [T], got shape {tuple(positions.shape)}"
            )
        if positions.shape[0] != seq_len:
            raise ValueError(
                f"positions length ({positions.shape[0]}) must match x sequence length ({seq_len})"
            )
        if positions.is_floating_point() or positions.is_complex() or positions.dtype == torch.bool:
            raise TypeError(f"positions must be an integer tensor, got dtype {positions.dtype}")
        if seq_len == 0:
            return x.clone()
        cos, sin = rope_cos_sin(positions, head_dim, base, dtype=x.dtype, device=x.device)

    x_compute = x if x.dtype == compute_dtype else x.to(dtype=compute_dtype)
    # One split also joins both halves in a single backward operation.
    x1, x2 = x_compute.chunk(2, dim=-1)
    rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated if rotated.dtype == x.dtype else rotated.to(dtype=x.dtype)


class SwiGLU(nn.Module):
    """Dense SwiGLU feed-forward network mapping `(..., dim)` to `(..., dim)`."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        if dim <= 0 or hidden <= 0:
            raise ValueError(f"dim and hidden must be positive, got dim={dim}, hidden={hidden}")
        self.dim = dim
        self.hidden = hidden
        self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class LocalBlock(nn.Module):
    """Pre-RMSNorm causal sliding-window self-attention + SwiGLU residual block."""

    def __init__(self, dim: int, heads: int, hidden: int, window: int) -> None:
        super().__init__()
        if dim <= 0 or heads <= 0 or hidden <= 0:
            raise ValueError(
                f"dim, heads, and hidden must be positive, got dim={dim}, heads={heads}, hidden={hidden}"
            )
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        head_dim = dim // heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for rotary embeddings")
        if window <= 0:
            raise ValueError(f"window must be >= 1, got {window}")

        self.dim = dim
        self.heads = heads
        self.head_dim = head_dim
        self.hidden = hidden
        self.window = window

        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = SwiGLU(dim, hidden)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected x with shape [B, T, {self.dim}], got {tuple(x.shape)}")
        batch, seq_len, dim = x.shape
        if seq_len == 0:
            return x + self.ffn(self.norm2(x))

        h = self.norm1(x)
        q, k, v = self.qkv(h).view(batch, seq_len, 3, self.heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        positions = None
        if cos_sin is None:
            positions = torch.arange(seq_len, device=x.device)
            cos_sin = rope_cos_sin(positions, self.head_dim, dtype=x.dtype, device=x.device)
        q = apply_rope(q, cos_sin=cos_sin)
        k = apply_rope(k, cos_sin=cos_sin)

        if attn_mask is not None:
            is_causal = False
        elif seq_len <= self.window:
            is_causal = True
        else:
            if positions is None:
                positions = torch.arange(seq_len, device=x.device)
            diff = positions[:, None] - positions[None, :]
            attn_mask = (diff >= 0) & (diff < self.window)  # [T, T], True = visible
            is_causal = False

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).reshape(batch, seq_len, dim)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class Pooler(nn.Module):
    """2-layer cross-attention pooler compressing `[B, C, D]` to `[B, s, D]`."""

    def __init__(self, dim: int, heads: int, hidden: int, slots: int) -> None:
        super().__init__()
        if dim <= 0 or heads <= 0 or hidden <= 0 or slots <= 0:
            raise ValueError(
                f"dim, heads, hidden, and slots must be positive, "
                f"got dim={dim}, heads={heads}, hidden={hidden}, slots={slots}"
            )
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.hidden = hidden
        self.slots = slots

        self.queries = nn.Parameter(torch.randn(slots, dim) * (dim**-0.5))
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": nn.RMSNorm(dim, eps=1e-6),
                        "norm_kv": nn.RMSNorm(dim, eps=1e-6),
                        "q_proj": nn.Linear(dim, dim, bias=False),
                        "kv_proj": nn.Linear(dim, 2 * dim, bias=False),
                        "out_proj": nn.Linear(dim, dim, bias=False),
                        "norm_ffn": nn.RMSNorm(dim, eps=1e-6),
                        "ffn": SwiGLU(dim, hidden),
                    }
                )
                for _ in range(2)
            ]
        )
        self.norm_out = nn.RMSNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected x with shape [B, C, {self.dim}], got {tuple(x.shape)}")
        batch, chunk_len, dim = x.shape
        if chunk_len <= 0:
            raise ValueError(f"Expected non-empty chunk C >= 1, got C={chunk_len}")

        u = self.queries.unsqueeze(0).expand(batch, -1, -1)  # [B, s, D]
        for layer in self.layers:
            q = (
                layer["q_proj"](layer["norm_q"](u))
                .view(batch, self.slots, self.heads, self.head_dim)
                .transpose(1, 2)
            )
            k, v = (
                layer["kv_proj"](layer["norm_kv"](x))
                .view(batch, chunk_len, 2, self.heads, self.head_dim)
                .unbind(dim=2)
            )
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                is_causal=False,
            )
            attn_out = attn_out.transpose(1, 2).reshape(batch, self.slots, dim)
            u = u + layer["out_proj"](attn_out)
            u = u + layer["ffn"](layer["norm_ffn"](u))

        return self.norm_out(u)


def prepare_masks(
    masks: Sequence[torch.Tensor], *, dtype: torch.dtype, device: torch.device, self_visible=False
):
    """Count visible keys once per span, before applying layer-specific learned biases."""
    batch = max(m.size(0) for m in masks)
    visible = [m.to(device=device).expand(batch, -1, -1) for m in masks]
    counts = torch.stack([m.sum(-1) for m in visible])  # [bank, batch, T]
    blocked = ~torch.cat(visible, -1)[:, None]
    empty = None
    if not self_visible:
        # An empty row goes through SDPA with finite logits and is zeroed afterwards.
        empty = (counts.sum(0) == 0)[:, None, :, None]
        blocked = blocked & ~empty
    log_counts = counts.clamp(min=1).to(dtype).log()[:, :, None, :, None]
    return log_counts, blocked, empty


class JointAttention(nn.Module):
    """Joint single-softmax attention over Bank 1, Bank 2, and Bank 3 with length calibration.

    Applies per-bank logit calibration `beta[h, b] - log(N_b(t))` (fixed lambda=1)
    where `N_b(t)` is the number of visible keys in bank `b` for query position `t`
    after applying visibility masks.
    """

    def __init__(self, heads: int) -> None:
        super().__init__()
        if heads <= 0:
            raise ValueError(f"heads must be positive, got {heads}")
        self.heads = heads
        self.beta = nn.Parameter(torch.zeros(heads, 3))

    def forward(
        self,
        q: torch.Tensor,
        ks: Sequence[torch.Tensor],
        vs: Sequence[torch.Tensor],
        masks: Sequence[torch.Tensor],
        *,
        return_weights: bool = False,
        mask_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        prepared: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]
        | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Only share prepared tensors within one layer's visits to the same span.

        Every visit uses a fresh query. The masks and their counts are shared
        across layers, while local keys, values and biases depend on the layer.
        """
        if q.ndim != 4:
            raise ValueError(f"Expected q with shape [B, H, T, d_head], got {tuple(q.shape)}")
        batch, heads, seq_len, head_dim = q.shape
        if heads != self.heads:
            raise ValueError(f"Expected q with {self.heads} heads, got {heads}")

        if prepared is not None:
            if not isinstance(prepared, list):
                raise TypeError(f"prepared must be a list or None, got {type(prepared).__name__}")
            if len(prepared) > 1:
                raise ValueError(f"prepared must contain at most 1 entry, got {len(prepared)}")

        if prepared:
            k_all, v_all, safe_attn_bias, all_masked = prepared[0]
            if (
                k_all.shape[0] != batch
                or k_all.shape[1] != heads
                or k_all.shape[3] != head_dim
                or safe_attn_bias.shape[2] != seq_len
                or k_all.dtype != q.dtype
                or k_all.device != q.device
            ):
                raise ValueError(
                    f"Prepared attention state is incompatible with q {tuple(q.shape)} "
                    f"(dtype={q.dtype}, device={q.device})"
                )
        else:
            if len(ks) != 3 or len(vs) != 3 or len(masks) != 3:
                raise ValueError(
                    f"ks, vs, and masks must each have length 3 (Bank 1, Bank 2, Bank 3), "
                    f"got {len(ks)}, {len(vs)}, {len(masks)}"
                )

            for b in range(3):
                k_b, v_b, m_b = ks[b], vs[b], masks[b]
                if k_b.ndim != 4 or v_b.ndim != 4:
                    raise ValueError(
                        f"Bank {b + 1} k and v must be 4D [B, H, N_b, d_head], "
                        f"got {tuple(k_b.shape)} and {tuple(v_b.shape)}"
                    )
                if k_b.shape != v_b.shape:
                    raise ValueError(
                        f"Bank {b + 1} k and v shapes must match, "
                        f"got {tuple(k_b.shape)} and {tuple(v_b.shape)}"
                    )
                if k_b.shape[0] != batch or k_b.shape[1] != heads or k_b.shape[3] != head_dim:
                    raise ValueError(
                        f"Bank {b + 1} shape {tuple(k_b.shape)} incompatible with q {tuple(q.shape)}"
                    )
                n_b = k_b.shape[2]
                if m_b.dtype != torch.bool:
                    raise TypeError(f"Bank {b + 1} mask must be bool, got {m_b.dtype}")
                if (
                    m_b.ndim != 3
                    or m_b.shape[0] not in (1, batch)
                    or m_b.shape[1] != seq_len
                    or m_b.shape[2] != n_b
                ):
                    raise ValueError(
                        f"Bank {b + 1} mask must have shape [1 or {batch}, {seq_len}, {n_b}], "
                        f"got {tuple(m_b.shape)}"
                    )

            total_keys = ks[0].shape[2] + ks[1].shape[2] + ks[2].shape[2]
            if seq_len == 0 or total_keys == 0:
                zero_anchor = (self.beta.sum() * 0.0).to(dtype=q.dtype, device=q.device)
                out = q * 0.0 + zero_anchor
                if return_weights:
                    weights = q.new_zeros((batch, heads, seq_len, total_keys))
                    return out, weights
                return out

            if mask_info is None:
                mask_info = prepare_masks(masks, dtype=q.dtype, device=q.device)
            log_counts, blocked, all_masked = mask_info
            beta = self.beta.to(q).T[:, None, :, None, None]
            biases = beta - log_counts
            if all_masked is not None:
                biases = biases.masked_fill(all_masked[None], 0.0)
            active = [i for i, k in enumerate(ks) if k.size(2)]
            if len(active) == 1:
                i = active[0]
                k_all, v_all = ks[i], vs[i]
                attn_bias = biases[i].expand(-1, -1, -1, total_keys)
            else:
                k_all = torch.cat([ks[i] for i in active], dim=2)
                v_all = torch.cat([vs[i] for i in active], dim=2)
                attn_bias = torch.cat(
                    [biases[i].expand(-1, -1, -1, ks[i].size(2)) for i in active], dim=-1
                )
            safe_attn_bias = attn_bias.masked_fill(blocked, float("-inf"))
            if prepared is not None:
                prepared.append((k_all, v_all, safe_attn_bias, all_masked))

        if not return_weights:
            out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=safe_attn_bias,
                dropout_p=0.0,
                is_causal=False,
            )
            return out if all_masked is None else out.masked_fill(all_masked, 0.0)

        scale = 1.0 / math.sqrt(head_dim)
        logits = torch.matmul(q, k_all.transpose(-2, -1)) * scale + safe_attn_bias
        softmax_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        logits_sm = logits if logits.dtype == softmax_dtype else logits.to(softmax_dtype)
        weights = torch.softmax(logits_sm, dim=-1)
        if weights.dtype != q.dtype:
            weights = weights.to(dtype=q.dtype)
        if all_masked is not None:
            weights = weights.masked_fill(all_masked, 0.0)
        out = torch.matmul(weights, v_all)
        return out, weights
