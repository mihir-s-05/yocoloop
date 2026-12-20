"""Causal encoder-decoder with differentiable caches across chunks."""

from dataclasses import dataclass
from itertools import chain
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .layers import (
    JointAttention,
    LocalBlock,
    Pooler,
    SwiGLU,
    apply_rope,
    prepare_masks,
    rope_cos_sin,
    sliding_window_mask,
)

ARMS = ("D", "E", "F", "G", "I")


@dataclass(frozen=True)
class Config:
    vocab_size: int
    arm: str = "F"
    chunk_size: int = 16
    dim: int = 384
    heads: int = 6
    hidden: int = 1024
    window: int = 64
    slots: int = 2

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"Supported arms are {ARMS}")
        if min(self.dim, self.heads, self.window, self.slots, self.hidden, self.vocab_size) < 1:
            raise ValueError("model dimensions must be positive")
        if self.dim % (2 * self.heads):
            raise ValueError("RoPE requires an even head dimension")
        if self.chunk_size not in (4, 16):
            raise ValueError("chunk_size must be 4 or 16")


class QueryContext(NamedTuple):
    """Encoded queries and the cache state before their first decoder read."""

    encoded: Tensor
    global_kv: Tensor
    summaries: Tensor
    local: tuple[Tensor, ...]


def _heads(x: Tensor, heads: int) -> Tensor:
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


def _kv(x: Tensor, heads: int, cos_sin) -> Tensor:
    """Pack rotated keys and unrotated values as [batch, heads, time, 2*head_dim]."""
    k, v = x.chunk(2, dim=-1)
    keys = apply_rope(_heads(k, heads), cos_sin=cos_sin)
    return torch.cat((keys, _heads(v, heads)), dim=-1)


def visibility(positions: Tensor, total: int, local_size: int, window: int):
    """Absolute zero-based positions, with local keys ending at total-1."""
    keys = torch.arange(total, device=positions.device)
    distance = positions[:, None] - keys[None, :]
    local = distance[:, -local_size:]
    return (distance >= 0).unsqueeze(0), ((local >= 0) & (local < window)).unsqueeze(0)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.norm = nn.RMSNorm(d)
        self.query = nn.Linear(d, d, bias=False)
        self.local_kv = nn.Linear(d, 2 * d, bias=False)
        self.attention = JointAttention(cfg.heads)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.RMSNorm(d), SwiGLU(d, cfg.hidden))

    def publish(self, h, rotary, local):
        fresh = _kv(self.local_kv(h), self.heads, rotary)
        return torch.cat((local, fresh), dim=2) if local.size(2) else fresh

    def forward(self, x, rotary, shared, local, masks, mask_info, *, publish, prepared):
        h = self.norm(x)
        if publish:
            local = self.publish(h, rotary, local)
        q = apply_rope(_heads(self.query(h), self.heads), cos_sin=rotary)
        (k1, v1), (k2, v2) = shared
        k3, v3 = local.chunk(2, dim=-1)
        keys, values = (k1, k2, k3), (v1, v2, v3)
        y = self.attention(q, keys, values, masks, mask_info=mask_info, prepared=prepared)
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.ff(x), local


class CED(nn.Module):
    """One stem, four encoder layers, a four-layer decoder visited three times, one coda."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.embedding = nn.Embedding(cfg.vocab_size, d)
        self.encoder = nn.Sequential(
            *(LocalBlock(d, cfg.heads, cfg.hidden, cfg.window) for _ in range(5))
        )
        self.global_kv = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2 * d, bias=False))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(4))
        self.gates = nn.ModuleList(nn.Linear(d, d) for _ in range(2))
        for gate in self.gates:
            nn.init.constant_(gate.bias, -2.0)
        self.coda = nn.Sequential(nn.RMSNorm(d), SwiGLU(d, cfg.hidden))
        self.readout = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, cfg.vocab_size, bias=False))

        # Construct the shared backbone first to match initial weights across arms.
        if cfg.arm in ("E", "F", "I"):
            self.pooler = Pooler(d, cfg.heads, cfg.hidden, cfg.slots)
        elif cfg.arm == "G":
            self.decoys = nn.Parameter(torch.randn(cfg.slots, d) * 0.02)
        if cfg.arm != "D":
            self.summary_kv = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2 * d, bias=False))

    def _decode(self, h, global_kv, history, local, rotary=None, *, keep=None, publish_through=0):
        """Process a span within one chunk. Only earlier complete summaries are inputs."""
        if publish_through == 1:
            layer = self.decoder[0]
            fresh = layer.publish(layer.norm(h), rotary, local[0])
            return None, (fresh, *local[1:])
        total = global_kv.size(2)
        t = h.size(1)
        positions = torch.arange(total - t, total, device=h.device)
        local_size = local[0].size(2) + t
        global_mask, local_mask = visibility(positions, total, local_size, self.cfg.window)
        if len(history) == 1:
            summaries = history[0]
        else:
            summaries = torch.cat(history, dim=2) if history else global_kv[:, :, :0]
        if keep is None:
            keep = torch.ones(1, summaries.size(2), dtype=torch.bool, device=h.device)
        masks = (global_mask, keep[:, None, :].expand(-1, t, -1), local_mask)
        # Bank 1 always includes the current token, even during interventions.
        mask_info = prepare_masks(masks, dtype=h.dtype, device=h.device, self_visible=True)
        shared = global_kv.chunk(2, dim=-1), summaries.chunk(2, dim=-1)

        z = h
        published = list(local)
        if rotary is None:  # Query replay has no encoder-side table.
            rotary = rope_cos_sin(positions, self.cfg.dim // self.cfg.heads, dtype=h.dtype)
        # Each layer publishes once. Share its prepared tensors across visits,
        # never across chunks, checkpoint recomputations or intervention replays.
        prepared = [None if publish_through else [] for _ in self.decoder]
        for r in range(1 if publish_through else 3):
            x = z
            for i, layer in enumerate(self.decoder):
                if i + 1 == publish_through:
                    published[i] = layer.publish(layer.norm(x), rotary, local[i])
                    return None, tuple(published)
                x, published[i] = layer(
                    x,
                    rotary,
                    shared,
                    published[i],
                    masks,
                    mask_info,
                    publish=(r == 0),
                    prepared=prepared[i],
                )
            if r == 0:
                z = x
            else:
                gate = self.gates[r - 1](z).sigmoid()
                z = z + gate * (x - z)
        return z, tuple(published)

    def _training_chunk(self, h, global_kv, history, local, rotary, *, publish_through=0):
        """Flat tensor boundary for reentrant checkpointing with loss.backward()."""
        # Nested tensors are invisible to reentrant autograd. Pass every prior
        # write explicitly, including the local state for every decoder layer.
        n = len(history)

        def decode(span, bank1, *banks):
            z, published = self._decode(
                span, bank1, banks[:n], banks[n:], rotary, publish_through=publish_through
            )
            return published[:publish_through] if publish_through else (z, *published)

        out = checkpoint(
            decode, h, global_kv, *history, *local, use_reentrant=True, preserve_rng_state=False
        )
        if publish_through:
            return None, out + local[publish_through:]
        return out[0], out[1:]

    def _summarize(self, x: Tensor, slot_rotary) -> Tensor:
        """Pool independent complete chunks, keeping each slot at its chunk's end."""
        b = x.size(0)
        cfg = self.cfg
        if cfg.arm == "G":
            slots = self.decoys.expand(b, x.size(1) // cfg.chunk_size, -1, -1).flatten(1, 2)
        else:
            chunks = x.reshape(-1, cfg.chunk_size, cfg.dim)
            slots = self.pooler(chunks).reshape(b, -1, cfg.dim)
        return _kv(self.summary_kv(slots), cfg.heads, slot_rotary)

    def logits(self, z: Tensor) -> Tensor:
        return self.readout(z + self.coda(z))

    def forward(
        self,
        tokens: Tensor,
        *,
        tokenwise: bool = False,
        checkpoint_chunks: bool | Literal["reentrant"] = True,
        capture_queries: bool = False,
        chunk_origin: int = 0,
        score_last: int | None = None,
    ) -> Tensor | QueryContext:
        """Decode from chunk_origin. Use the default checkpoint mode for autograd.grad."""
        cfg = self.cfg
        c = cfg.chunk_size
        length = tokens.size(1)
        if not length or not 0 <= chunk_origin <= length:
            raise ValueError("expected a nonempty sequence and an in-range chunk origin")
        if capture_queries and (tokenwise or (length - chunk_origin) % c == 0):
            raise ValueError("query replay requires an incomplete final chunk")
        if score_last is not None:
            if capture_queries:
                raise ValueError("cannot combine capture_queries and score_last")
            if (
                isinstance(score_last, bool)
                or not isinstance(score_last, int)
                or not 1 <= score_last <= length
            ):
                raise ValueError("score_last must be an integer in [1, sequence length]")
        keep_from = 0 if score_last is None else length - score_last
        positions = torch.arange(length, device=tokens.device)
        h = self.embedding(tokens)
        rotary = rope_cos_sin(positions, cfg.dim // cfg.heads, dtype=h.dtype)
        mask = sliding_window_mask(length, cfg.window, device=tokens.device)
        for block in self.encoder:
            h = block(h, cos_sin=rotary, attn_mask=mask)
        bank1 = _kv(self.global_kv(h), cfg.heads, rotary)
        empty = bank1[:, :, :0]
        local = (empty,) * len(self.decoder)
        history = ()
        outputs = []
        pending = []
        # Both slots use their chunk's last token. Only include writes with a later reader.
        writes = max(0, (length - chunk_origin - 1) // c)
        if cfg.arm != "D" and writes:
            slot_rotary = tuple(
                table[:, :, chunk_origin + c - 1 : length - 1 : c].repeat_interleave(cfg.slots, 2)
                for table in rotary
            )
            if cfg.arm in ("G", "I"):
                precomputed = self._summarize(h.narrow(1, chunk_origin, writes * c), slot_rotary)

        stride = 1 if tokenwise else c
        # D/G/I have no decoder-to-summary path. Only pass 1 publishes local KV,
        # and each decoder layer can look back at most W-1 more positions. Keep
        # the complete encoder and all G/I summaries, even for skipped spans.
        local_prefix = score_last is not None and not tokenwise and cfg.arm in ("D", "G", "I")
        earliest = keep_from - len(self.decoder) * (cfg.window - 1)
        # Use whole windows rounded up to the chunk grid. Each layer publishes
        # for at least one window before its first attention read, so all layers
        # doing attention share the same mask. Irregular origins use all layers.
        window_span = ((cfg.window + c - 1) // c) * c
        query_start = keep_from // c * c
        checkpointed = (
            checkpoint_chunks and self.training and torch.is_grad_enabled() and not tokenwise
        )
        for start in chain(range(0, chunk_origin, stride), range(chunk_origin, length, stride)):
            end = min(start + stride, chunk_origin if start < chunk_origin else length)
            if local_prefix and end <= earliest:
                continue
            if cfg.arm in ("G", "I") and start > chunk_origin:
                stop = (start - chunk_origin) // c * cfg.slots
                if stop:
                    history = (precomputed.narrow(2, 0, stop),)
            if capture_queries and end == length:
                # Query-local entries depend on the intervention and are rebuilt in replay.
                bank2 = (
                    history[0]
                    if len(history) == 1
                    else (torch.cat(history, dim=2) if history else empty)
                )
                return QueryContext(h[:, start:end], bank1, bank2, local)
            span_rotary = tuple(table.narrow(2, start, end - start) for table in rotary)
            args = (
                h.narrow(1, start, end - start),
                bank1.narrow(2, 0, end),
                history,
                local,
                span_rotary,
            )
            kwargs = {}
            if local_prefix and end <= keep_from:
                skip = (query_start - end) // window_span if chunk_origin == 0 else 0
                kwargs["publish_through"] = len(self.decoder) - skip
            if not checkpointed:
                z, published = self._decode(*args, **kwargs)
            elif checkpoint_chunks == "reentrant":
                z, published = self._training_chunk(*args, **kwargs)
            else:
                z, published = checkpoint(
                    self._decode, *args, **kwargs, use_reentrant=False, preserve_rng_state=False
                )
            if end < length:
                local = tuple(
                    kv.narrow(2, -cfg.window, cfg.window) if kv.size(2) > cfg.window else kv
                    for kv in published
                )
            if end > keep_from:
                outputs.append(z[:, keep_from - start :] if start < keep_from else z)
            if end == length or start < chunk_origin or cfg.arm not in ("E", "F"):
                continue
            pending.append(z)
            if (end - chunk_origin) % c:
                continue
            chunk_states = pending[0] if len(pending) == 1 else torch.cat(pending, dim=1)
            offset = ((end - chunk_origin) // c - 1) * cfg.slots
            phase = tuple(table.narrow(2, offset, cfg.slots) for table in slot_rotary)
            write = self._summarize(chunk_states, phase)
            pending.clear()
            history = (write,) if cfg.arm == "E" else history + (write,)

        tail = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        return self.logits(tail)

    def replay(self, context: QueryContext, keep: Tensor | None = None) -> Tensor:
        """Recompute the final queries from Bank 1 and the original pre-query Bank 3."""
        z, _ = self._decode(
            context.encoded,
            context.global_kv,
            (context.summaries,),
            context.local,
            keep=keep,
        )
        return self.logits(z)
