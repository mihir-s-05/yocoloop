"""Compare chunked execution with an independent token-by-token reference."""

import math
from collections import defaultdict

import pytest
import torch

from yocoloop.layers import apply_rope
from yocoloop.model import ARMS, CED, Config


def tiny(arm, chunk=4, window=3):
    torch.manual_seed(28)
    return CED(Config(101, arm=arm, dim=16, heads=2, hidden=32, chunk_size=chunk, window=window))


def unrolled(model, tokens):
    """Re-encode each prefix, select entries directly, and use an explicit per-key softmax."""
    cfg = model.cfg

    def heads(x):
        return x.reshape(x.size(0), x.size(1), cfg.heads, -1).transpose(1, 2)

    def kv(x, pos):
        k, v = x.chunk(2, dim=-1)
        return apply_rope(heads(k), pos), heads(v)

    local = [[] for _ in model.decoder]
    global_entries, memory, enc, dec, logits = [], [], [], [], []
    for i in range(tokens.size(1)):
        position = torch.tensor([i])
        h = model.encoder(model.embedding(tokens[:, : i + 1]))[:, -1:]
        enc.append(h)
        global_entries.append(kv(model.global_kv(h), position))
        z = h
        for r in range(3):
            x = z
            for j, layer in enumerate(model.decoder):
                norm = layer.norm(x)
                if r == 0:
                    local[j].append(kv(layer.local_kv(norm), position))
                query = apply_rope(heads(layer.query(norm)), position)
                scores, values = [], []
                for b, entries in enumerate((global_entries, memory, local[j][-cfg.window :])):
                    if not entries:
                        continue
                    keys, vals = zip(*entries, strict=True)
                    key = torch.cat(keys, dim=2)
                    score = (query @ key.transpose(-2, -1)) / math.sqrt(query.size(-1))
                    score = score + layer.attention.beta[:, b, None, None] - math.log(key.size(2))
                    scores.append(score)
                    values.extend(vals)
                weights = torch.cat(scores, dim=-1).softmax(-1)
                result = weights @ torch.cat(values, dim=2)
                x = x + layer.out(result.transpose(1, 2).flatten(2))
                x = x + layer.ff(x)
            z = x if r == 0 else z + model.gates[r - 1](z).sigmoid() * (x - z)
        dec.append(z)
        logits.append(model.logits(z))
        if (i + 1) % cfg.chunk_size == 0 and cfg.arm != "D":
            if cfg.arm == "G":
                slots = model.decoys.expand(tokens.size(0), -1, -1)
            else:
                source = enc if cfg.arm == "I" else dec
                slots = model.pooler(torch.cat(source[-cfg.chunk_size :], dim=1))
            write = kv(model.summary_kv(slots), position.repeat(cfg.slots))
            memory = [write] if cfg.arm == "E" else memory + [write]
    return torch.cat(logits, dim=1)


@pytest.mark.parametrize(
    "arm,chunk,window",
    [(arm, 4, 3) for arm in ARMS] + [("F", 4, 64), ("F", 16, 64)],
)
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-11), (torch.float32, 1e-5)])
def test_logits_and_gradients_against_unrolled(arm, chunk, window, dtype, tol):
    model = tiny(arm, chunk, window).to(dtype)
    for layer in model.decoder:
        torch.nn.init.uniform_(layer.attention.beta, -0.3, 0.3)
    # Cross the window boundary and end in a partial chunk in both regimes.
    tokens = torch.randint(0, 101, (2, max(2 * chunk, window) + 2))
    ref = unrolled(model, tokens)
    # Loss from the final, incomplete chunk must reach earlier writes.
    ref[:, -1].square().mean().backward()
    expected = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    actual = model(tokens)
    torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)
    actual[:, -1].square().mean().backward()
    for k, p in model.named_parameters():
        torch.testing.assert_close(p.grad, expected[k], rtol=tol, atol=tol, msg=k)
    if arm in ("E", "F", "I"):
        assert sum(p.grad.abs().sum() for p in model.pooler.parameters()) > 0
    with torch.no_grad():
        torch.testing.assert_close(model(tokens, tokenwise=True), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("arm", ARMS)
def test_publication_and_visibility(arm):
    model = tiny(arm).eval()
    cfg = model.cfg
    tokens = torch.arange(11).unsqueeze(0)
    seen = defaultdict(list)
    writes = []
    layer = model.decoder[0]

    def trace(module, args):
        q, keys, _, masks = args
        for row in range(q.size(2)):
            # Compare visible absolute global, historical chunk/slot and local indices.
            end = keys[0].size(2)
            pos = end - q.size(2) + row
            start2 = max(0, pos // cfg.chunk_size - 1) * cfg.slots if arm == "E" else 0
            offsets = [0, start2, end - keys[2].size(2)]
            visible = []
            for mask, start in zip(masks, offsets, strict=True):
                assert mask.dtype == torch.bool
                visible.append((mask[0, row].nonzero().flatten() + start).tolist())
            seen[pos].append(visible)

    layer.attention.register_forward_pre_hook(trace)
    layer.local_kv.register_forward_hook(lambda m, args, out: writes.append(out.size(1)))
    with torch.no_grad():
        context = model(tokens, capture_queries=True)
        assert writes == [4, 4]
        model.replay(context)
    assert writes == [4, 4, 3]
    assert context.summaries.size(2) == {"D": 0, "E": 2}.get(arm, 4)
    parallel = dict(seen)
    for i in range(tokens.size(1)):
        n = i // cfg.chunk_size * cfg.slots
        first = max(0, n - cfg.slots) if arm == "E" else 0
        expected = [
            list(range(i + 1)),
            [] if arm == "D" else list(range(first, n)),
            list(range(max(0, i + 1 - cfg.window), i + 1)),
        ]
        assert seen[i] == [expected] * 3
    # Repeat with individual token publication, including at both chunk boundaries.
    seen.clear()
    writes.clear()
    with torch.no_grad():
        model(tokens, tokenwise=True)
    assert writes == [1] * 11
    assert seen == parallel


@pytest.mark.parametrize("arm", ARMS)
def test_no_future_information(arm):
    model = tiny(arm).double()
    tokens = torch.arange(11).unsqueeze(0)
    logits = model(tokens)
    logits[0, 4].square().sum().backward()
    grad = model.embedding.weight.grad
    assert grad[:5].abs().sum() > 0
    assert torch.count_nonzero(grad[5:]) == 0
    changed = tokens.clone()
    changed[:, 5:] += 20
    with torch.no_grad():
        torch.testing.assert_close(model(tokens)[:, :5], model(changed)[:, :5], rtol=0, atol=0)


def test_all_backbones_and_write_sources_match():
    models = [tiny(a) for a in ARMS]
    for name, tensor in models[0].state_dict().items():
        for other in models[1:]:
            assert torch.equal(other.state_dict()[name], tensor)
    assert all(torch.all(g.bias == -2) for g in models[0].gates)
    assert all(
        torch.equal(t, models[-1].state_dict()[k]) for k, t in models[2].state_dict().items()
    )


@pytest.mark.parametrize("arm", ["F", "I"])
@torch.no_grad()
def test_chunk_origin_changes_only_write_schedule(arm):
    model = tiny(arm).double().eval()
    tokens = torch.arange(9).unsqueeze(0)
    context = model(tokens, chunk_origin=2, capture_queries=True)
    assert context.global_kv.size(2) == 9
    assert context.summaries.size(2) == 2
    assert context.encoded.size(1) == 3
    torch.testing.assert_close(
        model(tokens, chunk_origin=2),
        model(tokens, tokenwise=True, chunk_origin=2),
        rtol=1e-11,
        atol=1e-11,
    )
