"""Entity presence, attention routing, layout, and execution compatibility."""

import pytest
import torch
import torch.nn.functional as F

from joker_env.encoder import EMBED_DIMS_SMALL, SchemaEncoder, _EntityAttnLayer
from joker_env.obs_layout import COMPACT_OFFSETS, FIELD_OFFSETS
from joker_env.obs_schema import COMPACT_SIZE, FULL_SIZE, SCHEMA


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_workload():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _set(x, row, name, value, column=0):
    x[row, COMPACT_OFFSETS[name][0] + column] = value


def _observations():
    """Empty, mixed visible/hidden entities, and a smaller inventory."""
    x = torch.zeros(3, COMPACT_SIZE)
    _set(x, 1, "scalars", 0.25)
    _set(x, 1, "hand0.rank", 7)
    _set(x, 1, "hand0.suit", 2)
    _set(x, 1, "hand1.card", 1, 3)  # hidden card: rank/suit intentionally absent
    _set(x, 1, "hand2.rank", 9)
    _set(x, 1, "hand2.suit", 4)
    _set(x, 1, "hand2.card", 0.625)  # Stone still occupies a hand slot
    _set(x, 1, "joker0.id", 1)
    _set(x, 1, "joker1.flags", 1)  # Amber Acorn: identity is hidden
    _set(x, 1, "joker2.id", 150)
    _set(x, 1, "joker2.flags", 1, 1)  # debuffed/expired is not empty
    _set(x, 1, "shop0.joker", 2)  # free item; price is not a presence marker
    _set(x, 1, "shop1.consumable", 52)
    _set(x, 1, "shop2.rank", 5)
    _set(x, 1, "shop2.suit", 1)
    _set(x, 1, "shop3.card", 1, 3)
    _set(x, 1, "consumable0.id", 52)
    _set(x, 1, "pack0.joker", 150)
    _set(x, 1, "pack1.consumable", 1)
    _set(x, 1, "pack2.card", 1, 3)
    _set(x, 1, "pack3.rank", 13)
    _set(x, 1, "pack3.suit", 2)
    _set(x, 2, "hand4.rank", 1)
    _set(x, 2, "hand4.suit", 1)
    _set(x, 2, "joker3.id", 1)  # repeated embedding IDs exercise gradient sums
    _set(x, 2, "shop0.joker", 1)
    _set(x, 2, "pack4.joker", 1)
    _set(x, 2, "shop3.flags", 99, 7)  # price alone must not invent an entity
    return x


def _full(compact):
    x = torch.zeros(compact.shape[0], FULL_SIZE, dtype=compact.dtype)
    for name, kind, width, _ in SCHEMA:
        start = FIELD_OFFSETS[name][0]
        cstart = COMPACT_OFFSETS[name][0]
        if kind == "dense":
            x[:, start : start + width] = compact[:, cstart : cstart + width]
        else:
            ids = compact[:, cstart].long()
            x[:, start : start + width] = F.one_hot(ids, width + 1)[:, 1:].to(x.dtype)
    return x


def _legacy_attention_forward(enc, x):
    """Independent 0.10 flatten/SDPA reference, including unmasked empty slots."""
    parts = [x[:, enc.dense_idx]]
    for vocab, width in zip(enc.vocabs, enc.widths):
        ids = enc.ids(x, vocab, width)
        values = (
            enc.emb[vocab](ids)
            if vocab in enc.emb
            else F.one_hot(ids, width + 1)[..., 1:].to(x.dtype)
        )
        parts.append(values.flatten(1))
    flat = torch.cat(parts, 1)
    keep = flat[:, enc.keep_idx]
    h = (
        torch.cat(
            [enc.ctx_in(keep).unsqueeze(1)]
            + [
                enc.ent_in[g](flat[:, getattr(enc, f"set_{g}")]) for g in enc.set_groups
            ],
            1,
        )
        + enc.pos_emb
    )
    for layer in enc.attn_layers:
        batch, slots, dim = h.shape
        qkv = layer.qkv(layer.ln1(h)).chunk(3, -1)
        q, k, v = [
            z.view(batch, slots, layer.n_heads, layer.head_dim).transpose(1, 2)
            for z in qkv
        ]
        attention = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(batch, slots, dim)
        )
        h = h + layer.proj(attention)
        h = h + layer.ffn(layer.ln2(h))
    h = enc.attn_ln(h)
    parts = [keep, h[:, 0]]
    for g, lo, hi in enc.ent_slices:
        entity = enc.ent_out[g](h[:, lo:hi])
        parts.extend([entity.flatten(1), entity.mean(1)])
    if enc.pad:
        parts.append(x.new_zeros(x.shape[0], enc.pad))
    return torch.cat(parts, 1)


@pytest.mark.parametrize("compact", [False, True])
def test_default_attention_retains_legacy_forward_and_gradients(compact):
    torch.manual_seed(17)
    enc = SchemaEncoder(compact=compact, entity_attention=True, align=64)
    x = _observations()
    if not compact:
        x = _full(x)
    actual, expected = enc(x), _legacy_attention_forward(enc, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weight = torch.linspace(-0.5, 0.7, actual.numel()).reshape_as(actual)
    params = tuple(enc.parameters())
    grads_actual = torch.autograd.grad((actual * weight).sum(), params)
    grads_expected = torch.autograd.grad((expected * weight).sum(), params)
    for got, want in zip(grads_actual, grads_expected):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("deep_sets", [False, True])
def test_presence_keeps_hidden_debuffed_and_all_item_types(compact, deep_sets):
    enc = SchemaEncoder(
        compact=compact,
        deep_sets=deep_sets,
        entity_attention=not deep_sets,
        entity_mask=not deep_sets,
    )
    x = _observations()
    presence = enc.entity_presence(x if compact else _full(x))
    expected = {
        "hand": [True, True, True] + [False] * 9,
        "joker": [True, True, True] + [False] * 5,
        "shop": [True] * 4,
        "consumable": [True, False, False, False],
        "pack": [True, True, True, True, False],
    }
    for g, want in expected.items():
        assert presence[g].dtype == torch.bool
        assert presence[g][1].tolist() == want
        assert not presence[g][0].any()
    assert not presence["shop"][2, 3], "price alone cannot create a shop entity"


@pytest.mark.parametrize("compact", [False, True])
def test_deep_sets_presence_api_keeps_legacy_encoding_and_rng(compact):
    enc = SchemaEncoder(compact=compact, deep_sets=True, align=64)
    x = _observations()
    if not compact:
        x = _full(x)
    parts = [x[:, enc.dense_idx]]
    for vocab, width in zip(enc.vocabs, enc.widths):
        ids = enc.ids(x, vocab, width)
        part = (
            enc.emb[vocab](ids)
            if vocab in enc.emb
            else F.one_hot(ids, width + 1)[..., 1:].to(x.dtype)
        )
        parts.append(part.flatten(1))
    flat = torch.cat(parts, 1)
    parts = [flat[:, enc.keep_idx]]
    for group in enc.set_groups:
        h = enc.phi[group](flat[:, getattr(enc, f"set_{group}")])
        parts.extend([h.flatten(1), h.sum(1)])
    if enc.pad:
        parts.append(x.new_zeros(x.shape[0], enc.pad))
    before = torch.get_rng_state().clone()
    enc.entity_presence(x)
    assert torch.equal(before, torch.get_rng_state())
    assert not any(key.startswith("presence_") for key in enc.state_dict())
    torch.testing.assert_close(enc(x), torch.cat(parts, 1), rtol=0, atol=0)


def test_sdpa_key_mask_matches_attention_to_valid_slots_only():
    torch.manual_seed(41)
    layer = _EntityAttnLayer()
    x = torch.randn(2, 6, 64)
    valid = torch.tensor(
        [
            [True, False, True, False, False, True],
            [True, True, False, False, False, False],
        ]
    )
    actual = layer(x, valid)
    for row in range(x.shape[0]):
        indices = valid[row].nonzero().flatten()
        expected = layer(x[row : row + 1].index_select(1, indices))
        torch.testing.assert_close(
            actual[row : row + 1].index_select(1, indices), expected
        )


@pytest.mark.parametrize(
    "hand_pool,cross", [(False, False), (True, False), (False, True), (True, True)]
)
def test_empty_slots_zero_after_layernorm_projection_and_pooling(hand_pool, cross):
    enc = SchemaEncoder(
        compact=True,
        entity_attention=True,
        entity_mask=True,
        entity_hand_pool=hand_pool,
        entity_cross=cross,
    )
    with torch.no_grad():
        enc.attn_ln.bias.fill_(5)
        for head in enc.ent_out.values():
            head[0].bias.fill_(7)
    features, context, entities, presence = enc.forward_entities(
        torch.zeros(2, COMPACT_SIZE)
    )
    assert torch.isfinite(features).all() and torch.isfinite(context).all()
    for group in enc.set_groups:
        assert not presence[group].any()
        assert torch.count_nonzero(entities[group]) == 0
        for part in ("slots", "pool"):
            lo, hi = enc.feature_slices[f"{group}.{part}"]
            assert torch.count_nonzero(features[:, lo:hi]) == 0
    features.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters()
    )


def test_absent_entity_features_do_not_affect_valid_outputs():
    enc = SchemaEncoder(compact=True, entity_attention=True, entity_mask=True)
    x = _observations()[1:2]
    changed = x.clone()
    _set(changed, 0, "joker7.value", 1000)
    _set(changed, 0, "hand11.aux", -1000)
    torch.testing.assert_close(enc(changed), enc(x), rtol=0, atol=0)


def test_pool_uses_present_count_and_returned_tokens_match_original_slots():
    enc = SchemaEncoder(compact=True, entity_attention=True, entity_mask=True)
    x = _observations()
    features, _, entities, presence = enc.forward_entities(x)
    for group in enc.set_groups:
        slots = enc.ent_out[group](entities[group]) * presence[group].unsqueeze(-1)
        lo, hi = enc.feature_slices[f"{group}.slots"]
        torch.testing.assert_close(features[:, lo:hi], slots.flatten(1))
        lo, hi = enc.feature_slices[f"{group}.pool"]
        for row in range(x.shape[0]):
            indices = presence[group][row].nonzero().flatten()
            want = (
                slots[row].index_select(0, indices).mean(0)
                if len(indices)
                else torch.zeros(slots.shape[-1])
            )
            torch.testing.assert_close(features[row, lo:hi], want)


@pytest.mark.parametrize("hand_pool", [False, True])
def test_cross_queries_do_not_become_inventory_keys(hand_pool):
    torch.manual_seed(3)
    enc = SchemaEncoder(
        compact=True,
        entity_attention=True,
        entity_mask=True,
        entity_cross=True,
        entity_hand_pool=hand_pool,
    )
    x = _observations()[1:2]
    changed = x.clone()
    _set(changed, 0, "shop0.joker", 87)
    _, context, entities, _ = enc.forward_entities(x)
    _, next_context, next_entities, _ = enc.forward_entities(changed)
    torch.testing.assert_close(context, next_context, rtol=0, atol=0)
    for group in ("hand", "joker", "consumable", "pack"):
        torch.testing.assert_close(
            entities[group], next_entities[group], rtol=0, atol=0
        )
    assert not torch.allclose(entities["shop"], next_entities["shop"])
    changed = x.clone()
    _set(changed, 0, "joker0.id", 87)
    _, _, next_entities, _ = enc.forward_entities(changed)
    assert not torch.allclose(entities["shop"], next_entities["shop"])


@pytest.mark.parametrize("hand_pool", [False, True])
def test_cross_memory_keeps_context_and_inventory_in_original_order(hand_pool):
    enc = SchemaEncoder(
        compact=True,
        entity_attention=True,
        entity_mask=True,
        entity_cross=True,
        entity_hand_pool=hand_pool,
    )
    # Schema order: CTX, hand, joker, shop, consumable, pack.
    expected = (
        list(range(10)) + list(range(14, 18))
        if hand_pool
        else list(range(21)) + list(range(25, 29))
    )
    assert enc.attn_context_idx.tolist() == expected
    assert enc.attention_key_count == (14 if hand_pool else 25)


def test_hand_pool_restores_each_slot_when_attention_is_identity():
    torch.manual_seed(19)
    plain = SchemaEncoder(compact=True, entity_attention=True, entity_mask=True)
    pooled = SchemaEncoder(
        compact=True, entity_attention=True, entity_mask=True, entity_hand_pool=True
    )
    with torch.no_grad():
        for layer in plain.attn_layers:
            layer.proj.weight.zero_()
            layer.proj.bias.zero_()
            layer.ffn[-1].weight.zero_()
            layer.ffn[-1].bias.zero_()
    pooled.load_state_dict(plain.state_dict())
    assert (plain.attention_token_count, pooled.attention_token_count) == (34, 23)
    actual = pooled.forward_entities(_observations())
    expected = plain.forward_entities(_observations())
    torch.testing.assert_close(actual[0], expected[0])
    assert actual[2]["hand"].shape == (3, 12, 64)
    for group in plain.set_groups:
        torch.testing.assert_close(actual[2][group], expected[2][group])
    assert not torch.allclose(actual[2]["hand"][1, 0], actual[2]["hand"][1, 2])


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(
    "masked,pooled,cross,small",
    [
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, True, True, True),
    ],
)
def test_direct_inputs_match_flat_forward_and_repeated_id_gradients(
    compact, masked, pooled, cross, small
):
    torch.manual_seed(29)
    kw = dict(
        compact=compact,
        entity_attention=True,
        entity_mask=masked,
        entity_hand_pool=pooled,
        entity_cross=cross,
        align=64,
        embed_dims=EMBED_DIMS_SMALL if small else None,
    )
    flat, direct = SchemaEncoder(**kw), SchemaEncoder(**kw, entity_direct=True)
    direct.load_state_dict(flat.state_dict(), strict=True)
    x = _observations()
    if not compact:
        x = _full(x)
    x.requires_grad_(True)
    y, z = flat(x), direct(x)
    torch.testing.assert_close(y, z, rtol=0, atol=0)
    weight = torch.linspace(-0.8, 0.3, y.numel()).reshape_as(y)
    yp = tuple(flat.parameters())
    zp = tuple(direct.parameters())
    yg = torch.autograd.grad((y * weight).sum(), (x, *yp))
    zg = torch.autograd.grad((z * weight).sum(), (x, *zp))
    for got, want in zip(zg, yg):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "hand_pool,cross,direct", [(False, False, False), (True, True, True)]
)
def test_full_and_compact_new_paths_share_weights_and_outputs(hand_pool, cross, direct):
    kw = dict(
        entity_attention=True,
        entity_mask=True,
        entity_hand_pool=hand_pool,
        entity_cross=cross,
        entity_direct=direct,
    )
    full, compact = SchemaEncoder(**kw), SchemaEncoder(compact=True, **kw)
    compact.load_state_dict(full.state_dict(), strict=True)
    x = _observations()
    actual, expected = full.forward_entities(_full(x)), compact.forward_entities(x)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    for g in full.set_groups:
        torch.testing.assert_close(actual[2][g], expected[2][g], rtol=0, atol=0)
        assert torch.equal(actual[3][g], expected[3][g])


def test_autocast_keeps_attention_tokens_in_requested_dtype():
    enc = SchemaEncoder(
        compact=True,
        entity_attention=True,
        entity_mask=True,
        entity_hand_pool=True,
        entity_cross=True,
        entity_direct=True,
    )
    dtypes = []
    hooks = [
        layer.register_forward_pre_hook(lambda _, args: dtypes.append(args[0].dtype))
        for layer in enc.attn_layers
    ]
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            features, context, entities, _ = enc.forward_entities(_observations())
        assert dtypes == [torch.bfloat16] * len(enc.attn_layers)
        assert context.dtype == torch.bfloat16
        assert all(v.dtype == torch.bfloat16 for v in entities.values())
        assert torch.isfinite(features).all()
        features.square().mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in enc.parameters()
        )
    finally:
        for hook in hooks:
            hook.remove()


def test_fullgraph_compilation_accepts_changing_presence_without_stale_tensors():
    enc = SchemaEncoder(
        compact=True,
        entity_attention=True,
        entity_mask=True,
        entity_hand_pool=True,
        entity_cross=True,
        entity_direct=True,
    )
    compiled = torch.compile(enc.forward_entities, backend="aot_eager", fullgraph=True)
    for x in (_observations(), _observations().flip(0), torch.zeros(3, COMPACT_SIZE)):
        got, want = compiled(x), enc.forward_entities(x)
        torch.testing.assert_close(got[0], want[0])
        for g in enc.set_groups:
            torch.testing.assert_close(got[2][g], want[2][g])
            assert torch.equal(got[3][g], want[3][g])
    compiled(_observations())[0].square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters()
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"entity_mask": True},
        {"entity_hand_pool": True},
        {"entity_cross": True},
        {"entity_direct": True},
        {"entity_attention": True, "entity_hand_pool": True},
        {"entity_attention": True, "entity_cross": True},
        {"entity_attention": True, "deep_sets": True},
    ],
)
def test_invalid_architecture_combinations_fail_fast(kw):
    with pytest.raises(ValueError):
        SchemaEncoder(**kw)


def test_entity_api_rejects_plain_encoder():
    enc = SchemaEncoder(compact=True)
    with pytest.raises(ValueError, match="entity_attention"):
        enc.forward_entities(_observations())
    with pytest.raises(ValueError, match="entity_attention"):
        enc.entity_presence(_observations())
