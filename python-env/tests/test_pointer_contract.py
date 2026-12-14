"""Entity/action alignment, legal masks and policy gradients for all pointer heads."""

import math

import pytest
import torch

from joker_env.fast_ppo import ActorCritic, N_HEADS
from joker_env.obs_layout import (
    ACTION_MASK_SIZE,
    ACTION_PARAM_SIZES,
    COMPACT_OFFSETS,
    MASK_OFFSETS,
    PARAM_COLUMN,
)
from joker_env.obs_schema import (
    ACTION_TYPE_BUY_JOKER,
    ACTION_TYPE_PICK_PACK_CARD,
    ACTION_TYPE_SELL_CONSUMABLE,
    ACTION_TYPE_SELL_JOKER,
    ACTION_TYPE_USE_CONSUMABLE,
    COMPACT_SIZE,
    CONSUMABLE_SLOT_COUNT,
    JOKER_SLOTS,
    PACK_SLOTS,
    SHOP_JOKER_COUNT,
)

# Expected mapping comes from the generated engine action constants, independently
# of ActorCritic.pointer_groups. use/sell_c intentionally share one entity group.
POINTERS = {
    "buy": (ACTION_TYPE_BUY_JOKER, "shop", SHOP_JOKER_COUNT),
    "sell": (ACTION_TYPE_SELL_JOKER, "joker", JOKER_SLOTS),
    "pick": (ACTION_TYPE_PICK_PACK_CARD, "pack", PACK_SLOTS),
    "use": (ACTION_TYPE_USE_CONSUMABLE, "consumable", CONSUMABLE_SLOT_COUNT),
    "sell_c": (ACTION_TYPE_SELL_CONSUMABLE, "consumable", CONSUMABLE_SLOT_COUNT),
}


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_workload():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _observations():
    x = torch.zeros(2, COMPACT_SIZE)
    for row in range(2):
        x[row, COMPACT_OFFSETS["scalars"][0]] = (row + 1) * 0.25
        for group, field, count in (
            ("joker", "id", JOKER_SLOTS),
            ("shop", "joker", SHOP_JOKER_COUNT),
            ("pack", "joker", PACK_SLOTS),
            ("consumable", "id", CONSUMABLE_SLOT_COUNT),
        ):
            for slot in range(count):
                x[row, COMPACT_OFFSETS[f"{group}{slot}.{field}"][0]] = slot + row + 1
        for slot in range(3):
            x[row, COMPACT_OFFSETS[f"hand{slot}.rank"][0]] = slot + row + 1
            x[row, COMPACT_OFFSETS[f"hand{slot}.suit"][0]] = slot % 4 + 1
    return x


def _model(**options):
    with torch.random.fork_rng():
        torch.manual_seed(419)
        return ActorCritic(
            [16],
            compact=True,
            entity_attention=True,
            entity_mask=True,
            pointer_head=True,
            **options,
        )


@pytest.mark.parametrize("name", POINTERS)
def test_each_pointer_uses_context_and_preserves_engine_slot_order(name, monkeypatch):
    model = _model()
    obs = _observations()
    f, context, entities, presence = model.encoder.forward_entities(obs)
    f = f.detach()
    context = torch.zeros_like(context)
    context[:, 0] = torch.tensor([1.0, 2.0])
    context[:, 1] = torch.tensor([-1.0, 0.5])
    entities = {group: torch.zeros_like(h) for group, h in entities.items()}
    for i, group in enumerate(("hand", "joker", "shop", "consumable", "pack")):
        count = entities[group].shape[1]
        slots = torch.arange(count).float()
        entities[group][:, :, 0] = 10 * (i + 1) + slots
        entities[group][:, :, 1] = slots.square() / 4
    # Distinct per-head queries reveal accidental use/sell_c query sharing.
    for i, pointer_name in enumerate(POINTERS, 1):
        with torch.no_grad():
            query = model.pointer_queries[pointer_name]
            query.weight.zero_()
            query.bias.zero_()
            query.weight[0, 0] = i / 8
            query.weight[1, 1] = -i / 4
            query.bias[0] = i / 2
    monkeypatch.setattr(
        model.encoder, "forward_entities", lambda _obs: (f, context, entities, presence)
    )
    logits, value = model._trunk(obs)
    action, group, count = POINTERS[name]
    column = PARAM_COLUMN[action]
    i = list(POINTERS).index(name) + 1
    q0 = context[:, 0] * (i / 8) + i / 2
    q1 = context[:, 1] * (-i / 4)
    expected = (
        entities[group][:, :, 0] * q0[:, None] + entities[group][:, :, 1] * q1[:, None]
    ) / math.sqrt(context.shape[-1])
    torch.testing.assert_close(logits[:, column, :count], expected, rtol=0, atol=0)
    assert torch.count_nonzero(logits[:, column, count:]) == 0

    # Flip a group, keeping the shared feature vector fixed. Both consumable
    # heads must follow the flip; unrelated types, hand selectors and value do not.
    entities[group] = entities[group].flip(1)
    flipped, after_value = model._trunk(obs)
    affected = {
        PARAM_COLUMN[action] for action, g, _ in POINTERS.values() if g == group
    }
    for other in range(N_HEADS):
        if other in affected:
            width = ACTION_PARAM_SIZES[other]
            torch.testing.assert_close(
                flipped[:, other, :width],
                logits[:, other, :width].flip(1),
                rtol=0,
                atol=0,
            )
        else:
            torch.testing.assert_close(
                flipped[:, other], logits[:, other], rtol=0, atol=0
            )
    torch.testing.assert_close(after_value, value, rtol=0, atol=0)

    # Changing the context changes scores by the known query coefficient.
    context[:, 0] += 1.0
    contextual, _ = model._trunk(obs)
    want_delta = entities[group][:, :, 0] * (i / 8) / math.sqrt(context.shape[-1])
    torch.testing.assert_close(
        contextual[:, column, :count] - flipped[:, column, :count],
        want_delta,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("name", POINTERS)
def test_each_pointer_obeys_action_mask_and_inactive_head_contract(name):
    model = _model(entity_hand_pool=True, entity_cross=True, entity_direct=True)
    obs = _observations()
    action, _, count = POINTERS[name]
    column, offset = PARAM_COLUMN[action], MASK_OFFSETS[name]
    mask = torch.ones(len(obs), ACTION_MASK_SIZE, dtype=torch.bool)
    mask[:, offset : offset + count] = False
    chosen = count - 2
    mask[:, offset + chosen] = True
    dist = model.policy(obs, mask)
    probabilities = dist.log_p[:, column].exp()
    assert torch.equal(dist.mode()[:, column], torch.full((len(obs),), chosen))
    assert torch.equal(probabilities[:, chosen], torch.ones(len(obs)))
    forbidden = torch.ones(probabilities.shape[1], dtype=torch.bool)
    forbidden[chosen] = False
    assert torch.count_nonzero(probabilities[:, forbidden]) == 0

    mask[:, offset : offset + count] = False
    inactive = model.policy(obs, mask)
    actions = torch.zeros(len(obs), N_HEADS, dtype=torch.long)
    assert torch.count_nonzero(inactive.active[:, column]) == 0
    assert torch.count_nonzero(inactive.log_prob_heads(actions)[:, column]) == 0
    assert torch.count_nonzero(inactive.entropy_heads()[:, column]) == 0
    assert torch.isfinite(inactive.log_p).all()


@pytest.mark.parametrize(
    "optimized", [False, True], ids=["self-attention", "pooled-cross"]
)
@pytest.mark.parametrize("name", POINTERS)
def test_pointer_policy_gradient_reaches_query_and_entity_encoder(name, optimized):
    model = _model(
        entity_hand_pool=optimized, entity_cross=optimized, entity_direct=optimized
    )
    obs = _observations()
    mask = torch.ones(len(obs), ACTION_MASK_SIZE, dtype=torch.bool)
    action, group, _ = POINTERS[name]
    column = PARAM_COLUMN[action]
    actions = torch.zeros(len(obs), N_HEADS, dtype=torch.long)
    actions[:, 0] = action
    actions[:, column] = torch.tensor([0, 1])
    dist = model.policy(obs, mask)
    # Isolate this conditional action head's likelihood, not the action-type MLP.
    loss = -dist.log_prob_heads(actions)[:, column].mean()
    loss.backward()
    for parameter in (
        model.pointer_queries[name].weight,
        model.pointer_queries[name].bias,
        model.encoder.ent_in[group].weight,
        model.encoder.ctx_in.weight,
        model.encoder.attn_layers[0].qkv.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    for other, query in model.pointer_queries.items():
        if other != name:
            assert all(
                p.grad is None or torch.count_nonzero(p.grad) == 0
                for p in query.parameters()
            )
    assert all(
        p.grad is None or torch.count_nonzero(p.grad) == 0
        for p in model.action_head.parameters()
    ), "Pointer likelihood must not quietly fall back to the flat action head"


@pytest.mark.parametrize("name", POINTERS)
def test_pointer_likelihood_keeps_context_and_slot_gradient_branches(name, monkeypatch):
    model = _model()
    obs = _observations()
    features, context, entities, presence = model.encoder.forward_entities(obs)
    context = context.detach().requires_grad_()
    entities = {g: h.detach().requires_grad_() for g, h in entities.items()}
    monkeypatch.setattr(
        model.encoder,
        "forward_entities",
        lambda _obs: (features.detach(), context, entities, presence),
    )
    mask = torch.ones(len(obs), ACTION_MASK_SIZE, dtype=torch.bool)
    action, group, _ = POINTERS[name]
    column = PARAM_COLUMN[action]
    actions = torch.zeros(len(obs), N_HEADS, dtype=torch.long)
    actions[:, 0] = action
    actions[:, column] = 1
    dist = model.policy(obs, mask)
    (-dist.log_prob_heads(actions)[:, column].mean()).backward()
    # End-to-end encoder gradients alone cannot catch a detached slot branch:
    # the same encoder also feeds context. Independent leaves test both routes.
    for leaf in (context, entities[group]):
        assert leaf.grad is not None
        assert torch.isfinite(leaf.grad).all()
        assert torch.count_nonzero(leaf.grad) > 0
