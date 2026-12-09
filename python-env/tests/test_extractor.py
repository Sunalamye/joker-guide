import numpy as np
import torch
from gymnasium import spaces

from joker_env.env import (
    BOSS_BLIND_COUNT,
    CARD_FEATURES,
    CONSUMABLE_FEATURES,
    CONSUMABLE_SLOT_COUNT,
    DECK_FEATURES,
    DECK_TYPE_FEATURES,
    HAND_SIZE,
    HAND_TYPE_COUNT,
    JOKER_ID_SIZE,
    JOKER_SINGLE_FEATURES,
    JOKER_SLOTS,
    SCALAR_COUNT,
    SELECTION_FEATURES,
    SHOP_JOKER_COUNT,
    SHOP_SINGLE_FEATURES,
    STAKE_FEATURES,
    TAG_FEATURES,
    TOTAL_OBS_SIZE,
    VOUCHER_FEATURES,
    _resolve_reset_seed,
)
from joker_env.train_sb3 import JokerFeaturesExtractor, load_joker_vocab_size


def _make_obs_space() -> spaces.Dict:
    return spaces.Dict(
        {
            "scalars": spaces.Box(-np.inf, np.inf, (SCALAR_COUNT,), np.float32),
            "selection_mask": spaces.Box(0.0, 1.0, (SELECTION_FEATURES,), np.float32),
            "hand": spaces.Box(0.0, 1.0, (HAND_SIZE, CARD_FEATURES), np.float32),
            "hand_type": spaces.Box(0.0, 1.0, (HAND_TYPE_COUNT,), np.float32),
            "deck": spaces.Box(0.0, 1.0, (DECK_FEATURES,), np.float32),
            "jokers": spaces.Box(0.0, 1.0, (JOKER_SLOTS, JOKER_SINGLE_FEATURES), np.float32),
            "shop": spaces.Box(0.0, np.inf, (SHOP_JOKER_COUNT, SHOP_SINGLE_FEATURES), np.float32),
            "boss_blind": spaces.Box(0.0, 1.0, (BOSS_BLIND_COUNT,), np.float32),
            "deck_type": spaces.Box(0.0, 1.0, (DECK_TYPE_FEATURES,), np.float32),
            "stake": spaces.Box(0.0, 1.0, (STAKE_FEATURES,), np.float32),
            "vouchers": spaces.Box(0.0, 1.0, (VOUCHER_FEATURES,), np.float32),
            "consumables": spaces.Box(0.0, 1.0, (CONSUMABLE_SLOT_COUNT, CONSUMABLE_FEATURES), np.float32),
            "tags": spaces.Box(0.0, 1.0, (TAG_FEATURES,), np.float32),
        }
    )


def _zero_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    space = _make_obs_space()
    return {k: torch.zeros((batch_size, *v.shape), dtype=torch.float32) for k, v in space.spaces.items()}


def test_obs_dimensions_164_jokers():
    assert JOKER_ID_SIZE == 164
    assert TOTAL_OBS_SIZE == 1654
    assert load_joker_vocab_size() >= 164


def test_extractor_distinguishes_index0_empty_and_high_id_163():
    torch.manual_seed(7)
    ext = JokerFeaturesExtractor(_make_obs_space(), joker_vocab_size=164, embed_dim=32)
    obs = _zero_batch(3)
    # sample 0: empty slot
    # sample 1: JokerId::Joker (index 0)
    obs["jokers"][1, 0, 0] = 1.0
    # sample 2: JokerId::Hallucination (index 163)
    obs["jokers"][2, 0, 163] = 1.0

    out = ext(obs)
    assert ext.features_dim == 690
    assert out.shape == (3, 690)
    assert not torch.allclose(out[0], out[1]), "Index 0 Joker must not collide with empty slot"
    assert not torch.allclose(out[0], out[2]), "High-ID Joker (163) must not be truncated to empty"
    assert not torch.allclose(out[1], out[2])


def test_extractor_preserves_joker_and_shop_slot_order():
    torch.manual_seed(11)
    ext = JokerFeaturesExtractor(_make_obs_space(), joker_vocab_size=164, embed_dim=32)
    obs = _zero_batch(2)
    # Owned order: [Joker 5, Joker 111] vs [Joker 111, Joker 5]
    obs["jokers"][0, 0, 5] = 1.0
    obs["jokers"][0, 1, 111] = 1.0
    obs["jokers"][1, 0, 111] = 1.0
    obs["jokers"][1, 1, 5] = 1.0
    out_joker = ext(obs)
    assert not torch.allclose(out_joker[0], out_joker[1]), "Joker slot order must be preserved"

    # Shop order: slot 0 vs slot 1
    obs2 = _zero_batch(2)
    obs2["shop"][0, 0, 156] = 1.0
    obs2["shop"][0, 0, 164] = 0.4
    obs2["shop"][1, 1, 156] = 1.0
    obs2["shop"][1, 1, 164] = 0.4
    out_shop = ext(obs2)
    assert not torch.allclose(out_shop[0], out_shop[1]), "Shop slot 0 vs slot 1 must be distinguishable"


def test_resolve_reset_seed():
    rng, s = _resolve_reset_seed(None, None)
    assert rng is None and s == 0
    rng1, s1 = _resolve_reset_seed(None, 42)
    rng1, s2 = _resolve_reset_seed(rng1, None)
    assert s1 > 0 and s2 > 0 and s1 != s2
