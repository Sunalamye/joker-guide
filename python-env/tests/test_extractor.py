"""0.3 觀測版面：Python 端的版面、Dict 觀測與特徵編碼器"""
import numpy as np
import torch

from joker_env.encoder import SchemaEncoder
from joker_env.env import TOTAL_OBS_SIZE, _resolve_reset_seed, dict_observation_space
from joker_env.obs_layout import (
    ACTION_MASK_SIZE,
    ACTION_PARAM_SIZES,
    COMPACT_OFFSETS,
    FIELD_OFFSETS,
    GROUPS,
    MASK_OFFSETS,
    join_observation,
    parse_action,
    split_observation,
)
from joker_env.obs_schema import (
    ACTION_TYPE_COUNT,
    ACTION_TYPE_BUY_VOUCHER,
    ACTION_TYPE_PICK_PACK_CARD,
    ACTION_TYPE_SELECT,
    ACTION_TYPE_SELL_CONSUMABLE,
    COMPACT_SIZE,
    FULL_SIZE,
    HAND_SIZE,
    JOKER_SLOTS,
    SCHEMA,
)
from joker_env.train_sb3 import JokerFeaturesExtractor


def test_sizes_match_the_engine_release():
    assert TOTAL_OBS_SIZE == FULL_SIZE == 4343
    assert COMPACT_SIZE == 608
    assert ACTION_MASK_SIZE == 77
    assert ACTION_PARAM_SIZES == [18, *([2] * 12), 3, 4, 8, 1, 1, 4, 3, 2, 5, 4]
    assert (HAND_SIZE, JOKER_SLOTS) == (12, 8)
    # 與 Rust mask_offsets 相同
    assert MASK_OFFSETS == {
        "types": 0, "select": 18, "blind": 42, "buy": 45, "sell": 49, "reroll": 57, "skip": 58,
        "use": 59, "voucher": 63, "pack": 66, "pick": 68, "sell_c": 73,
    }


def test_split_and_join_round_trip():
    x = np.arange(FULL_SIZE, dtype=np.float32)
    d = split_observation(x)
    assert list(d) == list(GROUPS)
    assert d["hand"].shape == (HAND_SIZE, 26) and d["joker"].shape == (JOKER_SLOTS, 163)
    np.testing.assert_array_equal(join_observation(d), x)
    space = dict_observation_space()
    assert all(space[g].shape == d[g].shape for g in GROUPS)
    # torch、含 batch 維
    t = {k: torch.as_tensor(np.stack([v, v])) for k, v in d.items()}
    assert torch.equal(join_observation(t)[1], torch.as_tensor(x))


def test_parse_action_reads_the_right_head():
    a = np.zeros(len(ACTION_PARAM_SIZES), dtype=int)
    a[0] = ACTION_TYPE_SELECT
    a[1], a[12] = 1, 1
    assert parse_action(a) == (ACTION_TYPE_SELECT, 1 | (1 << 11))
    a[:] = 0
    a[0], a[19] = ACTION_TYPE_BUY_VOUCHER, 2
    assert parse_action(a) == (ACTION_TYPE_BUY_VOUCHER, 2)
    a[0], a[21] = ACTION_TYPE_PICK_PACK_CARD, 4
    assert parse_action(a) == (ACTION_TYPE_PICK_PACK_CARD, 4)
    a[0], a[22] = ACTION_TYPE_SELL_CONSUMABLE, 3
    assert parse_action(a) == (ACTION_TYPE_SELL_CONSUMABLE, 3)


def _random_full(rng, b):
    """合法的完整觀測：dense 隨機，每個 id 欄位一半機率空、一半機率是 one-hot"""
    x = np.zeros((b, FULL_SIZE), dtype=np.float32)
    c = np.zeros((b, COMPACT_SIZE), dtype=np.float32)
    for name, kind, w, _ in SCHEMA:
        o, _ = FIELD_OFFSETS[name]
        co, _ = COMPACT_OFFSETS[name]
        if kind == "dense":
            v = rng.random((b, w)).astype(np.float32)
            x[:, o : o + w] = v
            c[:, co : co + w] = v
        else:
            ids = rng.integers(0, w + 1, b) * (rng.random(b) < 0.5)
            for i, k in enumerate(ids):
                if k:
                    x[i, o + k - 1] = 1.0
            c[:, co] = ids
    return x, c


def test_full_and_compact_encoders_agree():
    rng = np.random.default_rng(0)
    full, comp = _random_full(rng, 16)
    ef, ec = SchemaEncoder(compact=False), SchemaEncoder(compact=True)
    ec.load_state_dict(ef.state_dict())
    assert ef.out_dim == ec.out_dim
    with torch.no_grad():
        assert torch.equal(ef(torch.as_tensor(full)), ec(torch.as_tensor(comp)))


def test_empty_slot_differs_from_id_zero_and_slot_order_matters():
    torch.manual_seed(7)
    ext = JokerFeaturesExtractor(dict_observation_space())
    x = np.zeros((4, FULL_SIZE), dtype=np.float32)
    j0, _ = FIELD_OFFSETS["joker0.id"]
    j1, _ = FIELD_OFFSETS["joker1.id"]
    x[1, j0 + 0] = 1.0  # 第 0 號 Joker 在第 0 格
    x[2, j0 + 5] = 1.0  # [5, 111]
    x[2, j1 + 111] = 1.0
    x[3, j0 + 111] = 1.0  # [111, 5]
    x[3, j1 + 5] = 1.0
    batch = {k: torch.as_tensor(np.stack([split_observation(r)[k] for r in x])) for k in GROUPS}
    out = ext(batch)
    assert out.shape == (4, ext.features_dim)
    assert not torch.allclose(out[0], out[1]), "Joker 0 must not collide with an empty slot"
    assert not torch.allclose(out[2], out[3]), "Joker slot order must be preserved"


def test_resolve_reset_seed():
    rng, s = _resolve_reset_seed(None, None)
    assert rng is None and s == 0
    rng1, s1 = _resolve_reset_seed(None, 42)
    rng1, s2 = _resolve_reset_seed(rng1, None)
    assert s1 > 0 and s2 > 0 and s1 != s2


def test_generated_schema_matches_joker_core():
    import pytest

    jc = pytest.importorskip("joker_core")
    assert [tuple(f) for f in jc.OBS_SCHEMA] == [tuple(f) for f in SCHEMA]
    assert (jc.OBS_SIZE, jc.COMPACT_OBS_SIZE, jc.ACTION_MASK_SIZE) == (FULL_SIZE, COMPACT_SIZE, ACTION_MASK_SIZE)
    assert (jc.HAND_SLOTS, jc.JOKER_SLOTS) == (HAND_SIZE, JOKER_SLOTS)
    from joker_env.obs_schema import ENGINE_VERSION

    assert jc.ENGINE_VERSION == ENGINE_VERSION


def test_group_shapes_follow_the_schema():
    from joker_env.obs_layout import group_shape

    assert group_shape("scalars") == (34,)
    assert group_shape("open_pack") == (9,)
    assert group_shape("offered_tag") == (2, 24)
    assert group_shape("pack") == (5, 232)
    assert group_shape("consumable") == (4, 54)
    # 一筆（沒有 batch 維）的 torch 也能接回
    d = {k: torch.as_tensor(v) for k, v in split_observation(np.arange(FULL_SIZE, dtype=np.float32)).items()}
    assert torch.equal(join_observation(d), torch.arange(FULL_SIZE, dtype=torch.float32))


def test_param_columns_point_at_the_right_heads():
    """每個有參數的動作讀的那個頭，寬度要等於遮罩裡那一段的寬度（與 Rust mask_offsets 對應）"""
    from joker_env.obs_layout import PARAM_COLUMN
    from joker_env.obs_schema import (
        ACTION_TYPE_BUY_JOKER, ACTION_TYPE_BUY_PACK, ACTION_TYPE_SELECT_BLIND, ACTION_TYPE_SELL_JOKER,
        ACTION_TYPE_USE_CONSUMABLE, CONSUMABLE_SLOT_COUNT, PACK_SLOTS, SHOP_JOKER_COUNT, SHOP_PACK_COUNT,
        SHOP_VOUCHER_COUNT,
    )

    seg = {"blind": 3, "buy": SHOP_JOKER_COUNT, "sell": JOKER_SLOTS, "use": CONSUMABLE_SLOT_COUNT,
           "voucher": SHOP_VOUCHER_COUNT, "pack": SHOP_PACK_COUNT, "pick": PACK_SLOTS, "sell_c": CONSUMABLE_SLOT_COUNT}
    owner = {ACTION_TYPE_SELECT_BLIND: "blind", ACTION_TYPE_BUY_JOKER: "buy", ACTION_TYPE_SELL_JOKER: "sell",
             ACTION_TYPE_USE_CONSUMABLE: "use", ACTION_TYPE_BUY_VOUCHER: "voucher", ACTION_TYPE_BUY_PACK: "pack",
             ACTION_TYPE_PICK_PACK_CARD: "pick", ACTION_TYPE_SELL_CONSUMABLE: "sell_c"}
    assert set(PARAM_COLUMN) == set(owner)
    # 頭的順序 = 遮罩段的順序：第 col 個頭在遮罩裡的起點就是那一段
    starts = np.cumsum([0] + ACTION_PARAM_SIZES)
    for t, name in owner.items():
        col = PARAM_COLUMN[t]
        assert ACTION_PARAM_SIZES[col] == seg[name], name
        assert starts[col] == MASK_OFFSETS[name], name


def test_parse_action_edge_cases():
    assert parse_action(5) == (5, 0)
    assert parse_action(np.array([], dtype=int)) == (0, 0)
    assert parse_action([3]) == (3, 0)  # 參數欄不在時當 0
    a = np.zeros(len(ACTION_PARAM_SIZES), dtype=int)
    a[0] = ACTION_TYPE_COUNT  # 不存在的類型 → SELECT（沒選牌）
    assert parse_action(a) == (0, 0)
    a[0] = ACTION_TYPE_COUNT - 1  # 0.6 的 PLAY_BEST 是合法類型，沒有參數
    assert parse_action(a) == (ACTION_TYPE_COUNT - 1, 0)
    a[0], a[1] = -1, 1
    assert parse_action(a) == (0, 1)
    short = np.zeros(14, dtype=int)  # BUY_JOKER 的參數在第 14 欄，剛好不在
    short[0] = 5
    assert parse_action(short) == (5, 0)


def test_encoder_defaults_and_feature_count():
    from joker_env.encoder import EMBED_DIMS

    enc = SchemaEncoder()
    assert not enc.compact and enc.in_dim == FULL_SIZE
    assert SchemaEncoder(compact=True).in_dim == COMPACT_SIZE
    expected = 0
    for _, kind, w, vocab in SCHEMA:
        if kind == "dense":
            expected += w
        else:
            expected += EMBED_DIMS.get(vocab, w)
    assert enc.out_dim == expected
    for v, emb in enc.emb.items():
        w = next(w for _, k, w, vv in SCHEMA if vv == v)
        assert emb.num_embeddings == w + 1 and emb.padding_idx == 0
    # dense 值照抄：改一個標量，輸出的同一格跟著變
    x = torch.zeros(1, FULL_SIZE)
    y = x.clone()
    y[0, 0] = 0.75
    with torch.no_grad():
        diff = (enc(y) - enc(x)).abs()
    assert diff.sum().item() == 0.75
