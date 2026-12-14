"""觀測版面與動作常數（由 scripts/gen_obs_schema.py 從 Rust 產生，請勿手改）。

SCHEMA：(名稱, 種類, 寬度, 詞彙)。dense 照抄數值；id 在完整觀測是寬度為 width 的 one-hot，
在緊湊觀測是一個數 id+1（0 = 沒有）。
"""

SCHEMA = [
    ('scalars', 'dense', 34, ''),
    ('selection', 'dense', 12, ''),
    ('hand0.rank', 'id', 13, 'rank'),
    ('hand0.suit', 'id', 4, 'suit'),
    ('hand0.card', 'dense', 6, ''),
    ('hand0.aux', 'dense', 3, ''),
    ('hand1.rank', 'id', 13, 'rank'),
    ('hand1.suit', 'id', 4, 'suit'),
    ('hand1.card', 'dense', 6, ''),
    ('hand1.aux', 'dense', 3, ''),
    ('hand2.rank', 'id', 13, 'rank'),
    ('hand2.suit', 'id', 4, 'suit'),
    ('hand2.card', 'dense', 6, ''),
    ('hand2.aux', 'dense', 3, ''),
    ('hand3.rank', 'id', 13, 'rank'),
    ('hand3.suit', 'id', 4, 'suit'),
    ('hand3.card', 'dense', 6, ''),
    ('hand3.aux', 'dense', 3, ''),
    ('hand4.rank', 'id', 13, 'rank'),
    ('hand4.suit', 'id', 4, 'suit'),
    ('hand4.card', 'dense', 6, ''),
    ('hand4.aux', 'dense', 3, ''),
    ('hand5.rank', 'id', 13, 'rank'),
    ('hand5.suit', 'id', 4, 'suit'),
    ('hand5.card', 'dense', 6, ''),
    ('hand5.aux', 'dense', 3, ''),
    ('hand6.rank', 'id', 13, 'rank'),
    ('hand6.suit', 'id', 4, 'suit'),
    ('hand6.card', 'dense', 6, ''),
    ('hand6.aux', 'dense', 3, ''),
    ('hand7.rank', 'id', 13, 'rank'),
    ('hand7.suit', 'id', 4, 'suit'),
    ('hand7.card', 'dense', 6, ''),
    ('hand7.aux', 'dense', 3, ''),
    ('hand8.rank', 'id', 13, 'rank'),
    ('hand8.suit', 'id', 4, 'suit'),
    ('hand8.card', 'dense', 6, ''),
    ('hand8.aux', 'dense', 3, ''),
    ('hand9.rank', 'id', 13, 'rank'),
    ('hand9.suit', 'id', 4, 'suit'),
    ('hand9.card', 'dense', 6, ''),
    ('hand9.aux', 'dense', 3, ''),
    ('hand10.rank', 'id', 13, 'rank'),
    ('hand10.suit', 'id', 4, 'suit'),
    ('hand10.card', 'dense', 6, ''),
    ('hand10.aux', 'dense', 3, ''),
    ('hand11.rank', 'id', 13, 'rank'),
    ('hand11.suit', 'id', 4, 'suit'),
    ('hand11.card', 'dense', 6, ''),
    ('hand11.aux', 'dense', 3, ''),
    ('hand_type', 'id', 12, 'hand_type'),
    ('boss_block', 'dense', 12, ''),
    ('ox_hand', 'id', 12, 'hand_type'),
    ('power', 'dense', 4, ''),
    ('deck', 'dense', 52, ''),
    ('joker0.id', 'id', 150, 'joker'),
    ('joker0.flags', 'dense', 9, ''),
    ('joker0.value', 'dense', 4, ''),
    ('joker1.id', 'id', 150, 'joker'),
    ('joker1.flags', 'dense', 9, ''),
    ('joker1.value', 'dense', 4, ''),
    ('joker2.id', 'id', 150, 'joker'),
    ('joker2.flags', 'dense', 9, ''),
    ('joker2.value', 'dense', 4, ''),
    ('joker3.id', 'id', 150, 'joker'),
    ('joker3.flags', 'dense', 9, ''),
    ('joker3.value', 'dense', 4, ''),
    ('joker4.id', 'id', 150, 'joker'),
    ('joker4.flags', 'dense', 9, ''),
    ('joker4.value', 'dense', 4, ''),
    ('joker5.id', 'id', 150, 'joker'),
    ('joker5.flags', 'dense', 9, ''),
    ('joker5.value', 'dense', 4, ''),
    ('joker6.id', 'id', 150, 'joker'),
    ('joker6.flags', 'dense', 9, ''),
    ('joker6.value', 'dense', 4, ''),
    ('joker7.id', 'id', 150, 'joker'),
    ('joker7.flags', 'dense', 9, ''),
    ('joker7.value', 'dense', 4, ''),
    ('shop0.joker', 'id', 150, 'joker'),
    ('shop0.consumable', 'id', 52, 'consumable'),
    ('shop0.rank', 'id', 13, 'rank'),
    ('shop0.suit', 'id', 4, 'suit'),
    ('shop0.card', 'dense', 6, ''),
    ('shop0.flags', 'dense', 8, ''),
    ('shop1.joker', 'id', 150, 'joker'),
    ('shop1.consumable', 'id', 52, 'consumable'),
    ('shop1.rank', 'id', 13, 'rank'),
    ('shop1.suit', 'id', 4, 'suit'),
    ('shop1.card', 'dense', 6, ''),
    ('shop1.flags', 'dense', 8, ''),
    ('shop2.joker', 'id', 150, 'joker'),
    ('shop2.consumable', 'id', 52, 'consumable'),
    ('shop2.rank', 'id', 13, 'rank'),
    ('shop2.suit', 'id', 4, 'suit'),
    ('shop2.card', 'dense', 6, ''),
    ('shop2.flags', 'dense', 8, ''),
    ('shop3.joker', 'id', 150, 'joker'),
    ('shop3.consumable', 'id', 52, 'consumable'),
    ('shop3.rank', 'id', 13, 'rank'),
    ('shop3.suit', 'id', 4, 'suit'),
    ('shop3.card', 'dense', 6, ''),
    ('shop3.flags', 'dense', 8, ''),
    ('boss', 'id', 28, 'boss'),
    ('deck_type', 'id', 15, 'deck_type'),
    ('stake', 'id', 8, 'stake'),
    ('vouchers', 'dense', 32, ''),
    ('shop_voucher0.id', 'id', 32, 'voucher'),
    ('shop_voucher0.cost', 'dense', 1, ''),
    ('shop_voucher1.id', 'id', 32, 'voucher'),
    ('shop_voucher1.cost', 'dense', 1, ''),
    ('shop_voucher2.id', 'id', 32, 'voucher'),
    ('shop_voucher2.cost', 'dense', 1, ''),
    ('consumable0.id', 'id', 52, 'consumable'),
    ('consumable0.flags', 'dense', 2, ''),
    ('consumable1.id', 'id', 52, 'consumable'),
    ('consumable1.flags', 'dense', 2, ''),
    ('consumable2.id', 'id', 52, 'consumable'),
    ('consumable2.flags', 'dense', 2, ''),
    ('consumable3.id', 'id', 52, 'consumable'),
    ('consumable3.flags', 'dense', 2, ''),
    ('tags', 'dense', 24, ''),
    ('offered_tag0', 'id', 24, 'tag'),
    ('offered_tag1', 'id', 24, 'tag'),
    ('shop_pack0.kind', 'id', 5, 'pack_kind'),
    ('shop_pack0.size', 'id', 3, 'pack_size'),
    ('shop_pack0.cost', 'dense', 1, ''),
    ('shop_pack1.kind', 'id', 5, 'pack_kind'),
    ('shop_pack1.size', 'id', 3, 'pack_size'),
    ('shop_pack1.cost', 'dense', 1, ''),
    ('open_pack.kind', 'id', 5, 'pack_kind'),
    ('open_pack.size', 'id', 3, 'pack_size'),
    ('open_pack.choose', 'dense', 1, ''),
    ('pack0.joker', 'id', 150, 'joker'),
    ('pack0.consumable', 'id', 52, 'consumable'),
    ('pack0.rank', 'id', 13, 'rank'),
    ('pack0.suit', 'id', 4, 'suit'),
    ('pack0.card', 'dense', 6, ''),
    ('pack0.flags', 'dense', 7, ''),
    ('pack1.joker', 'id', 150, 'joker'),
    ('pack1.consumable', 'id', 52, 'consumable'),
    ('pack1.rank', 'id', 13, 'rank'),
    ('pack1.suit', 'id', 4, 'suit'),
    ('pack1.card', 'dense', 6, ''),
    ('pack1.flags', 'dense', 7, ''),
    ('pack2.joker', 'id', 150, 'joker'),
    ('pack2.consumable', 'id', 52, 'consumable'),
    ('pack2.rank', 'id', 13, 'rank'),
    ('pack2.suit', 'id', 4, 'suit'),
    ('pack2.card', 'dense', 6, ''),
    ('pack2.flags', 'dense', 7, ''),
    ('pack3.joker', 'id', 150, 'joker'),
    ('pack3.consumable', 'id', 52, 'consumable'),
    ('pack3.rank', 'id', 13, 'rank'),
    ('pack3.suit', 'id', 4, 'suit'),
    ('pack3.card', 'dense', 6, ''),
    ('pack3.flags', 'dense', 7, ''),
    ('pack4.joker', 'id', 150, 'joker'),
    ('pack4.consumable', 'id', 52, 'consumable'),
    ('pack4.rank', 'id', 13, 'rank'),
    ('pack4.suit', 'id', 4, 'suit'),
    ('pack4.card', 'dense', 6, ''),
    ('pack4.flags', 'dense', 7, ''),
]

FULL_SIZE = 4343
COMPACT_RAW = 605
COMPACT_SIZE = 608

SCALAR_COUNT = 34
HAND_SIZE = 12
BASE_HAND_SIZE = 8
JOKER_SLOTS = 8
BASE_JOKER_SLOTS = 5
CONSUMABLE_SLOT_COUNT = 4
SHOP_JOKER_COUNT = 4
SHOP_VOUCHER_COUNT = 3
SHOP_PACK_COUNT = 2
PACK_SLOTS = 5
ACTION_TYPE_COUNT = 19

# 這份版面所屬的引擎版本（gRPC 後端沒有 joker_core 時也能知道）
ENGINE_VERSION = '0.11.0'

ACTION_TYPE_SELECT = 0
ACTION_TYPE_PLAY = 1
ACTION_TYPE_DISCARD = 2
ACTION_TYPE_SELECT_BLIND = 3
ACTION_TYPE_CASH_OUT = 4
ACTION_TYPE_BUY_JOKER = 5
ACTION_TYPE_NEXT_ROUND = 6
ACTION_TYPE_REROLL = 7
ACTION_TYPE_SELL_JOKER = 8
ACTION_TYPE_SKIP_BLIND = 9
ACTION_TYPE_USE_CONSUMABLE = 10
ACTION_TYPE_BUY_VOUCHER = 11
ACTION_TYPE_BUY_PACK = 12
ACTION_TYPE_PICK_PACK_CARD = 13
ACTION_TYPE_SKIP_PACK = 14
ACTION_TYPE_REROLL_BOSS = 15
ACTION_TYPE_SELL_CONSUMABLE = 16
ACTION_TYPE_PLAY_BEST = 17
ACTION_TYPE_DISCARD_BEST = 18

ACTION_TYPE_NAMES = [
    'SELECT',
    'PLAY',
    'DISCARD',
    'SELECT_BLIND',
    'CASH_OUT',
    'BUY_JOKER',
    'NEXT_ROUND',
    'REROLL',
    'SELL_JOKER',
    'SKIP_BLIND',
    'USE_CONSUMABLE',
    'BUY_VOUCHER',
    'BUY_PACK',
    'PICK_PACK_CARD',
    'SKIP_PACK',
    'REROLL_BOSS',
    'SELL_CONSUMABLE',
    'PLAY_BEST',
    'DISCARD_BEST',
]
