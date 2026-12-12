//! 0.4 版的觀測版面（單一來源）：完整觀測與緊湊觀測都由這張表決定，Python 端透過 joker_core.OBS_SCHEMA 讀同一張表。0.4 在每張手牌後加了 handN.aux（3 個輔助特徵）；0.5 加了 boss_block 與 ox_hand（Boss 對牌型的限制）；0.6 加了 power（近期最佳單手分數對下一關 / Boss 目標）與每張 Joker 的 jokerN.value（成長型 Joker 目前累積的數值）。
//!
//! 每個欄位是 Dense（照抄數值）或 Id（完整觀測：寬度為 width 的 one-hot；緊湊觀測：一個數 id+1，0 = 沒有）。

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dense,
    Id,
}

#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub name: &'static str,
    pub kind: Kind,
    pub width: usize,
    /// Id 欄位的詞彙表名稱（joker、consumable、rank…），同一詞彙可以共用 embedding
    pub vocab: &'static str,
}

// 由 0.4 版的觀測設計產生：(名稱, 種類, 寬度, 詞彙)。Id：完整觀測是 one-hot，緊湊觀測是 id+1（0 = 沒有）
pub const SCHEMA: &[Field] = &[
    Field { name: "scalars", kind: Kind::Dense, width: 34, vocab: "" },
    Field { name: "selection", kind: Kind::Dense, width: 12, vocab: "" },
    Field { name: "hand0.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand0.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand0.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand0.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand1.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand1.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand1.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand1.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand2.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand2.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand2.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand2.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand3.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand3.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand3.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand3.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand4.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand4.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand4.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand4.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand5.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand5.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand5.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand5.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand6.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand6.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand6.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand6.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand7.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand7.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand7.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand7.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand8.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand8.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand8.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand8.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand9.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand9.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand9.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand9.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand10.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand10.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand10.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand10.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand11.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "hand11.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "hand11.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "hand11.aux", kind: Kind::Dense, width: 3, vocab: "" },
    Field { name: "hand_type", kind: Kind::Id, width: 12, vocab: "hand_type" },
    Field { name: "boss_block", kind: Kind::Dense, width: 12, vocab: "" },
    Field { name: "ox_hand", kind: Kind::Id, width: 12, vocab: "hand_type" },
    Field { name: "power", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "deck", kind: Kind::Dense, width: 52, vocab: "" },
    Field { name: "joker0.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker0.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker0.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker1.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker1.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker1.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker2.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker2.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker2.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker3.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker3.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker3.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker4.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker4.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker4.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker5.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker5.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker5.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker6.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker6.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker6.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "joker7.id", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "joker7.flags", kind: Kind::Dense, width: 9, vocab: "" },
    Field { name: "joker7.value", kind: Kind::Dense, width: 4, vocab: "" },
    Field { name: "shop0.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "shop0.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "shop0.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "shop0.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "shop0.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "shop0.flags", kind: Kind::Dense, width: 8, vocab: "" },
    Field { name: "shop1.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "shop1.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "shop1.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "shop1.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "shop1.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "shop1.flags", kind: Kind::Dense, width: 8, vocab: "" },
    Field { name: "shop2.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "shop2.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "shop2.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "shop2.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "shop2.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "shop2.flags", kind: Kind::Dense, width: 8, vocab: "" },
    Field { name: "shop3.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "shop3.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "shop3.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "shop3.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "shop3.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "shop3.flags", kind: Kind::Dense, width: 8, vocab: "" },
    Field { name: "boss", kind: Kind::Id, width: 28, vocab: "boss" },
    Field { name: "deck_type", kind: Kind::Id, width: 15, vocab: "deck_type" },
    Field { name: "stake", kind: Kind::Id, width: 8, vocab: "stake" },
    Field { name: "vouchers", kind: Kind::Dense, width: 32, vocab: "" },
    Field { name: "shop_voucher0.id", kind: Kind::Id, width: 32, vocab: "voucher" },
    Field { name: "shop_voucher0.cost", kind: Kind::Dense, width: 1, vocab: "" },
    Field { name: "shop_voucher1.id", kind: Kind::Id, width: 32, vocab: "voucher" },
    Field { name: "shop_voucher1.cost", kind: Kind::Dense, width: 1, vocab: "" },
    Field { name: "shop_voucher2.id", kind: Kind::Id, width: 32, vocab: "voucher" },
    Field { name: "shop_voucher2.cost", kind: Kind::Dense, width: 1, vocab: "" },
    Field { name: "consumable0.id", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "consumable0.flags", kind: Kind::Dense, width: 2, vocab: "" },
    Field { name: "consumable1.id", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "consumable1.flags", kind: Kind::Dense, width: 2, vocab: "" },
    Field { name: "consumable2.id", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "consumable2.flags", kind: Kind::Dense, width: 2, vocab: "" },
    Field { name: "consumable3.id", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "consumable3.flags", kind: Kind::Dense, width: 2, vocab: "" },
    Field { name: "tags", kind: Kind::Dense, width: 24, vocab: "" },
    Field { name: "offered_tag0", kind: Kind::Id, width: 24, vocab: "tag" },
    Field { name: "offered_tag1", kind: Kind::Id, width: 24, vocab: "tag" },
    Field { name: "shop_pack0.kind", kind: Kind::Id, width: 5, vocab: "pack_kind" },
    Field { name: "shop_pack0.size", kind: Kind::Id, width: 3, vocab: "pack_size" },
    Field { name: "shop_pack0.cost", kind: Kind::Dense, width: 1, vocab: "" },
    Field { name: "shop_pack1.kind", kind: Kind::Id, width: 5, vocab: "pack_kind" },
    Field { name: "shop_pack1.size", kind: Kind::Id, width: 3, vocab: "pack_size" },
    Field { name: "shop_pack1.cost", kind: Kind::Dense, width: 1, vocab: "" },
    Field { name: "open_pack.kind", kind: Kind::Id, width: 5, vocab: "pack_kind" },
    Field { name: "open_pack.size", kind: Kind::Id, width: 3, vocab: "pack_size" },
    Field { name: "open_pack.choose", kind: Kind::Dense, width: 1, vocab: "" },
    Field { name: "pack0.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "pack0.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "pack0.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "pack0.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "pack0.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "pack0.flags", kind: Kind::Dense, width: 7, vocab: "" },
    Field { name: "pack1.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "pack1.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "pack1.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "pack1.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "pack1.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "pack1.flags", kind: Kind::Dense, width: 7, vocab: "" },
    Field { name: "pack2.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "pack2.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "pack2.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "pack2.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "pack2.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "pack2.flags", kind: Kind::Dense, width: 7, vocab: "" },
    Field { name: "pack3.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "pack3.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "pack3.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "pack3.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "pack3.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "pack3.flags", kind: Kind::Dense, width: 7, vocab: "" },
    Field { name: "pack4.joker", kind: Kind::Id, width: 150, vocab: "joker" },
    Field { name: "pack4.consumable", kind: Kind::Id, width: 52, vocab: "consumable" },
    Field { name: "pack4.rank", kind: Kind::Id, width: 13, vocab: "rank" },
    Field { name: "pack4.suit", kind: Kind::Id, width: 4, vocab: "suit" },
    Field { name: "pack4.card", kind: Kind::Dense, width: 6, vocab: "" },
    Field { name: "pack4.flags", kind: Kind::Dense, width: 7, vocab: "" },
];

/// 完整觀測長度
pub const fn full_size() -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < SCHEMA.len() {
        n += SCHEMA[i].width;
        i += 1;
    }
    n
}

/// 緊湊觀測（未對齊）長度
pub const fn compact_raw() -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < SCHEMA.len() {
        n += match SCHEMA[i].kind {
            Kind::Dense => SCHEMA[i].width,
            Kind::Id => 1,
        };
        i += 1;
    }
    n
}

pub const FULL_SIZE: usize = full_size();
pub const COMPACT_RAW: usize = compact_raw();
/// 對齊到 8 的倍數（Tensor Core 友善）
pub const COMPACT_SIZE: usize = (COMPACT_RAW + 7) / 8 * 8;

/// 欄位在完整觀測裡的 (起點, 寬度)（測試與工具用）
pub fn full_offset(name: &str) -> Option<(usize, usize)> {
    let mut o = 0;
    for f in SCHEMA {
        if f.name == name {
            return Some((o, f.width));
        }
        o += f.width;
    }
    None
}
