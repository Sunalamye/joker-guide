//! Tag（稽核 K）：遊戲 Tag:apply_to_run 的各個時機。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。
//!
//! - 拿到 Tag（add_tag）：手上每張還沒用的 Double Tag 各複製一份（新 Tag 不是 Double Tag 時）
//! - 跳過 Blind 之後：立即型（Top-up、Skip、Garbage、Handy、Economy、Orbital），再開免費卡包 / 重抽 Boss
//! - 商店：Uncommon / Rare（商店格換成免費的 Joker）、版本 Tag、Coupon、D6、Voucher
//! - 選 Blind：Juggle（這一回合手牌 +3）
//! - 打過 Boss：Investment（+$25）

use rand::seq::SliceRandom;
use rand::Rng;

use super::state::{BoosterPackType, EnvState};
use crate::game::{JokerId, Tag, TagId, VoucherId};

/// 遊戲 get_next_tag_key：官方 24 種、符合 min_ante 的 Tag 中均勻抽
pub fn roll_tag(st: &mut EnvState) -> TagId {
    let ante = st.ante_num();
    let pool: Vec<TagId> = TagId::all().iter().copied().filter(|t| t.is_official() && t.min_ante() <= ante).collect();
    *pool.choose(&mut st.rng).unwrap_or(&TagId::EconomyTag)
}

/// Orbital Tag 的牌型：看得到的牌型中隨機（Five of a Kind、Flush House、Flush Five 要打過才看得到）
fn roll_orbital_hand(st: &mut EnvState) -> usize {
    let visible: Vec<usize> = (0..13usize)
        .filter(|&h| h != 9 && (h < 10 || st.hand_type_counts[h] > 0))
        .collect();
    visible[st.rng.gen_range(0..visible.len())]
}

/// 遊戲 add_tag：先讓還沒用的 Double Tag 各複製一份新 Tag，再放進來
pub fn add_tag(st: &mut EnvState, id: TagId) {
    let mut tag = Tag::new(id);
    if id == TagId::OrbitalTag {
        tag.orbital_hand = Some(roll_orbital_hand(st));
    }
    let mut copies = 0;
    if id != TagId::DoubleTag {
        for t in &mut st.tags {
            if !t.used && t.id == TagId::DoubleTag {
                t.used = true;
                copies += 1;
            }
        }
    }
    st.tags.push(tag.clone());
    for _ in 0..copies {
        st.tags.push(tag.clone());
    }
}

/// 跳過 Blind 之後（遊戲：先 immediate，再 new_blind_choice）
pub fn after_skip(st: &mut EnvState) {
    for i in 0..st.tags.len() {
        if st.tags[i].used {
            continue;
        }
        let id = st.tags[i].id;
        let done = match id {
            TagId::TopUpTag => {
                // 最多 2 張 Common Joker（有空位時）
                for _ in 0..2 {
                    if st.jokers.len() < st.effective_joker_slot_limit() {
                        let exclude = st.joker_exclusions(&[]);
                        let pool: Vec<JokerId> = JokerId::by_rarity(1)
                            .into_iter()
                            .filter(|j| j.is_official() && !exclude.contains(j))
                            .collect();
                        let pick = if pool.is_empty() { JokerId::Joker } else { pool[st.rng.gen_range(0..pool.len())] };
                        let j = st.create_joker(pick);
                        st.add_joker(j);
                    }
                }
                true
            }
            // Skip Tag：每次跳過 $5（含這次）
            TagId::SpeedTag => {
                st.money += 5 * st.blinds_skipped as i64;
                true
            }
            // Garbage Tag：整局沒用掉的棄牌每張 $1
            TagId::GarbageTag => {
                st.money += st.unused_discards as i64;
                true
            }
            // Handy Tag：整局打過的每手 $1
            TagId::HandyTag => {
                st.money += st.hands_played_run as i64;
                true
            }
            // Economy Tag：錢翻倍，最多 +$40
            TagId::EconomyTag => {
                st.money += st.money.max(0).min(40);
                true
            }
            TagId::OrbitalTag => {
                let h = st.tags[i].orbital_hand.unwrap_or(0);
                for _ in 0..3 {
                    st.hand_levels.upgrade(h);
                }
                true
            }
            _ => false,
        };
        if done {
            st.tags[i].used = true;
        }
    }
    // new_blind_choice：一次一個（遊戲 break）；卡包關掉後再開下一個（見 step::close_pack）
    open_next_tag_pack(st);
}

/// 免費卡包的 Tag（Charm、Meteor、Ethereal、Standard、Buffoon）與 Boss Tag：處理下一個還沒用的
pub fn open_next_tag_pack(st: &mut EnvState) {
    use super::state::PackSize;
    for i in 0..st.tags.len() {
        if st.tags[i].used {
            continue;
        }
        let pack = match st.tags[i].id {
            TagId::CharmTag => Some((BoosterPackType::Arcana, PackSize::Mega)),
            TagId::MeteorTag => Some((BoosterPackType::Celestial, PackSize::Mega)),
            TagId::EtherealTag => Some((BoosterPackType::Spectral, PackSize::Normal)),
            TagId::StandardTag => Some((BoosterPackType::Standard, PackSize::Mega)),
            TagId::BuffoonTag => Some((BoosterPackType::Buffoon, PackSize::Mega)),
            _ => None,
        };
        if let Some((kind, size)) = pack {
            st.tags[i].used = true;
            super::step::open_pack(st, kind, size);
            return;
        } else if st.tags[i].id == TagId::BossTag {
            st.tags[i].used = true;
            st.roll_upcoming_boss();
        }
    }
}

/// 選 Blind 時（遊戲 round_start_bonus）：Juggle Tag 這一回合手牌 +3
pub fn round_start(st: &mut EnvState) {
    for t in &mut st.tags {
        if !t.used && t.id == TagId::JuggleTag {
            t.used = true;
            st.juggle_hand_size += 3;
        }
    }
}

/// 商店建立 Joker 格時（遊戲 store_joker_create）：Uncommon / Rare Tag 把商店格換成免費的該稀有度 Joker；
/// Rare Tag 在 Rare 全部持有時不觸發（Tag 留著）。Reroll 後也會再試
pub fn store_joker_create(st: &mut EnvState) {
    let mut slot = 0;
    for i in 0..st.tags.len() {
        if slot >= st.shop.items.len() {
            break;
        }
        if st.tags[i].used {
            continue;
        }
        let rarity = match st.tags[i].id {
            TagId::UncommonTag => 2,
            TagId::RareTag => 3,
            _ => continue,
        };
        let seen: Vec<JokerId> = st.shop.items.iter().filter(|it| it.is_joker()).map(|it| it.joker.id).collect();
        let exclude = st.joker_exclusions(&seen);
        let pool: Vec<JokerId> =
            JokerId::by_rarity(rarity).into_iter().filter(|j| j.is_official() && !exclude.contains(j)).collect();
        if pool.is_empty() {
            continue;
        }
        let id = pool[st.rng.gen_range(0..pool.len())];
        let mut joker = st.create_joker(id);
        // 商店 Joker 照 Stake 擲貼紙（遊戲 create_card 對商店的 Joker 都擲），價格仍是免費
        st.roll_pack_joker_stickers(&mut joker);
        st.shop.items[slot] = crate::game::shop::ShopItem { joker, cost: 0, couponed: true, other: None };
        st.tags[i].used = true;
        slot += 1;
    }
}

/// 進商店時的 Tag（create_card_for_shop 之後）：Uncommon / Rare、版本 Tag、Coupon、D6、Voucher
pub fn shop_opened(st: &mut EnvState) {
    store_joker_create(st);
    super::step::apply_edition_tags(st);
    for i in 0..st.tags.len() {
        if st.tags[i].used {
            continue;
        }
        match st.tags[i].id {
            TagId::CouponTag => {
                for item in &mut st.shop.items {
                    item.cost = 0;
                    item.couponed = true;
                }
                for pack in &mut st.shop_packs {
                    pack.cost = 0;
                    pack.couponed = true;
                }
                st.tags[i].used = true;
            }
            TagId::D6Tag => {
                st.shop.d6_this_shop = true;
                st.tags[i].used = true;
            }
            // Voucher Tag：這家商店多一張 Voucher（引擎只有 1 個 Voucher 格：原本那張買掉後才顯示，見 AUDIT_FULL K）
            TagId::VoucherTag => {
                // 這家商店多一張 Voucher（疊加的 Tag 各一張，不重複；最多 SHOP_VOUCHER_COUNT 張）
                if st.shop_vouchers.len() < crate::game::SHOP_VOUCHER_COUNT {
                    let mut owned = st.voucher_effects.owned.clone();
                    owned.extend(st.shop_vouchers.iter().copied());
                    if let Some(v) = VoucherId::random_available(&mut st.rng, &owned) {
                        st.shop_vouchers.push(v);
                    }
                    st.tags[i].used = true;
                }
            }
            _ => {}
        }
    }
}
