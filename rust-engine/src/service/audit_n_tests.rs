//! 稽核 N：狀態機（各階段能做的事、回合結束的順序、Ante 推進）。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。

use crate::game::{
    BlindType, Card, Consumable, DeckType, Enhancement, JokerId, JokerSlot, PlanetId, Seal, Stage, Stake, TarotId,
    VoucherId, ACTION_TYPE_BUY_VOUCHER, ACTION_TYPE_SELL_JOKER, ACTION_TYPE_USE_CONSUMABLE,
};
use crate::service::action_mask_from_state;
use crate::service::{execute_step_logic, EnvState};

fn st(seed: u64) -> EnvState {
    let mut s = EnvState::new_with_config(seed, DeckType::Red, Stake::White);
    s.consumables.clear();
    s
}

#[test]
fn n_sell_and_use_before_a_blind_and_at_cash_out() {
    for stage in [Stage::PreBlind, Stage::PostBlind] {
        let mut s = st(1);
        s.stage = stage;
        if stage == Stage::PostBlind {
            s.blind_type = Some(BlindType::Small);
        }
        s.jokers = vec![JokerSlot::new(JokerId::Joker)];
        s.consumables.replace_all(vec![Consumable::Tarot(TarotId::TheHermit), Consumable::Tarot(TarotId::TheLovers)]);
        s.money = 10;
        let m = action_mask_from_state(&s, false).data;
        assert_eq!(m[8], 1.0, "{stage:?} SELL");
        assert_eq!(m[10], 1.0, "{stage:?} USE");
        // Lovers 要選手牌：這時候不能用；Hermit 可以
        execute_step_logic(&mut s, ACTION_TYPE_USE_CONSUMABLE, 1, &[]);
        assert_eq!(s.consumables.items().len(), 2);
        execute_step_logic(&mut s, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
        assert_eq!(s.money, 20);
        let m0 = s.money;
        execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
        assert!(s.jokers.is_empty());
        assert_eq!(s.money, m0 + 1);
        assert_eq!(s.stage, stage);
    }
}

#[test]
fn n_held_cards_at_round_end_are_retriggered() {
    let mut s = st(2);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.money = 0;
    s.played_hand_types = vec![PlanetId::Mars.hand_type_index()];
    let mut gold = Card::new(5, 0);
    gold.enhancement = Enhancement::Gold;
    gold.seal = Seal::Red;
    let mut blue = Card::new(6, 1);
    blue.seal = Seal::Blue;
    let mut dead = Card::new(7, 2);
    dead.enhancement = Enhancement::Gold;
    dead.debuffed = true;
    s.hand = vec![gold, blue, dead, Card::new(9, 3)];
    s.jokers = vec![JokerSlot::new(JokerId::Mime), JokerSlot::new(JokerId::Blueprint), JokerSlot::new(JokerId::Mime)];
    crate::service::step::end_of_round_jokers(&mut s);
    // Gold：1 + Red Seal + 3 個 Mime（含 Blueprint）= 5 次 × $3；被 debuff 的不給
    assert_eq!(s.money, 15);
    // Blue Seal：1 + 3 次，但消耗品只有 2 格
    assert_eq!(s.consumables.items(), vec![Consumable::Planet(PlanetId::Mars), Consumable::Planet(PlanetId::Mars)]);
    // Gold 的錢在結算之前，所以算進利息
    let r0 = s.calc_reward();
    s.money = 0;
    assert!(s.calc_reward() < r0);
}

#[test]
fn n_hieroglyph_steps_the_ante_back() {
    let mut s = st(3);
    s.ante = crate::game::Ante::Three;
    s.stage = Stage::Shop;
    s.money = 50;
    s.shop_vouchers = vec![VoucherId::Hieroglyph];
    s.ante_voucher = Some(VoucherId::Hieroglyph);
    execute_step_logic(&mut s, ACTION_TYPE_BUY_VOUCHER, 0, &[]);
    assert_eq!(s.ante_num(), 2);
    s.blind_type = Some(BlindType::Small);
    let req = s.required_score();
    assert_eq!(req, 800.0);
    // 打過 Boss：先補回退掉的那一個 Ante
    assert!(s.advance_ante());
    assert_eq!(s.ante_num(), 3);
    assert!(s.advance_ante());
    assert_eq!(s.ante_num(), 4);
    // 要贏還是得打過 Ante 8
    for _ in 0..4 {
        assert!(s.advance_ante());
    }
    assert_eq!(s.ante_num(), 8);
    assert!(!s.advance_ante());
    // 每回合出牌 −1
    assert_eq!(s.voucher_effects.extra_hands, -1);
    // Ante 1 時再退到 0：基礎分數 100
    let mut t = st(4);
    t.ante_shift = -1;
    t.blind_type = Some(BlindType::Small);
    assert_eq!(t.ante_num(), 0);
    assert_eq!(t.required_score(), 100.0);
}
