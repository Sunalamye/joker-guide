//! 引擎 0.7–0.9 異變覆蓋與行為規格測試：
//! - 0.7: Boss 規則感知 + 牌型等級／Joker 計分感知 PLAY_BEST（含 classify_feats_pub、Stone、Plasma、Baron/Steel）與 Joker 排序
//! - 0.8: DISCARD_BEST 巨集（遮罩、執行、無效階段 no-op、EnvInfo 回報、智慧棄牌規則）
//! - 0.9: smart_consumable_target（遮罩邊界、Aura 版本檢查、手動選牌保留、18 種 Tarot/Spectral 自動選牌）與無盡模式 Ante 38 通關線／步數上限

use super::action_mask::{action_mask_from_state, consumable_usable};
use super::info::step_env_info;
use super::play_best::{
    estimate_play_score, optimize_joker_order, prepare_smart_consumable_selection,
    smart_discard_best_mask, smart_play_best_mask,
};
use super::state::{BoosterPackType, EnvState, OpenPack, PackSize};
use super::step::{discard_best_mask, execute_step_logic, StepResult};
use crate::game::cards::{Card, Edition, Enhancement, Seal};
use crate::game::poker::{evaluate, PokerRules};
use crate::game::*;

// ============================================================================
// 1. Core Engine 0.7–0.9 Mutation-Killing Tests
// ============================================================================

#[test]
fn v09_classify_feats_pub_lets_lv10_flush_beat_lv1_full_house() {
    // 同時持有 Full House (K-K-K-9-9, base_mask) 與五張黑桃 Flush；
    // Flush 升到 Lv.10 必須打贏 Lv.1 Full House —— 若 classify_feats_pub 壞掉回傳 HighCard，候選不會納入 Flush！
    let mut s = EnvState::new(101);
    s.stage = Stage::Blind;
    for _ in 0..9 {
        s.hand_levels.upgrade(HandId::Flush.to_index());
    }
    s.hand = vec![
        Card::new(13, 0), // K♠
        Card::new(13, 1), // K♦
        Card::new(13, 2), // K♥
        Card::new(9, 0),  // 9♠
        Card::new(9, 1),  // 9♦
        Card::new(7, 0),  // 7♠
        Card::new(5, 0),  // 5♠
        Card::new(2, 0),  // 2♠
    ];
    let m = smart_play_best_mask(&s);
    let played: Vec<Card> = (0..s.hand.len())
        .filter(|i| ((m >> i) & 1) == 1)
        .map(|i| s.hand[i])
        .collect();
    let res = evaluate(&played, &PokerRules::default());
    assert_eq!(res.hand, HandId::Flush, "Lv.10 Flush must beat Lv.1 Full House");
}

#[test]
fn v09_discard_best_mask_and_execution_and_info() {
    let mut s = EnvState::new(202);
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    assert_eq!(s.stage, Stage::Blind);
    assert!(s.discards_left >= 2);

    // discards_left > 0 時 mask[18] == 1.0
    assert_eq!(action_mask_from_state(&s, false).data[ACTION_TYPE_DISCARD_BEST as usize], 1.0);

    // 確認 discard_best_mask 不為 0 且與 smart_discard_best_mask 一致
    let mut purple = Card::new(13, 1);
    purple.seal = Seal::Purple;
    let mut steel = Card::new(13, 0);
    steel.enhancement = Enhancement::Steel;
    s.hand = vec![
        Card::new(10, 0),
        Card::new(10, 2),
        steel,
        purple,
        Card::new(2, 3),
        Card::new(4, 1),
    ];
    let dm = discard_best_mask(&s);
    assert_ne!(dm, 0);
    assert_ne!(dm, 1, "must not just discard slot 0 (which is part of a pair)");
    assert_eq!((dm >> 3) & 1, 1, "purple seal must be selected by discard_best_mask");
    assert_eq!((dm >> 2) & 1, 0, "steel card must be protected");

    // 執行 DISCARD_BEST 應等同 SELECT(dm) + DISCARD
    let mut manual = s.clone();
    manual.selected_mask = dm;
    let r_macro = execute_step_logic(&mut s, ACTION_TYPE_DISCARD_BEST, 0, &[]);
    let r_manual = execute_step_logic(&mut manual, ACTION_TYPE_DISCARD, 0, &[]);
    assert_eq!(s.discards_left, manual.discards_left);
    assert_eq!(s.hand.len(), manual.hand.len());
    assert_eq!(s.discarded.len(), manual.discarded.len());
    assert_eq!(r_macro.done, r_manual.done);

    // EnvInfo：DISCARD_BEST 回報成 DISCARD，一般 PLAY 維持 PLAY（不會被誤寫成 DISCARD）
    assert_eq!(
        step_env_info(&s, &r_macro, ACTION_TYPE_DISCARD_BEST).last_action_type,
        ACTION_TYPE_DISCARD
    );
    assert_eq!(
        step_env_info(&s, &StepResult::default(), ACTION_TYPE_PLAY).last_action_type,
        ACTION_TYPE_PLAY
    );

    // discards_left == 1 仍合法；== 0 時不合法
    s.discards_left = 1;
    assert_eq!(action_mask_from_state(&s, false).data[ACTION_TYPE_DISCARD_BEST as usize], 1.0);
    s.discards_left = 0;
    assert_eq!(action_mask_from_state(&s, false).data[ACTION_TYPE_DISCARD_BEST as usize], 0.0);
}

#[test]
fn v09_discard_best_is_no_op_when_illegal() {
    // 1) 非 Blind 階段（Shop）：DISCARD_BEST 應為 no-op（不得扣 discards_left 或動手牌）
    let mut shop = EnvState::new(301);
    shop.stage = Stage::Shop;
    shop.discards_left = 3;
    shop.hand = vec![Card::new(2, 0), Card::new(5, 1)];
    let before_discards = shop.discards_left;
    let before_hand = shop.hand.clone();
    execute_step_logic(&mut shop, ACTION_TYPE_DISCARD_BEST, 0, &[]);
    assert_eq!(shop.discards_left, before_discards);
    assert_eq!(shop.hand.len(), before_hand.len());
    assert_eq!(shop.selected_mask, 0);

    // 2) Blind 中但 open_pack.is_some()：DISCARD_BEST 應為 no-op
    let mut pack = EnvState::new(302);
    execute_step_logic(&mut pack, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    pack.open_pack = Some(OpenPack {
        pack_type: BoosterPackType::Arcana,
        pack_size: PackSize::Normal,
        cards: Vec::new(),
        choose_left: 1,
    });
    let d_before = pack.discards_left;
    let disc_len = pack.discarded.len();
    execute_step_logic(&mut pack, ACTION_TYPE_DISCARD_BEST, 0, &[]);
    assert_eq!(pack.discards_left, d_before);
    assert_eq!(pack.discarded.len(), disc_len);

    // 3) Blind 中但 discards_left == 0：DISCARD_BEST 應為 no-op
    let mut zero = EnvState::new(303);
    execute_step_logic(&mut zero, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    zero.discards_left = 0;
    let disc_len0 = zero.discarded.len();
    let sel0 = zero.selected_mask;
    execute_step_logic(&mut zero, ACTION_TYPE_DISCARD_BEST, 0, &[]);
    assert_eq!(zero.discards_left, 0);
    assert_eq!(zero.discarded.len(), disc_len0);
    assert_eq!(zero.selected_mask, sel0);

    // 4) Blind 中但手牌為空（discard_best_mask == 0）：DISCARD_BEST 不得扣 discards_left
    let mut empty = EnvState::new(304);
    execute_step_logic(&mut empty, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    empty.hand.clear();
    let d_empty = empty.discards_left;
    execute_step_logic(&mut empty, ACTION_TYPE_DISCARD_BEST, 0, &[]);
    assert_eq!(empty.discards_left, d_empty);
    assert_eq!(action_mask_from_state(&empty, false).data[ACTION_TYPE_DISCARD_BEST as usize], 0.0);
}

#[test]
fn v09_smart_consumable_usable_edges_and_manual_respect() {
    let mut s = EnvState::new(401);
    s.stage = Stage::Blind;
    s.smart_consumable_target = true;
    s.selected_mask = 0;

    // 空手牌時即使 smart_consumable_target=true，pick / Death / Aura 都必須是 false
    s.hand.clear();
    assert!(!consumable_usable(&Consumable::Tarot(TarotId::TheChariot), &s, true));
    assert!(!consumable_usable(&Consumable::Tarot(TarotId::Death), &s, true));
    assert!(!consumable_usable(&Consumable::Spectral(SpectralId::Aura), &s, true));

    // 只有 1 張 Base 牌時：TheChariot & Aura 可用，Death 不可用（需 >= 2 張）
    s.hand = vec![Card::new(13, 0)];
    assert!(consumable_usable(&Consumable::Tarot(TarotId::TheChariot), &s, true));
    assert!(consumable_usable(&Consumable::Spectral(SpectralId::Aura), &s, true));
    assert!(!consumable_usable(&Consumable::Tarot(TarotId::Death), &s, true));

    // 所有手牌都已經有版本（Foil）時，Aura 在 smart_consumable_target=true 下必須為 false
    let mut foil = Card::new(13, 0);
    foil.edition = Edition::Foil;
    let mut holo = Card::new(12, 1);
    holo.edition = Edition::Holographic;
    s.hand = vec![foil, holo];
    assert!(
        !consumable_usable(&Consumable::Spectral(SpectralId::Aura), &s, true),
        "Aura must be false when no Base-edition card exists in hand"
    );
    // 加一張 Base 牌後 Aura 變為 true
    s.hand.push(Card::new(2, 2));
    assert!(consumable_usable(&Consumable::Spectral(SpectralId::Aura), &s, true));

    // smart_consumable_target = false + selected_mask == 0：使用 TheChariot 不得偷偷自動選牌強化！
    let mut off = EnvState::new(402);
    off.stage = Stage::Blind;
    off.smart_consumable_target = false;
    off.selected_mask = 0;
    off.hand = vec![Card::new(13, 0), Card::new(2, 1)];
    off.consumables.add(Consumable::Tarot(TarotId::TheChariot));
    execute_step_logic(&mut off, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert!(
        off.hand.iter().all(|c| c.enhancement == Enhancement::None),
        "must not auto-target when smart_consumable_target is false"
    );

    // smart_consumable_target = true 但玩家已手動選取 index 1（低牌 2）：必須尊重手動選牌而非改強化 K
    let mut manual = EnvState::new(403);
    manual.stage = Stage::Blind;
    manual.smart_consumable_target = true;
    manual.hand = vec![Card::new(13, 0), Card::new(2, 1)];
    manual.selected_mask = 1 << 1;
    manual.consumables.add(Consumable::Tarot(TarotId::TheChariot));
    execute_step_logic(&mut manual, ACTION_TYPE_USE_CONSUMABLE, 0, &[]);
    assert_eq!(manual.hand[0].enhancement, Enhancement::None);
    assert_eq!(manual.hand[1].enhancement, Enhancement::Steel);
}

#[test]
fn v09_endless_ante_38_clear_and_step_cap() {
    // 1) 一般模式：Ante 7 → 8 回傳 true，Ante 8 回傳 false
    let mut normal = EnvState::new(501);
    normal.endless_mode = false;
    normal.ante = Ante::Seven;
    assert!(normal.advance_ante());
    assert_eq!(normal.ante_num(), 8);
    assert!(!normal.advance_ante());

    // 2) 無盡模式：Ante 8 → 9 回傳 true，Ante 37 → 38 回傳 true，Ante 38 回傳 false（官方通關線 Ante 39 naneinf）
    let mut endless = EnvState::new(502);
    endless.endless_mode = true;
    endless.ante = Ante::Eight;
    endless.endless_ante = 0;
    assert!(endless.advance_ante(), "endless must advance from Ante 8 to 9");
    assert_eq!(endless.ante_num(), 9);
    endless.endless_ante = 29; // ante_num() == 37
    assert_eq!(endless.ante_num(), 37);
    assert!(endless.advance_ante(), "endless must advance from Ante 37 to 38");
    assert_eq!(endless.ante_num(), 38);
    assert!(!endless.advance_ante(), "endless must clear (return false) at Ante 38");

    // 3) 無盡模式步數上限 = MAX_STEPS * 4（6000）：在 MAX_STEPS + 10 不可被截斷，到達 MAX_STEPS * 4 才截斷
    let mut step_state = EnvState::new(503);
    step_state.endless_mode = true;
    execute_step_logic(&mut step_state, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    step_state.episode_step = MAX_STEPS + 10;
    // 用無效動作讓步數 +1（不結束盲注）
    let r_mid = execute_step_logic(&mut step_state, ACTION_TYPE_REROLL, 0, &[]);
    assert!(!r_mid.done, "endless mode must NOT terminate at MAX_STEPS + 11");
    assert_eq!(step_state.stage, Stage::Blind);

    step_state.episode_step = MAX_STEPS * 4 - 1;
    let r_end = execute_step_logic(&mut step_state, ACTION_TYPE_REROLL, 0, &[]);
    assert!(r_end.done, "endless mode must terminate at MAX_STEPS * 4");
    assert_eq!(step_state.stage, Stage::End(GameEnd::Lose));
}

// ============================================================================
// 2. Engine 0.7–0.9 play_best.rs Behavioral Specification Tests
// ============================================================================

#[test]
fn v09_play_best_baron_steel_king_plays_low_high_card_and_plasma_prefers_chips() {
    // 1) Baron + Mime + 兩張 Steel King：每張 Steel King 觸發 4 次 ×1.5 (5.06×)，兩張共 ×25.6；
    //    出單張低牌 2 留住兩張 Steel King（~179 分）必須大勝把兩張 K 打出去（60 分）！
    let mut s = EnvState::new(601);
    s.stage = Stage::Blind;
    s.jokers.push(JokerSlot::new(JokerId::Baron));
    s.jokers.push(JokerSlot::new(JokerId::Mime));
    let mut sk1 = Card::new(13, 0);
    sk1.enhancement = Enhancement::Steel;
    let mut sk2 = Card::new(13, 1);
    sk2.enhancement = Enhancement::Steel;
    s.hand = vec![sk1, sk2, Card::new(2, 2), Card::new(4, 3)];
    let m = smart_play_best_mask(&s);
    assert_eq!(m.count_ones(), 1, "Baron + Steel Kings should play 1-card High Card");
    assert_eq!((m >> 0) & 1, 0, "must keep Steel King 0 in hand");
    assert_eq!((m >> 1) & 1, 0, "must keep Steel King 1 in hand");

    // 2) Plasma Deck：((chips + mult)/2)^2 讓高 Chips 牌型分數遠大於一般牌組
    let mut plasma = EnvState::new_with_config(602, DeckType::Plasma, Stake::White);
    plasma.stage = Stage::Blind;
    let mut stunt = JokerSlot::new(JokerId::Stuntman);
    stunt.ab.chips = 250.0;
    plasma.jokers.push(stunt);
    plasma.hand = vec![Card::new(1, 0), Card::new(2, 1)];
    let pr = PokerRules::default();
    let (sc_plasma, _) = estimate_play_score(&plasma, 1, &pr);
    let mut red = plasma.clone();
    red.deck_type = DeckType::Red;
    let (sc_red, _) = estimate_play_score(&red, 1, &pr);
    assert!(
        sc_plasma > sc_red * 10.0,
        "Plasma balance formula ((chips+mult)/2)^2 must vastly exceed Red chips*mult: {sc_plasma} vs {sc_red}"
    );
}

#[test]
fn v09_play_best_attaches_stone_card_and_scores_endless_jokers() {
    // Stone card (+50 Chips) 應附加到未滿 5 張的對子上
    let mut s = EnvState::new(603);
    s.stage = Stage::Blind;
    let mut stone = Card::new(2, 0);
    stone.enhancement = Enhancement::Stone;
    s.hand = vec![Card::new(10, 0), Card::new(10, 1), stone, Card::new(4, 2)];
    let m = smart_play_best_mask(&s);
    assert_eq!((m >> 2) & 1, 1, "Stone card should be attached for +50 free Chips");

    // Endless 關鍵小丑（Triboulet + SockAndBuskin + Dusk on last hand）預估分必須顯著高於無小丑
    let mut base = EnvState::new(604);
    base.stage = Stage::Blind;
    base.plays_left = 1;
    base.hand = vec![Card::new(13, 0), Card::new(13, 1), Card::new(3, 2), Card::new(3, 3)];
    let pr = PokerRules::default();
    let (sc_plain, _) = estimate_play_score(&base, 0b0011, &pr);

    let mut trib = base.clone();
    trib.jokers.push(JokerSlot::new(JokerId::Triboulet));
    trib.jokers.push(JokerSlot::new(JokerId::SockAndBuskin));
    trib.jokers.push(JokerSlot::new(JokerId::DuskJoker));
    let (sc_trib, _) = estimate_play_score(&trib, 0b0011, &pr);
    assert!(
        sc_trib > sc_plain * 20.0,
        "Triboulet + SockAndBuskin + Dusk(last hand) must multiply King pair massively: {sc_trib} vs {sc_plain}"
    );
}

#[test]
fn v09_optimize_joker_order_tiers_polychrome_and_blueprint() {
    let mut s = EnvState::new(605);
    let mut poly_plus = JokerSlot::new(JokerId::JollyJoker);
    poly_plus.edition = Edition::Polychrome;
    let plain_plus = JokerSlot::new(JokerId::GreenJoker);
    // 非預設清單中的小丑但動態累積了 ab.x_mult > 1.0，也必須歸類在 xMult 層（殺掉 is_xmult_slot 的 > → < / == 異變）
    let mut dynamic_x = JokerSlot::new(JokerId::Joker);
    dynamic_x.ab.x_mult = 2.5;
    let baron = JokerSlot::new(JokerId::Baron);
    let bp = JokerSlot::new(JokerId::Blueprint);
    let dag = JokerSlot::new(JokerId::Ceremonial);
    s.jokers = vec![dag, baron, poly_plus, bp, dynamic_x, plain_plus];

    optimize_joker_order(&mut s);
    let ids: Vec<JokerId> = s.jokers.iter().map(|j| j.id).collect();
    assert_eq!(
        ids,
        vec![
            JokerId::GreenJoker,
            JokerId::JollyJoker,
            JokerId::Blueprint,
            JokerId::Baron,
            JokerId::Joker,
            JokerId::Ceremonial,
        ]
    );

    // 0.10：Brainstorm + 兩張 Blueprint 鏈式複製最強 xMult（Cavendish 放 slot 0，兩張 Blueprint 緊貼 Brainstorm 左側，
    // 全部複製 Cavendish 且都在 GreenJoker +Mult 之後觸發！）
    let mut s2 = EnvState::new(606);
    s2.jokers = vec![
        JokerSlot::new(JokerId::Brainstorm),
        JokerSlot::new(JokerId::Cavendish),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::Blueprint),
        JokerSlot::new(JokerId::GreenJoker),
    ];
    optimize_joker_order(&mut s2);
    let ids2: Vec<JokerId> = s2.jokers.iter().map(|j| j.id).collect();
    assert_eq!(
        ids2,
        vec![
            JokerId::Cavendish,
            JokerId::GreenJoker,
            JokerId::Blueprint,
            JokerId::Blueprint,
            JokerId::Brainstorm,
        ]
    );
}

#[test]
fn v09_smart_discard_protects_flush_draw_blue_seal_baron_stm_and_wild() {
    // 1) 4 張同花聽牌 + 1 張 Wild + 2 張異花雜牌：必須保留 4 張黑桃與 Wild，只棄 2 張異花雜牌
    let mut s = EnvState::new(607);
    s.stage = Stage::Blind;
    let mut wild = Card::new(2, 1);
    wild.enhancement = Enhancement::Wild;
    s.hand = vec![
        Card::new(13, 0), // ♠
        Card::new(11, 0), // ♠
        Card::new(8, 0),  // ♠
        Card::new(5, 0),  // ♠
        wild,             // Wild（也受同花保護）
        Card::new(4, 2),  // ♥ 雜牌
        Card::new(3, 3),  // ♣ 雜牌
    ];
    let m = smart_discard_best_mask(&s);
    assert_eq!(m, (1 << 5) | (1 << 6), "must keep 4-card flush draw + Wild and discard only 2 off-suit junk cards");

    // 2) Blue Seal + Baron King + ShootTheMoon Queen 保護；6 張低雜牌中 debuffed Ace（keep=-26）必須比未 debuff Ace（keep=14）優先棄（上限 5 張）
    let mut s2 = EnvState::new(608);
    s2.stage = Stage::Blind;
    s2.jokers.push(JokerSlot::new(JokerId::Baron));
    s2.jokers.push(JokerSlot::new(JokerId::ShootTheMoon));
    let mut blue = Card::new(2, 0);
    blue.seal = Seal::Blue;
    let mut debuffed_ace = Card::new(1, 2);
    debuffed_ace.debuffed = true;
    s2.hand = vec![
        blue,               // 0: Blue Seal 保護
        Card::new(13, 1),   // 1: Baron K 保護
        Card::new(12, 2),   // 2: ShootTheMoon Q 保護
        Card::new(10, 0),   // 3: 未 debuff 10（keep=10，6 張無對子雜牌中最高，應被保留）
        Card::new(9, 3),    // 4: 雜牌
        Card::new(8, 1),    // 5: 雜牌
        Card::new(7, 2),    // 6: 雜牌
        Card::new(6, 3),    // 7: 雜牌
        debuffed_ace,       // 8: debuffed Ace（keep=-26，必在 5 張棄牌內）
    ];
    let m2 = smart_discard_best_mask(&s2);
    assert_eq!(m2, (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8), "must protect Blue Seal/Baron K/STM Q + clean Ace and discard debuffed Ace + 4 low junk");

    // 3) 全部都是高保留分牌（全對子）：把 forced 放在 index 1（且點數 6 > index 0 的 5），
    //    有 keep -= 10 時 index 1 (206-10=196) < index 0 (205)，必棄 forced index 1（且只棄 1 張）
    let mut s3 = EnvState::new(609);
    s3.stage = Stage::Blind;
    let mut forced_six = Card::new(6, 0);
    forced_six.forced = true;
    s3.hand = vec![
        Card::new(5, 0),
        forced_six,
        Card::new(5, 1),
        Card::new(6, 1),
    ];
    let m3 = smart_discard_best_mask(&s3);
    assert_eq!(m3, 1 << 1, "when all cards are protected pairs, forced 6 (keep=196) must be discarded over unforced 5 (keep=205)");
}

#[test]
fn v09_smart_consumable_auto_targets_cover_all_tarots_and_spectrals() {
    // 建立一組特徵分明的手牌：
    // 0: 2♣（最低雜牌）
    // 1: 3♦（低雜牌）
    // 2: Q♥（給 Strength 變 K）
    // 3: K♠（未強化無封）
    // 4: Red-Seal Steel K♠（最強牌）
    let mut best_k = Card::new(13, 0);
    best_k.enhancement = Enhancement::Steel;
    best_k.seal = Seal::Red;
    best_k.edition = Edition::Foil;
    let hand = vec![
        Card::new(2, 3),
        Card::new(3, 1),
        Card::new(12, 2),
        Card::new(13, 0),
        best_k,
    ];

    let pick_for = |c: Consumable| -> u32 {
        let mut s = EnvState::new(700);
        s.stage = Stage::Blind;
        s.smart_consumable_target = true;
        s.hand = hand.clone();
        prepare_smart_consumable_selection(&mut s, &c);
        s.selected_mask
    };

    // Hanged Man：刪最低兩張雜牌（0, 1），絕不刪 Steel King（4）
    let hm = pick_for(Consumable::Tarot(TarotId::TheHangedMan));
    assert_eq!(hm.count_ones(), 2);
    assert_eq!(hm, (1 << 0) | (1 << 1));

    // Strength：優先升級 Q(2) 與低雜/次高牌，絕不選 K(3, 4) 變 A
    let st = pick_for(Consumable::Tarot(TarotId::Strength));
    assert_eq!((st >> 2) & 1, 1, "Strength must pick Queen to upgrade to King");
    assert_eq!((st >> 3) & 1, 0, "Strength must not upgrade King to Ace");
    assert_eq!((st >> 4) & 1, 0, "Strength must not upgrade Steel King to Ace");

    // Chariot：優先給未強化 K(3)，不覆蓋已是 Steel 的 K(4)
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheChariot)), 1 << 3);

    // Justice：給未強化 K(3)（不覆蓋 Steel K(4)）
    assert_eq!(pick_for(Consumable::Tarot(TarotId::Justice)), 1 << 3);

    // Devil / Tower：給最低未強化牌 2♣(0)
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheDevil)), 1 << 0);
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheTower)), 1 << 0);

    // Empress / Hierophant / Magician：給未強化高牌 Q(2) 與 K(3)，不覆蓋 Steel K(4)
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheEmpress)), (1 << 2) | (1 << 3));
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheHierophant)), (1 << 2) | (1 << 3));
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheMagician)), (1 << 2) | (1 << 3));

    // Lovers：給未強化高牌 K(3)
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheLovers)), 1 << 3);

    // Suit Tarots（TheWorld -> Spades=0）：挑非黑桃的 3 張牌（0, 1, 2）
    assert_eq!(pick_for(Consumable::Tarot(TarotId::TheWorld)), (1 << 0) | (1 << 1) | (1 << 2));

    // DejaVu（Red Seal）：給無封的 K(3)，不覆蓋已有紅封的 K(4)
    assert_eq!(pick_for(Consumable::Spectral(SpectralId::DejaVu)), 1 << 3);

    // Cryptid：直接複製最強牌 Red-Seal Steel K(4)
    assert_eq!(pick_for(Consumable::Spectral(SpectralId::Cryptid)), 1 << 4);

    // Trance（Blue Seal）與 Medium（Purple Seal）：給無封低牌 2♣(0)
    assert_eq!(pick_for(Consumable::Spectral(SpectralId::Trance)), 1 << 0);
    assert_eq!(pick_for(Consumable::Spectral(SpectralId::Medium)), 1 << 0);

    // Talisman（Gold Seal）：給無封高牌 K(3)
    assert_eq!(pick_for(Consumable::Spectral(SpectralId::Talisman)), 1 << 3);

    // Aura：跳過已有 Foil 的 K(4)，給最高價值的 Base 牌 K(3)
    assert_eq!(pick_for(Consumable::Spectral(SpectralId::Aura)), 1 << 3);
}
