//! 稽核 E/F：計分以外時機的 Joker、利息。來源：Balatro 1.0.1o 遊戲資料（僅本機閱讀，不複製程式碼）。
//! 計分與棄牌的 Joker 由 golden 測試（遊戲自己的程式算出的結果）涵蓋，見 pipeline.rs / joker_events.rs。

use crate::game::{
    BlindType, Card, Consumable, DeckType, JokerId, JokerSlot, PlanetId, Stage, Stake, TagId, VoucherId,
    ACTION_TYPE_REROLL, ACTION_TYPE_SELECT_BLIND, ACTION_TYPE_SELL_JOKER,
};
use crate::service::joker_events::{dollar_bonus, end_of_round, setting_blind};
use crate::service::{execute_step_logic, EnvState};

fn with(jokers: &[JokerId]) -> EnvState {
    let mut s = EnvState::new_with_config(11, DeckType::Red, Stake::White);
    s.jokers = jokers.iter().map(|&j| JokerSlot::new(j)).collect();
    s.consumables.items.clear();
    s
}

#[test]
fn e_interest_follows_the_game() {
    let mut s = with(&[]);
    s.blind_type = Some(BlindType::Big);
    s.plays_left = 0;
    s.discards_left = 0;
    let reward_at = |s: &mut EnvState, money: i64| {
        s.money = money;
        s.calc_reward()
    };
    let base = reward_at(&mut s, 0);
    // 每 $5 給 $1，最多 $5
    assert_eq!(reward_at(&mut s, 4) - base, 0);
    assert_eq!(reward_at(&mut s, 23) - base, 4);
    assert_eq!(reward_at(&mut s, 80) - base, 5);
    // Seed Money：算到 $50；Money Tree：$100
    s.voucher_effects.buy(VoucherId::SeedMoney);
    assert_eq!(reward_at(&mut s, 80) - base, 10);
    s.voucher_effects.buy(VoucherId::MoneyTree);
    assert_eq!(reward_at(&mut s, 200) - base, 20);
    // To the Moon：每 $5 多 $1
    let mut t = with(&[JokerId::ToTheMoon]);
    t.blind_type = Some(BlindType::Big);
    t.plays_left = 0;
    t.discards_left = 0;
    t.money = 0;
    let b0 = t.calc_reward();
    t.money = 23;
    assert_eq!(t.calc_reward() - b0, 8);
}

#[test]
fn f_round_end_and_shop_events() {
    // 回合結束
    let mut s = with(&[JokerId::Egg, JokerId::GiftCard, JokerId::Popcorn, JokerId::TurtleBean, JokerId::Rocket]);
    let sell: Vec<i64> = s.jokers.iter().map(|j| j.sell_value).collect();
    end_of_round(&mut s, true);
    assert_eq!(s.jokers[0].sell_value, sell[0] + 3 + 1); // Egg +3、Gift Card +1
    assert_eq!(s.jokers[1].sell_value, sell[1] + 1);
    assert_eq!(s.jokers[2].ab.mult, 16.0); // Popcorn −4
    assert_eq!(s.jokers[3].ab.n, 4); // Turtle Bean −1
    assert_eq!(s.jokers[4].ab.n, 3); // Rocket +2（打過 Boss）

    let mut s = with(&[JokerId::Campfire, JokerId::Hit_The_Road, JokerId::InvisibleJoker, JokerId::ToDoList]);
    s.jokers[0].ab.x_mult = 2.0;
    s.jokers[1].ab.x_mult = 3.0;
    s.jokers[3].ab.n = 1;
    end_of_round(&mut s, true);
    assert_eq!(s.jokers[0].ab.x_mult, 1.0); // Campfire 在打過 Boss 後歸 1
    assert_eq!(s.jokers[1].ab.x_mult, 1.0); // Hit the Road 每回合歸 1
    assert_eq!(s.jokers[2].ab.n, 1); // Invisible Joker 經過 1 回合
    assert_ne!(s.jokers[3].ab.n, 1); // To Do List 換一個不同的牌型

    // Gros Michel 滅絕後才會出現 Cavendish
    let mut s = with(&[JokerId::Gros_Michel]);
    s.fixed_roll = Some(0.0);
    assert!(s.joker_exclusions(&[]).contains(&JokerId::Cavendish));
    end_of_round(&mut s, false);
    assert!(s.jokers.is_empty() && s.gros_michel_extinct);
    assert!(s.joker_exclusions(&[]).contains(&JokerId::Gros_Michel));

    // 結算的錢：Golden +4、Cloud 9 每張 9 +1、Delayed（沒棄牌）每剩餘棄牌 +2、Satellite 每種用過的星球 +1
    let mut s = with(&[JokerId::GoldenJoker, JokerId::CloudNine, JokerId::Delayed, JokerId::Satellite]);
    s.deck = vec![Card::new(9, 0), Card::new(9, 1), Card::new(2, 0)];
    s.hand.clear();
    s.discarded.clear();
    s.discards_used_this_blind = 0;
    s.discards_left = 3;
    s.planet_used_hand_types = 0b101;
    assert_eq!(dollar_bonus(&s), 4 + 2 + 6 + 2);

    // 設定 Blind：Ceremonial 吃掉右邊的、Madness（非 Boss）、Riff-raff、Cartomancer、Marble
    let mut s = with(&[JokerId::Ceremonial, JokerId::Joker, JokerId::Cartomancer, JokerId::MarbleJoker]);
    let victim_sell = s.jokers[1].sell_value;
    let deck_before = s.deck.len();
    setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 3);
    assert_eq!(s.jokers[0].ab.mult, 2.0 * victim_sell as f64);
    assert_eq!(s.consumables.items.len(), 1);
    assert_eq!(s.deck.len(), deck_before + 1);
    let mut s = with(&[JokerId::Madness, JokerId::Joker]);
    setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 1);
    assert_eq!(s.jokers[0].ab.x_mult, 1.5);
    let mut s = with(&[JokerId::Madness, JokerId::Joker]);
    setting_blind(&mut s, true); // Boss Blind：Madness 不動
    assert_eq!(s.jokers.len(), 2);
    let mut s = with(&[JokerId::RiffRaff]);
    setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 3);
    assert!(s.jokers[1..].iter().all(|j| j.id.rarity() == 1));

    // 商店：Flash 每次重抽 +2；賣出：Campfire +0.25
    let mut s = with(&[JokerId::Flash, JokerId::Campfire, JokerId::Joker]);
    s.stage = Stage::Shop;
    s.money = 50;
    execute_step_logic(&mut s, ACTION_TYPE_REROLL, 0, &[]);
    assert_eq!(s.jokers[0].ab.mult, 2.0);
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 2, &[]);
    assert_eq!(s.jokers[1].ab.x_mult, 1.25);

    // 消耗品：Constellation 每用一張星球 +0.1
    let mut s = with(&[JokerId::Constellation]);
    crate::service::joker_events::consumable_used(&mut s, &Consumable::Planet(PlanetId::Mercury), 0);
    assert!((s.jokers[0].ab.x_mult - 1.1).abs() < 1e-12);
    // 加牌：Hologram 每張 +0.25
    let mut s = with(&[JokerId::Hologram]);
    crate::service::joker_events::playing_cards_added(&mut s, 2);
    assert_eq!(s.jokers[0].ab.x_mult, 1.5);
}

#[test]
fn f_passive_jokers() {
    // Juggler +1、Troubadour +2、Merry Andy −1、Stuntman −2 手牌上限
    // （手牌上限在觀測裡最多 8 格，所以從 2 張 Stuntman 的 4 張開始比）
    let low = [JokerId::Stuntman, JokerId::Stuntman];
    let base = with(&low).effective_hand_size() as i32;
    assert_eq!(base, 4);
    for (j, d) in [(JokerId::Juggler, 1), (JokerId::Troubadour, 2), (JokerId::Merry, -1), (JokerId::Stuntman, -2)] {
        let mut v = low.to_vec();
        v.push(j);
        assert_eq!(with(&v).effective_hand_size() as i32 - base, d, "{j:?}");
    }
    // Drunkard +1 棄牌、Merry Andy +3 棄牌、Troubadour −1 出牌、Burglar +3 出牌且 0 棄牌
    let start = |jokers: &[JokerId]| {
        let mut s = with(jokers);
        s.stage = Stage::PreBlind;
        s.blind_type = None;
        execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        (s.plays_left, s.discards_left)
    };
    let (p0, d0) = start(&[]);
    assert_eq!(start(&[JokerId::Drunkard]), (p0, d0 + 1));
    assert_eq!(start(&[JokerId::Merry]), (p0, d0 + 3));
    assert_eq!(start(&[JokerId::Troubadour]), (p0 - 1, d0));
    assert_eq!(start(&[JokerId::Burglar]), (p0 + 3, 0));
    // Credit Card：可以欠到 −$20
    assert_eq!(with(&[JokerId::CreditCard]).debt_limit(), 20);
    // Chaos the Clown：每個商店一次免費重抽
    let mut s = with(&[JokerId::ChaosTheClown]);
    s.stage = Stage::Shop;
    assert_eq!(s.current_reroll_cost(), 0);
    // Diet Cola：賣掉給 Double Tag
    let mut s = with(&[JokerId::DietCola]);
    s.stage = Stage::Shop;
    s.tags.clear();
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert!(s.tags.iter().any(|t| t.id == TagId::DoubleTag));
    // Invisible Joker：滿 2 回合後賣掉，複製另一張 Joker
    let mut s = with(&[JokerId::InvisibleJoker, JokerId::Joker]);
    s.stage = Stage::Shop;
    s.jokers[0].ab.n = 2;
    execute_step_logic(&mut s, ACTION_TYPE_SELL_JOKER, 0, &[]);
    assert_eq!(s.jokers.len(), 2);
    assert!(s.jokers.iter().all(|j| j.id == JokerId::Joker));
    // Showman：允許重複
    let mut s = with(&[JokerId::Ring_Master, JokerId::Joker]);
    assert!(!s.joker_exclusions(&[]).contains(&JokerId::Joker));
    s.jokers.remove(0);
    assert!(s.joker_exclusions(&[]).contains(&JokerId::Joker));
    // Certificate：回合開始時多一張有封印的牌在手上
    let mut s = with(&[JokerId::Certificate]);
    s.stage = Stage::PreBlind;
    s.blind_type = None;
    execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
    // （手牌已滿 8 張時引擎把它放進牌庫，避免超出觀測格數）
    assert!(s.hand.iter().chain(s.deck.iter()).any(|c| c.seal != crate::game::Seal::None));
}

#[test]
fn f_mr_bones_saves_at_a_quarter() {
    use crate::game::{ACTION_TYPE_PLAY, ACTION_TYPE_SELECT};
    // 最後一手打完時分數 ≥ 目標的 25%：不輸，Mr. Bones 消失
    let mut s = with(&[JokerId::MrBones]);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.plays_left = 1;
    s.score = s.required_score() * 0.3;
    s.hand = vec![Card::new(2, 0), Card::new(5, 1)];
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_PLAY, 0, &[]);
    assert_eq!(s.stage, Stage::PostBlind);
    assert!(s.jokers.is_empty());
    // 不到 25%：輸
    let mut s = with(&[JokerId::MrBones]);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.plays_left = 1;
    s.score = 0.0;
    s.hand = vec![Card::new(2, 0), Card::new(5, 1)];
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_PLAY, 0, &[]);
    assert!(matches!(s.stage, Stage::End(_)));
}

#[test]
fn f_blind_start_marks_removals_and_adds_new_jokers_afterwards() {
    // 新產生的 Joker 不參加這次的 setting_blind（Showman 讓 Riff-raff 可能產生 Riff-raff）
    for seed in 0..200 {
        let mut s = with(&[JokerId::RiffRaff, JokerId::Ring_Master]);
        s.rng = rand::SeedableRng::seed_from_u64(seed);
        setting_blind(&mut s, false);
        assert_eq!(s.jokers.len(), 4, "seed {seed}");
    }
    // 兩張 Riff-raff 共用空位：2 + 2 + 1 = 5
    let mut s = with(&[JokerId::RiffRaff, JokerId::RiffRaff]);
    setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 5);
    // 沒有 Showman：產生的普通 Joker 不重複已持有的
    let mut ids: Vec<JokerId> = s.jokers[2..].iter().map(|j| j.id).collect();
    ids.sort_by_key(|j| *j as usize);
    ids.dedup();
    assert_eq!(ids.len(), 3);
    assert!(!ids.contains(&JokerId::RiffRaff));
    // Ceremonial Dagger 切掉的 Joker 先算成空位；Dagger 拿到它售價的兩倍
    let mut s = with(&[JokerId::Ceremonial, JokerId::Joker, JokerId::RiffRaff, JokerId::Egg]);
    let sell = s.jokers[1].sell_value;
    setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 3 + 2);
    assert_eq!(s.jokers[0].ab.mult, 2.0 * sell as f64);
    assert_eq!(s.jokers[1].id, JokerId::RiffRaff);
    // Madness 摧毀的 Joker 不釋出這次的空位
    let mut s = with(&[JokerId::Madness, JokerId::Joker, JokerId::RiffRaff, JokerId::Egg, JokerId::Banner]);
    setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 4);
    assert_eq!(s.jokers[0].ab.x_mult, 1.5);
}

#[test]
fn f_blind_start_skips_marked_jokers_and_counts_copied_burglars() {
    // Madness 標記 Cartomancer（唯一可摧毀的）後，Blueprint 複製它也不再產生 Tarot
    let mut s = with(&[JokerId::Madness, JokerId::Blueprint, JokerId::Cartomancer]);
    s.jokers[0].is_eternal = true;
    s.jokers[1].is_eternal = true;
    let r = setting_blind(&mut s, false);
    assert_eq!(s.jokers.len(), 2);
    assert!(s.consumables.items.is_empty());
    assert_eq!(r.burglars, 0);
    // Blueprint 複製 Burglar：兩次
    let mut s = with(&[JokerId::Blueprint, JokerId::Burglar]);
    assert_eq!(setting_blind(&mut s, false).burglars, 2);
    // Ceremonial Dagger 先切掉右邊的 Burglar：不觸發
    let mut s = with(&[JokerId::Ceremonial, JokerId::Burglar]);
    assert_eq!(setting_blind(&mut s, false).burglars, 0);
    assert_eq!(s.jokers.len(), 1);
}

#[test]
fn f_glass_destroyed_by_sixth_sense_counts_as_shattered() {
    use crate::game::{Enhancement, ACTION_TYPE_PLAY, ACTION_TYPE_SELECT};
    let mut s = with(&[JokerId::Sixth, JokerId::GlassJoker]);
    s.stage = Stage::Blind;
    s.blind_type = Some(BlindType::Small);
    s.plays_left = 4;
    s.hands_played_this_blind = 0;
    s.fixed_roll = Some(0.99); // Glass 自己不會碎
    let mut six = Card::new(6, 1);
    six.enhancement = Enhancement::Glass;
    s.hand = vec![six, Card::new(2, 0), Card::new(9, 3)];
    execute_step_logic(&mut s, ACTION_TYPE_SELECT, 0b1, &[]);
    execute_step_logic(&mut s, ACTION_TYPE_PLAY, 0, &[]);
    assert_eq!(s.jokers[1].ab.x_mult, 1.75);
    assert!(!s.hand.iter().chain(s.deck.iter()).any(|c| c.enhancement == Enhancement::Glass));
}
