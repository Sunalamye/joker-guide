//! 歷史 bug → 性質測試（property tests）
//!
//! 每個性質對應 git 歷史中修過的一個 bug 類別，在隨機可達狀態上驗證，
//! 讓同類 bug 無論從哪條路徑回來都會被抓到。
//!
//! | 性質 | 來源 commit | 原 bug |
//! |---|---|---|
//! | B1 | d5d494b, 5142733 | PLAY 後未清除選牌；空選牌時自動選第一張 |
//! | B2 | 5767f67 | 空棄牌 / 空出牌被 mask 允許（reward hack） |
//! | B3 | 3237bc2 | 商店 mask 未檢查金錢 / 槽位 / Eternal |
//! | B4 | c107d8e | TheClub / TheSpade 花色對調 |
//! | B5 | c107d8e | 64 個無效果 Joker 可在商店買到（reward hack） |
//! | B6 | c107d8e | JokerId::from_index 用 unsafe transmute |
//! | B7 | HSM-2 | 單步事件閂鎖跨步殘留，污染 EnvInfo |
//! | B8 | step.rs 註解「Boss 嚴禁跳過」 | Boss 可被跳過 |
//! | B9 | step.rs 註解「同關內絕不重洗」 | 關卡中途重洗牌庫 |
//! | B10 | step.rs 註解「殭屍槽位」 | 已摧毀的 Joker 仍佔槽位、可賣錢 |
//! | B11 | HSM-9 | Boss 進入 Boss Blind 前不可見 / 跳過 Big 時提前生效 |
//! | B12 | HSM-17, 6847afc | SELECT 無限迴圈；不合法 USE 清除選牌 |

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    use crate::game::{
        BlindType, BossBlind, JokerId, Shop, Stage, ACTION_TYPE_COUNT,
        ACTION_TYPE_DISCARD, ACTION_TYPE_PLAY, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND,
        ACTION_TYPE_SELL_JOKER, ACTION_TYPE_SKIP_BLIND, ACTION_TYPE_USE_CONSUMABLE,
        CONSUMABLE_SLOT_COUNT, HAND_SIZE, JOKER_SLOTS, SHOP_JOKER_COUNT,
    };
    use crate::game::joker::JOKER_COUNT;
    use crate::game::joker_def::has_implemented_effect;
    use crate::service::invariant_tests::{fingerprint, legal_actions, run_game_until, Report};
    use crate::service::{action_mask_from_state, build_selected_hand, execute_step_logic, EnvState};

    const OFF: crate::service::action_mask::MaskOffsets = crate::service::action_mask::mask_offsets();
    const SHOP_START: usize = OFF.buy;
    const SELL_START: usize = OFF.sell;
    const VOUCHER_IDX: usize = OFF.voucher;

    /// 隨機可達狀態：隨機 seed / 探索率 / 起始豐富度，跑隨機步數後停下
    fn reachable_state() -> impl Strategy<Value = EnvState> {
        (1u64..u64::MAX, 0.0f64..1.0, any::<bool>(), 0usize..250).prop_map(|(seed, explore, enrich, stop)| {
            // 偏好仍在進行中的對局：若停下時已結束，就把停止點減半重跑
            let mut stop = stop;
            loop {
                let s = run_game_until(seed, explore, enrich, false, &mut Report::default(), stop);
                if !matches!(s.stage, Stage::End(_)) || stop == 0 {
                    return s;
                }
                stop /= 2;
            }
        })
    }

    fn not_done(s: &EnvState) -> bool {
        !matches!(s.stage, Stage::End(_))
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 256, max_global_rejects: 50_000, .. ProptestConfig::default() })]

        /// B1: PLAY / DISCARD 生效後選牌必清空；空選牌時 PLAY / DISCARD 是 no-op（不會自動選牌）
        #[test]
        fn b1_play_discard_clear_selection_and_never_autoselect(s in reachable_state(), choice: u32) {
            prop_assume!(s.stage == Stage::Blind && !s.hand.is_empty());
            for t in [ACTION_TYPE_PLAY, ACTION_TYPE_DISCARD] {
                let mut empty = s.clone();
                empty.selected_mask = 0;
                let fp = fingerprint(&empty);
                execute_step_logic(&mut empty, t, 0, &[]);
                prop_assert_eq!(fingerprint(&empty), fp, "action {} with empty selection changed state", t);
            }
            let mut c = s.clone();
            if c.selected_mask == 0 {
                execute_step_logic(&mut c, ACTION_TYPE_SELECT, choice | 1, &[]);
            }
            let legal = action_mask_from_state(&c, false).data;
            for t in [ACTION_TYPE_PLAY, ACTION_TYPE_DISCARD] {
                if legal[t as usize] > 0.5 {
                    let mut d = c.clone();
                    execute_step_logic(&mut d, t, 0, &[]);
                    prop_assert_eq!(d.selected_mask, 0, "selection survived action {}", t);
                }
            }
        }

        /// B2: mask 允許 PLAY / DISCARD ⇒ 已有選牌且有剩餘次數
        #[test]
        fn b2_play_discard_mask_requires_selection(s in reachable_state()) {
            let m = action_mask_from_state(&s, false).data;
            if m[ACTION_TYPE_PLAY as usize] > 0.5 {
                prop_assert!(s.selected_mask != 0 && s.plays_left > 0);
            }
            if m[ACTION_TYPE_DISCARD as usize] > 0.5 {
                prop_assert!(s.selected_mask != 0 && s.discards_left > 0);
            }
        }

        /// B3: 商店 mask 只允許負擔得起、有空槽、非 Eternal 的交易；合法購買後金錢不低於負債下限
        #[test]
        fn b3_shop_mask_respects_money_slots_eternal(s in reachable_state()) {
            prop_assume!(s.stage == Stage::Shop);
            let m = action_mask_from_state(&s, false).data;
            for i in 0..SHOP_JOKER_COUNT {
                if m[SHOP_START + i] > 0.5 {
                    let item = &s.shop.items[i];
                    prop_assert!(s.can_afford(item.cost));
                    prop_assert!(crate::service::step::shop_item_has_room(&s, item));
                }
            }
            for i in 0..JOKER_SLOTS {
                if m[SELL_START + i] > 0.5 {
                    prop_assert!(i < s.jokers.len() && !s.jokers[i].is_eternal);
                }
            }
            if m[VOUCHER_IDX] > 0.5 {
                let v = s.shop_vouchers.first().copied().expect("voucher legal but none in shop");
                prop_assert!(s.can_afford(s.voucher_effects.apply_discount(v.cost()).max(1)));
            }
            for (t, aid) in legal_actions(&s, 1) {
                let mut c = s.clone();
                execute_step_logic(&mut c, t, aid, &[]);
                // 花錢的動作不能讓錢低於負債上限；賣掉 Credit Card 時錢會增加但上限歸零，
                // 遊戲允許這種狀態（之後只是不能再花錢），所以只檢查「錢有減少」的動作
                prop_assert!(c.money >= -c.debt_limit() || c.money >= s.money, "type {} left money {}", t, c.money);
            }
        }

        /// B7: 單步閂鎖只在對應動作那一步有值
        #[test]
        fn b7_step_latches_do_not_leak(s in reachable_state()) {
            prop_assume!(not_done(&s));
            for (t, aid) in legal_actions(&s, 1) {
                let mut c = s.clone();
                execute_step_logic(&mut c, t, aid, &[]);
                if t != ACTION_TYPE_SKIP_BLIND { prop_assert_eq!(c.last_tag_id, -1, "tag latch leaked on {}", t); }
                if t != ACTION_TYPE_USE_CONSUMABLE && t != ACTION_TYPE_SELECT_BLIND && t != crate::game::ACTION_TYPE_PICK_PACK_CARD {
                    // SELECT_BLIND 可能觸發 Cerulean 強制使用消耗品；卡包裡的 Tarot / Spectral 選了就當場使用
                    prop_assert_eq!(c.last_consumable_id, -1, "consumable latch leaked on {}", t);
                }
                if t != ACTION_TYPE_SELL_JOKER { prop_assert_eq!(c.last_sold_joker_id, -1, "sold latch leaked on {}", t); }
            }
        }

        /// B8: 即將面對 Boss 時永遠不能跳過
        #[test]
        fn b8_boss_never_skippable(s in reachable_state()) {
            if s.stage == Stage::PreBlind && s.next_blind() == BlindType::Boss {
                let m = action_mask_from_state(&s, false).data;
                prop_assert_eq!(m[ACTION_TYPE_SKIP_BLIND as usize], 0.0);
                let mut c = s.clone();
                prop_assert!(c.skip_blind().is_none());
            }
        }

        /// B9: 關卡進行中 SELECT / PLAY / DISCARD 不會讓牌庫變多（不重洗）
        #[test]
        fn b9_no_reshuffle_inside_blind(s in reachable_state(), choice: u32) {
            prop_assume!(s.stage == Stage::Blind);
            for (t, aid) in legal_actions(&s, choice) {
                if !matches!(t, ACTION_TYPE_SELECT | ACTION_TYPE_PLAY | ACTION_TYPE_DISCARD) { continue; }
                let mut c = s.clone();
                execute_step_logic(&mut c, t, aid, &[]);
                if c.stage == Stage::Blind {
                    prop_assert!(c.deck.len() <= s.deck.len(), "deck grew {} -> {} on {}", s.deck.len(), c.deck.len(), t);
                }
            }
        }

        /// B10: 任何一步之後都沒有已摧毀（disabled）的 Joker 殘留
        #[test]
        fn b10_no_zombie_jokers(s in reachable_state(), choice: u32) {
            for (t, aid) in legal_actions(&s, choice) {
                let mut c = s.clone();
                execute_step_logic(&mut c, t, aid, &[]);
                prop_assert!(c.jokers.iter().all(|j| j.enabled), "zombie joker after {}", t);
            }
        }

        /// B11: Boss 在 Ante 內一直可見，且只在 Boss Blind 中生效
        #[test]
        fn b11_boss_visible_and_scoped(s in reachable_state()) {
            prop_assume!(not_done(&s));
            prop_assert!(s.visible_boss().is_some() || s.boss_blind.is_none(), "no boss visible");
            if s.stage == Stage::Blind && s.blind_type != Some(BlindType::Boss) {
                prop_assert!(s.boss_blind.is_none());
            }
        }

        /// B12: 有選牌時不能再 SELECT；不合法的 USE_CONSUMABLE 不會清掉選牌
        #[test]
        fn b12_selection_lock(s in reachable_state(), choice: u32, slot in 0u32..2) {
            prop_assume!(s.stage == Stage::Blind && !s.hand.is_empty());
            let mut c = s.clone();
            if c.selected_mask == 0 {
                execute_step_logic(&mut c, ACTION_TYPE_SELECT, choice | 1, &[]);
            }
            let m = action_mask_from_state(&c, false).data;
            prop_assert_eq!(m[ACTION_TYPE_SELECT as usize], 0.0);
            let cons_mask_idx = SELL_START + JOKER_SLOTS + 2 + slot as usize;
            if m[cons_mask_idx] < 0.5 {
                let before = c.selected_mask;
                execute_step_logic(&mut c, ACTION_TYPE_USE_CONSUMABLE, slot, &[]);
                prop_assert_eq!(c.selected_mask, before);
            }
        }

        /// B1 (5142733): 選牌遮罩為 0 時永遠選不出任何牌
        #[test]
        fn b1_empty_mask_selects_nothing(seed: u64) {
            let mut s = EnvState::new(seed.max(1));
            s.deal();
            prop_assert!(build_selected_hand(&s.hand, 0).is_empty());
        }

        /// B5: 商店永遠不會出現沒有實作效果的 Joker
        #[test]
        fn b5_shop_only_offers_implemented_jokers(seed: u64) {
            let mut s = EnvState::new(seed.max(1));
            for _ in 0..50 {
                s.refresh_shop();
                for item in &s.shop.items {
                    let j = item.joker.id;
                    prop_assert!(j.is_offerable(), "{:?}", j);
                    prop_assert!(has_implemented_effect(j.to_index()) || j.is_implemented(), "{:?}", j);
                }
            }
        }
    }

    /// B4: 四個花色 Boss 只停用自己的花色（Spades=0, Diamonds=1, Hearts=2, Clubs=3）
    #[test]
    fn b4_suit_bosses_disable_exactly_their_suit() {
        let table = [
            (BossBlind::TheGoad, 0u8),
            (BossBlind::TheWindow, 1),
            (BossBlind::TheHead, 2),
            (BossBlind::TheClub, 3),
        ];
        for (boss, suit) in table {
            for s in 0..4u8 {
                assert_eq!(boss.disables_suit(s), s == suit, "{boss:?} suit {s}");
            }
        }
    }

    /// B6: JokerId 索引雙向一致，越界回傳 None（取代 unsafe transmute）
    #[test]
    fn b6_joker_index_roundtrip() {
        // 0.3 版移除自創 id 後，引擎 id 有空號（None）；有的都要雙向一致
        let mut n = 0;
        for i in 0..JOKER_COUNT {
            if let Some(id) = JokerId::from_index(i) {
                assert_eq!(id.to_index(), i);
                n += 1;
            }
        }
        assert_eq!(n, 150);
        for i in JOKER_COUNT..JOKER_COUNT + 64 {
            assert!(JokerId::from_index(i).is_none());
        }
    }
}

#[cfg(test)]
mod p10_tests {
    use proptest::prelude::*;

    use crate::game::{Stage, ACTION_TYPE_DISCARD, ACTION_TYPE_SELECT};
    use crate::service::invariant_tests::{run_game_until, Report};
    use crate::service::{evaluate_active_hand_type, execute_step_logic};

    proptest! {
        #![proptest_config(ProptestConfig { cases: 256, max_global_rejects: 50_000, .. ProptestConfig::default() })]

        /// P10：SELECT 回報給獎勵函數的 hand_type 必須和 DISCARD 後回報的是同一種量（整手最佳牌型），
        /// 否則 reward 會把「選中牌型 → 整手牌型」誤當成棄牌改善（棄 1 張爛牌就拿正獎勵）。
        #[test]
        fn p10_select_reports_whole_hand_type(seed in 1u64..u64::MAX, explore in 0.0f64..1.0, stop in 0usize..200, choice: u32) {
            let s = run_game_until(seed, explore, false, false, &mut Report::default(), stop);
            prop_assume!(s.stage == Stage::Blind && s.selected_mask == 0 && !s.hand.is_empty());
            let whole_hand = evaluate_active_hand_type(&s);
            let mut c = s.clone();
            let r = execute_step_logic(&mut c, ACTION_TYPE_SELECT, choice | 1, &[]);
            prop_assert_eq!(r.hand_type_id, whole_hand, "SELECT reported the selected subset's type");
            // 對照：DISCARD 回報的也是整手最佳（選牌已清空）
            if c.discards_left > 0 {
                let r2 = execute_step_logic(&mut c, ACTION_TYPE_DISCARD, 0, &[]);
                if c.stage == Stage::Blind {
                    prop_assert_eq!(r2.hand_type_id, evaluate_active_hand_type(&c));
                }
            }
        }
    }
}


#[cfg(test)]
mod compact_obs_tests {
    use proptest::prelude::*;

    use crate::service::invariant_tests::{run_game_until, Report};
    use crate::service::observation::{compress_observation, decompress_observation, write_compact_observation, COMPACT_OBS_SIZE};
    use crate::service::observation_from_state;

    proptest! {
        #![proptest_config(ProptestConfig { cases: 2048, .. ProptestConfig::default() })]

        /// B4：緊湊觀測無損 —— decode(compress(obs)) == obs，逐位元相同
        #[test]
        fn compact_observation_is_lossless(seed in 1u64..u64::MAX, explore in 0.0f64..1.0, enrich: bool, stop in 0usize..300) {
            let s = run_game_until(seed, explore, enrich, false, &mut Report::default(), stop);
            let full = observation_from_state(&s).data;
            let mut c = vec![0f32; COMPACT_OBS_SIZE];
            compress_observation(&full, &mut c);
            prop_assert_eq!(decompress_observation(&c), full);
        }

        /// 直接寫出的緊湊觀測 == 壓縮完整觀測（逐位元；NaN 以位元比較）
        #[test]
        fn compact_direct_matches_compress(seed in 1u64..u64::MAX, explore in 0.0f64..1.0, enrich: bool, stop in 0usize..400) {
            let s = run_game_until(seed, explore, enrich, false, &mut Report::default(), stop);
            let mut a = vec![0f32; COMPACT_OBS_SIZE];
            compress_observation(&observation_from_state(&s).data, &mut a);
            let mut b = vec![1f32; COMPACT_OBS_SIZE];
            write_compact_observation(&s, &mut b);
            let (a, b): (Vec<u32>, Vec<u32>) = (a.iter().map(|x| x.to_bits()).collect(), b.iter().map(|x| x.to_bits()).collect());
            prop_assert_eq!(a, b);
        }
    }
}
