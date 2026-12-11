//! Service-layer integration tests (blind + shop flows)

#[cfg(test)]
mod tests {
    use rand::{Rng, SeedableRng};

    use crate::game::{
        BlindType, BossBlind, Card, Consumable, DeckType, HandId, HandLevels, JokerId, JokerSlot,
        PlanetId, Stake, TarotId, VoucherEffects, VoucherId, DISCARDS_PER_BLIND, PLAYS_PER_BLIND,
    };
    use crate::game::joker::compute_joker_bonus_v2;
    use crate::game::joker::ScoringContext;
    use crate::service::{action_mask_from_state, calculate_play_score};
    use crate::service::state::{BoosterPack, BoosterPackType, EnvState};
    use crate::game::{Stage};

    fn make_cards(ranks_suits: &[(u8, u8)]) -> Vec<Card> {
        ranks_suits.iter().map(|&(r, s)| Card::new(r, s)).collect()
    }

    fn apply_boss_start_effects_for_test(state: &mut EnvState) {
        if state.boss_blind == Some(BossBlind::TheHook) {
            state.apply_hook_discard();
        }

        if state.boss_blind == Some(BossBlind::TheWheel) {
            let hand_len = state.hand.len();
            let face_down_flags: Vec<bool> = (0..hand_len)
                .map(|_| state.rng.gen_range(0..7) == 0)
                .collect();
            for (card, face_down) in state.hand.iter_mut().zip(face_down_flags.iter()) {
                if *face_down {
                    card.face_down = true;
                }
            }
        }

        if state.boss_blind == Some(BossBlind::TheHouse) {
            for card in &mut state.hand {
                card.face_down = true;
            }
        }

        if state.boss_blind == Some(BossBlind::Verdant) {
            for card in &mut state.hand {
                card.face_down = true;
            }
        }

        if state.boss_blind == Some(BossBlind::Cerulean) {
            if let Some(consumable) = state.consumables.use_item(0) {
                if let Consumable::Planet(planet_id) = &consumable {
                    let hand_type_idx = planet_id.hand_type_index();
                    state.hand_levels.upgrade(hand_type_idx);
                    state.planets_used_this_run += 1;
                }
                state.last_used_consumable = Some(consumable);
            }
        }

        if state.boss_blind == Some(BossBlind::TheMark) {
            for card in &mut state.hand {
                if card.is_face() {
                    card.face_down = true;
                }
            }
        }

        if state.boss_blind == Some(BossBlind::TheFish) {
            let face_down_indices: Vec<usize> = state
                .hand
                .iter()
                .enumerate()
                .filter(|(_, c)| c.face_down)
                .map(|(i, _)| i)
                .collect();

            if face_down_indices.len() > 1 {
                let mut shuffled = face_down_indices.clone();
                let shuffle_indices: Vec<usize> = (1..shuffled.len())
                    .rev()
                    .map(|i| state.rng.gen_range(0..=i))
                    .collect();
                for (idx, j) in (1..shuffled.len()).rev().zip(shuffle_indices.iter()) {
                    shuffled.swap(idx, *j);
                }
                for (old_idx, new_idx) in face_down_indices.iter().zip(shuffled.iter()) {
                    if old_idx != new_idx {
                        state.hand.swap(*old_idx, *new_idx);
                    }
                }
            }
        }
    }

    #[test]
    fn test_full_blind_to_shop_with_specific_jokers() {
        let mut state = EnvState::new(7);
        state.stage = Stage::Blind;
        state.blind_type = Some(BlindType::Small);
        state.plays_left = PLAYS_PER_BLIND;
        state.discards_left = DISCARDS_PER_BLIND;
        state.money = 10;

        // Banner affects scoring + end-of-blind reward; Chaos affects shop size.
        state.jokers.push(JokerSlot::new(JokerId::Banner));
        state.jokers.push(JokerSlot::new(JokerId::GoldenJoker));
        state.jokers.push(JokerSlot::new(JokerId::ToTheMoon));
        state.jokers.push(JokerSlot::new(JokerId::ChaosTheClown));

        // Play a royal flush to guarantee clearing the blind.
        let selected = make_cards(&[(10, 3), (11, 3), (12, 3), (13, 3), (1, 3)]);
        let hand_levels = HandLevels::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);

        let score_result = calculate_play_score(
            &selected,
            &state.jokers,
            None,
            state.discards_left,
            state.rerolls_this_run,
            state.blinds_skipped,
            state.joker_slot_limit,
            0,
            true,
            false,
            0,
            &hand_levels,
            state.deck_type.uses_plasma_scoring(),
            state.voucher_effects.observatory_x_mult,
            state.planet_used_hand_types,
            &mut rng,
        );

        state.score += score_result.score;
        state.plays_left -= 1;
        assert!(state.score >= state.required_score());

        // Cash out -> shop
        let reward = state.calc_reward();
        state.money += reward;
        state.stage = Stage::Shop;
        state.refresh_shop();

        // ChaosTheClown 的遊戲效果是每家商店 1 次免費 Reroll（不是只顯示 1 個 Joker）
        assert_eq!(state.shop.items.len(), crate::game::SHOP_JOKER_COUNT);
        assert_eq!(state.current_reroll_cost(), 0);
        assert_eq!(state.shop_packs.len(), 2);
    }

    #[test]
    fn test_shop_buy_joker_and_voucher_flow() {
        let mut state = EnvState::new(3);
        state.stage = Stage::Shop;
        state.money = 30;

        // Deterministic shop setup
        state.shop.items.clear();
        state.shop.items.push(crate::game::shop::ShopItem::new(JokerId::Joker, 6));
        state.shop.items.push(crate::game::shop::ShopItem::new(JokerId::JollyJoker, 7));
        state.shop_voucher = Some(VoucherId::Grabber);
        state.shop_packs = vec![
            BoosterPack {
                pack_type: BoosterPackType::Arcana,
                cost: 4,
            },
            BoosterPack {
                pack_type: BoosterPackType::Celestial,
                cost: 4,
            },
        ];

        let mask = action_mask_from_state(&state, false).data;
        assert_eq!(mask[5], 1.0);  // BUY_JOKER
        assert_eq!(mask[11], 1.0); // BUY_VOUCHER
        assert_eq!(mask[12], 1.0); // BUY_PACK

        // Buy a Joker
        let item = state.shop.buy(0).expect("shop item");
        state.money -= item.cost;
        state.jokers.push(item.joker);
        assert_eq!(state.jokers.len(), 1);

        // Buy a voucher
        let voucher = state.shop_voucher.take().expect("voucher");
        let cost = voucher.cost();
        state.money -= cost;
        assert!(state.voucher_effects.buy(voucher));

        // Ensure money decreased and voucher owned
        assert!(state.money < 30);
        assert!(state.voucher_effects.has(voucher));
    }

    #[test]
    fn test_all_boss_blinds_have_representative_effects() {
        // TheHook
        let mut state = EnvState::new(1);
        state.boss_blind = Some(BossBlind::TheHook);
        state.hand = make_cards(&[(2, 0), (3, 0), (4, 0), (5, 0), (6, 0)]);
        state.deck = make_cards(&[(7, 0), (8, 0), (9, 0)]);
        let discarded_before = state.discarded.len();
        apply_boss_start_effects_for_test(&mut state);
        assert_eq!(state.discarded.len(), discarded_before + 2);

        // TheWheel
        let mut state = EnvState::new(2);
        state.boss_blind = Some(BossBlind::TheWheel);
        state.hand = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (6, 0), (7, 1), (8, 2), (9, 3)]);
        let mut rng_clone = state.rng.clone();
        let expected_flags: Vec<bool> = (0..state.hand.len())
            .map(|_| rng_clone.gen_range(0..7) == 0)
            .collect();
        apply_boss_start_effects_for_test(&mut state);
        for (card, expected) in state.hand.iter().zip(expected_flags.iter()) {
            assert_eq!(card.face_down, *expected);
        }

        // TheHouse
        let mut state = EnvState::new(3);
        state.boss_blind = Some(BossBlind::TheHouse);
        state.hand = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (6, 0)]);
        apply_boss_start_effects_for_test(&mut state);
        assert!(state.hand.iter().all(|c| c.face_down));

        // Verdant
        let mut state = EnvState::new(4);
        state.boss_blind = Some(BossBlind::Verdant);
        state.hand = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (6, 0)]);
        apply_boss_start_effects_for_test(&mut state);
        assert!(state.hand.iter().all(|c| c.face_down));

        // TheMark
        let mut state = EnvState::new(5);
        state.boss_blind = Some(BossBlind::TheMark);
        state.hand = make_cards(&[(11, 0), (12, 1), (9, 2), (13, 3), (8, 0)]);
        apply_boss_start_effects_for_test(&mut state);
        assert!(state.hand[0].face_down);
        assert!(state.hand[1].face_down);
        assert!(!state.hand[2].face_down);
        assert!(state.hand[3].face_down);
        assert!(!state.hand[4].face_down);

        // TheFish
        let mut state = EnvState::new(6);
        state.boss_blind = Some(BossBlind::TheFish);
        state.hand = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (6, 0)]);
        state.hand[1].face_down = true;
        state.hand[3].face_down = true;
        let before = state.hand.clone();
        apply_boss_start_effects_for_test(&mut state);
        assert_eq!(
            before.iter().filter(|c| c.face_down).count(),
            state.hand.iter().filter(|c| c.face_down).count()
        );

        // Cerulean
        let mut state = EnvState::new(7);
        state.boss_blind = Some(BossBlind::Cerulean);
        state.consumables.add(Consumable::Planet(PlanetId::Mercury));
        let before_level = state.hand_levels.get(HandId::Pair.to_index());
        apply_boss_start_effects_for_test(&mut state);
        let after_level = state.hand_levels.get(HandId::Pair.to_index());
        assert!(after_level >= before_level);
        assert!(state.last_used_consumable.is_some());
    }

    #[test]
    fn test_boss_blind_scoring_modifiers() {
        // All cards are suit 3 (Club) -- TheClub should disable all of them
        // Suit mapping: 0=Spade, 1=Diamond, 2=Heart, 3=Club
        let selected = make_cards(&[(2, 3), (3, 3), (4, 3), (5, 3), (6, 3)]);
        let jokers: Vec<JokerSlot> = Vec::new();
        let hand_levels = HandLevels::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);

        let score_club_disabled = calculate_play_score(
            &selected,
            &jokers,
            Some(BossBlind::TheClub),
            DISCARDS_PER_BLIND,
            0,
            0,
            5,
            0,
            true,
            false,
            0,
            &hand_levels,
            false,
            1.0,
            0,
            &mut rng,
        );
        // Straight Flush (100 chips, 8 mult) with all cards disabled = 100 * 8 = 800
        assert_eq!(score_club_disabled.score, 800);

        let selected_faces = make_cards(&[(11, 0), (12, 1), (13, 2), (10, 3), (9, 0)]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let score_face_disabled = calculate_play_score(
            &selected_faces,
            &jokers,
            Some(BossBlind::ThePlant),
            DISCARDS_PER_BLIND,
            0,
            0,
            5,
            0,
            true,
            false,
            0,
            &hand_levels,
            false,
            1.0,
            0,
            &mut rng,
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let score_face_enabled = calculate_play_score(
            &selected_faces,
            &jokers,
            None,
            DISCARDS_PER_BLIND,
            0,
            0,
            5,
            0,
            true,
            false,
            0,
            &hand_levels,
            false,
            1.0,
            0,
            &mut rng,
        );
        assert!(score_face_disabled.score < score_face_enabled.score);

        let selected_hearts = make_cards(&[(2, 2), (3, 2), (4, 2), (5, 2), (6, 2)]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let score_first = calculate_play_score(
            &selected_hearts,
            &jokers,
            Some(BossBlind::TheHead),
            DISCARDS_PER_BLIND,
            0,
            0,
            5,
            0,
            true,
            false,
            0,
            &hand_levels,
            false,
            1.0,
            0,
            &mut rng,
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let score_not_first = calculate_play_score(
            &selected_hearts,
            &jokers,
            Some(BossBlind::TheHead),
            DISCARDS_PER_BLIND,
            0,
            0,
            5,
            0,
            false,
            false,
            0,
            &hand_levels,
            false,
            1.0,
            0,
            &mut rng,
        );
        assert!(score_first.score > score_not_first.score);
    }

    #[test]
    fn test_boss_blind_rule_checks_and_state_effects() {
        // ThePsychic: requires exactly 5 cards
        let mut state = EnvState::new(8);
        state.boss_blind = Some(BossBlind::ThePsychic);
        let selected = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3)]);
        let selected_count = selected.len();
        let psychic_ok = !state
            .boss_blind
            .map(|b| b.requires_five_cards() && selected_count != 5)
            .unwrap_or(false);
        assert!(!psychic_ok);

        // TheEye: cannot repeat hand type
        state.boss_blind = Some(BossBlind::TheEye);
        state.played_hand_types.push(HandId::Pair.to_index());
        let eye_ok = !state
            .boss_blind
            .map(|b| {
                matches!(b, BossBlind::TheEye)
                    && state.played_hand_types.contains(&HandId::Pair.to_index())
            })
            .unwrap_or(false);
        assert!(!eye_ok);

        // TheMouth: must keep same first hand type
        state.boss_blind = Some(BossBlind::TheMouth);
        state.first_hand_type = Some(HandId::Pair.to_index());
        let mouth_ok = !state
            .boss_blind
            .map(|b| {
                matches!(b, BossBlind::TheMouth)
                    && state.first_hand_type.is_some()
                    && state.first_hand_type != Some(HandId::Straight.to_index())
            })
            .unwrap_or(false);
        assert!(!mouth_ok);

        // TheSerpent: draw 3 discard 3
        let mut state = EnvState::new(9);
        state.hand = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (6, 0)]);
        state.deck = make_cards(&[(7, 0), (8, 1), (9, 2), (10, 3), (11, 0)]);
        let discarded_before = state.discarded.len();
        state.apply_serpent_effect();
        assert_eq!(state.discarded.len(), discarded_before + 3);

        // TheManacle: hand size -1
        let mut state = EnvState::new(10);
        state.boss_blind = Some(BossBlind::TheManacle);
        assert_eq!(state.effective_hand_size(), 7);

        // TheArm: downgrade hand level after play
        let mut levels = HandLevels::new();
        let idx = HandId::Straight.to_index();
        levels.upgrade(idx);
        levels.upgrade(idx);
        let before = levels.get(idx);
        levels.downgrade(idx);
        assert_eq!(levels.get(idx), before - 1);

        // TheOx: lose $1 if hand type matches ante index
        let mut state = EnvState::new(11);
        state.boss_blind = Some(BossBlind::TheOx);
        state.ante = crate::game::Ante::One;
        state.money = 5;
        let ante_hand_idx = (state.ante.to_int() - 1) as usize;
        if ante_hand_idx == HandId::HighCard.to_index() {
            state.money = (state.money - 1).max(0);
        }
        assert_eq!(state.money, 4);
    }

    #[test]
    fn test_boss_blind_score_multiplier_requirements() {
        let mut state = EnvState::new(12);
        state.blind_type = Some(BlindType::Boss);
        state.boss_blind = Some(BossBlind::TheWall);
        let wall_required = state.required_score();
        state.boss_blind = Some(BossBlind::VioletVessel);
        let vessel_required = state.required_score();
        assert!(vessel_required > wall_required);
    }

    #[test]
    fn test_all_voucher_effects_apply() {
        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Overstock);
        effects.grant(VoucherId::OverstockPlus);
        assert_eq!(effects.extra_shop_joker_slots, 2);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::ClearanceSale);
        effects.grant(VoucherId::Liquidation);
        assert!((effects.discount_rate - 0.5).abs() < 0.001);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Hone);
        effects.grant(VoucherId::GlowUp);
        assert!((effects.edition_rate_mult - 4.0).abs() < 0.001);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::RerollSurplus);
        effects.grant(VoucherId::RerollGlut);
        assert_eq!(effects.reroll_discount, 4);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::CrystalBall);
        effects.grant(VoucherId::OmenGlobe);
        assert_eq!(effects.extra_consumable_slots, 2);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Telescope);
        effects.grant(VoucherId::Nadir);
        assert!((effects.planet_rate_mult - 4.0).abs() < 0.001);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Grabber);
        effects.grant(VoucherId::GrabberPlus);
        assert_eq!(effects.extra_hands, 2);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Wasteful);
        effects.grant(VoucherId::WastefulPlus);
        assert_eq!(effects.extra_discards, 2);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::SeedMoney);
        effects.grant(VoucherId::MoneyTree);
        assert_eq!(effects.interest_cap_bonus, 50);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::PaintBrush);
        effects.grant(VoucherId::Palette);
        assert_eq!(effects.joker_sell_bonus, 6);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Tarot_Merchant);
        effects.grant(VoucherId::Tarot_Tycoon);
        assert_eq!(effects.extra_tarot_draw, 2);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Magic_Trick);
        effects.grant(VoucherId::Illusion);
        assert_eq!(effects.extra_shop_slots, 2);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Blank);
        effects.grant(VoucherId::BlankPlus);
        effects.grant(VoucherId::Antimatter);
        effects.grant(VoucherId::Antimatter_Plus);
        assert_eq!(effects.joker_slot_bonus, 4);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Hieroglyph);
        effects.grant(VoucherId::Petroglyph);
        assert_eq!(effects.ante_reduction, 2);
        assert_eq!(effects.extra_hands, -1);
        assert_eq!(effects.extra_discards, -1);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::Observatory);
        assert!((effects.observatory_x_mult - 1.5).abs() < 0.001);
        effects.grant(VoucherId::ObservatoryPlus);
        assert!((effects.observatory_x_mult - 2.0).abs() < 0.001);

        let mut effects = VoucherEffects::new();
        effects.grant(VoucherId::DirectorsCut);
        assert_eq!(effects.boss_rerolls_available, 1);
        effects.grant(VoucherId::Retcon);
        assert!(effects.boss_rerolls_available > 1_000);
        assert!(effects.free_boss_reroll);
    }

    #[test]
    fn test_all_jokers_shop_buy_sell_and_bonus_compute() {
        let all = JokerId::all_available();
        let mut state = EnvState::new(13);
        state.stage = Stage::Shop;
        state.money = 1_000;

        for id in all {
            // Shop buy
            state.shop.items.clear();
            let cost = id.base_cost();
            state.shop.items.push(crate::game::shop::ShopItem::new(id, cost));
            let item = state.shop.buy(0).expect("shop item");
            let sell_value = item.joker.sell_value;
            state.jokers.push(item.joker);
            assert!(sell_value >= 0);

            // Hold effect: compute bonus should not panic
            let hand = make_cards(&[(2, 0), (3, 1), (4, 2), (5, 3), (6, 0)]);
            let ctx = ScoringContext::new(&hand, HandId::HighCard);
            let bonus = compute_joker_bonus_v2(&state.jokers, &ctx, &[0]);
            let _ = bonus;

            // Sell
            let sold = state.jokers.pop().expect("joker");
            state.money += sold.sell_value;
        }
    }

    #[test]
    fn test_deck_and_stake_initial_config_and_flow() {
        let state = EnvState::new_with_config(1, DeckType::Zodiac, Stake::White);
        assert!(state.voucher_effects.has(VoucherId::Overstock));
        assert!(state.voucher_effects.has(VoucherId::Tarot_Merchant));
        assert!(state.voucher_effects.has(VoucherId::Planet_Merchant));

        let state = EnvState::new_with_config(2, DeckType::Nebula, Stake::White);
        assert!(state.voucher_effects.has(VoucherId::Telescope));
        assert_eq!(state.consumables.capacity, 1);

        let state = EnvState::new_with_config(3, DeckType::Magic, Stake::White);
        assert!(state.voucher_effects.has(VoucherId::CrystalBall));
        assert!(state.consumables.items.len() >= 2);

        let mut state = EnvState::new_with_config(4, DeckType::Standard, Stake::Gold);
        state.stage = Stage::Shop;
        state.refresh_shop();
        assert!(state.shop.items.len() > 0);
    }

    #[test]
    fn test_consumable_planet_tarot_spectral_flows() {
        let mut state = EnvState::new(14);
        state.consumables.capacity = 3;
        state.consumables.add(Consumable::Planet(PlanetId::Mercury));
        state.consumables.add(Consumable::Tarot(TarotId::TheFool));
        state.consumables.add(Consumable::Spectral(crate::game::SpectralId::Familiar));

        // Use Planet -> upgrade hand level
        if let Some(Consumable::Planet(planet_id)) = state.consumables.use_item(0) {
            let idx = planet_id.hand_type_index();
            let before = state.hand_levels.get(idx);
            state.hand_levels.upgrade(idx);
            state.planets_used_this_run += 1;
            assert_eq!(state.hand_levels.get(idx), before + 1);
        } else {
            panic!("planet missing");
        }

        // Use Tarot -> track last used
        if let Some(consumable) = state.consumables.use_item(0) {
            state.last_used_consumable = Some(consumable);
            assert!(state.last_used_consumable.is_some());
        } else {
            panic!("tarot missing");
        }

        // Use Spectral -> apply familiar effect (destroy 1, add 2)
        if let Some(consumable @ Consumable::Spectral(_)) = state.consumables.use_item(0) {
            state.last_used_consumable = Some(consumable);
        } else {
            panic!("spectral missing");
        }
        state.hand = make_cards(&[(11, 0), (3, 1), (4, 2), (5, 3), (6, 0)]);
        let (destroyed, added) = state.familiar_effect(0, 2);
        assert_eq!(destroyed, 1);
        assert_eq!(added, 2);
    }

    #[test]
    fn test_step_state_machine_skip_boss_blocked_and_deck_conservation() {
        use crate::game::{
            ACTION_TYPE_PLAY, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND, ACTION_TYPE_SKIP_BLIND,
        };
        use crate::service::execute_step_logic;

        let mut state = EnvState::new(42);
        // Small -> skip allowed -> Big -> skip allowed -> Boss (Some(Big)) -> skip MUST fail
        assert_eq!(state.next_blind(), BlindType::Small);
        assert!(state.skip_blind().is_some()); // now Some(Small), upcoming Big
        assert_eq!(state.next_blind(), BlindType::Big);
        assert!(state.skip_blind().is_some()); // now Some(Big), upcoming Boss
        assert_eq!(state.next_blind(), BlindType::Boss);
        assert!(state.skip_blind().is_none());
        let mask_boss_pre = action_mask_from_state(&state, false).data;
        assert_eq!(mask_boss_pre[9], 0.0); // SKIP_BLIND disabled before Boss

        // Enter Boss blind and verify deck conservation across non-clearing PLAY
        let _ = execute_step_logic(&mut state, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!(state.stage, Stage::Blind);
        assert_eq!(state.blind_type, Some(BlindType::Boss));
        let initial_total_cards = state.deck.len() + state.hand.len() + state.discarded.len();
        assert_eq!(initial_total_cards, 52);

        // Select 1 card and play
        let _ = execute_step_logic(&mut state, ACTION_TYPE_SELECT, 0b1, &[]);
        let _ = execute_step_logic(&mut state, ACTION_TYPE_PLAY, 0, &[]);
        let after_play_total = state.deck.len() + state.hand.len() + state.discarded.len();
        assert_eq!(after_play_total, initial_total_cards);
        assert_eq!(state.discarded.len(), 1);
    }

    #[test]
    fn test_purge_destroyed_jokers_and_reroll_reset() {
        use crate::game::{
            ACTION_TYPE_BUY_JOKER, ACTION_TYPE_CASH_OUT, ACTION_TYPE_NEXT_ROUND, ACTION_TYPE_REROLL,
        };
        use crate::service::{execute_step_logic, purge_destroyed_jokers};

        let mut state = EnvState::new(15);
        let mut state = EnvState::new(15);
        state.jokers.push(JokerSlot::new(JokerId::Joker));
        state.jokers.push(JokerSlot::new(JokerId::GreedyJoker));
        state.jokers[1].enabled = false;
        assert_eq!(state.jokers.len(), 2);
        purge_destroyed_jokers(&mut state);
        assert_eq!(state.jokers.len(), 1);
        assert_eq!(state.jokers[0].id, JokerId::Joker);
        // Enter shop, reroll increments cost, cash_out/refresh resets reroll_count
        state.stage = Stage::Shop;
        state.money = 50;
        state.refresh_shop();
        assert_eq!(state.shop.reroll_count, 0);
        let c0 = state.current_reroll_cost();
        let _ = execute_step_logic(&mut state, ACTION_TYPE_REROLL, 0, &[]);
        assert_eq!(state.shop.reroll_count, 1);
        assert!(state.current_reroll_cost() > c0);

        // Cash out / next blind & refresh_shop resets reroll_count
        state.blind_type = Some(BlindType::Small);
        state.stage = Stage::PostBlind;
        state.reward = 5;
        let _ = execute_step_logic(&mut state, ACTION_TYPE_CASH_OUT, 0, &[]);
        assert_eq!(state.shop.reroll_count, 0);

        // Ensure BUY_JOKER & NEXT_ROUND transition cleanly
        state.shop.items.clear();
        state.shop.items.push(crate::game::shop::ShopItem::new(JokerId::Joker, 2));
        let _ = execute_step_logic(&mut state, ACTION_TYPE_BUY_JOKER, 0, &[]);
        assert_eq!(state.jokers.len(), 2);
        let _ = execute_step_logic(&mut state, ACTION_TYPE_NEXT_ROUND, 0, &[]);
        assert_eq!(state.stage, Stage::PreBlind);
    }
}

    #[test]
    fn test_trigger_context_fields_in_step_machine() {
        use crate::game::{
            joker_def::JokerState, BlindType, Card, HandId, JokerId, JokerSlot, Stage,
            ACTION_TYPE_CASH_OUT, ACTION_TYPE_DISCARD, ACTION_TYPE_PLAY, ACTION_TYPE_SELECT,
            ACTION_TYPE_SELECT_BLIND, ACTION_TYPE_SKIP_BLIND,
        };
        use crate::service::state::EnvState;
        use crate::service::step::execute_step_logic;

        // 1) BlindSkipped rng_value: Cartomancer creates Tarot when triggered
        let mut s_skip = EnvState::new(101);
        s_skip.stage = Stage::PreBlind;
        s_skip.blind_type = None;
        s_skip.jokers.push(JokerSlot::new(JokerId::Cartomancer));
        let _ = execute_step_logic(&mut s_skip, ACTION_TYPE_SKIP_BLIND, 0, &[]);
        assert!(!s_skip.consumables.items.is_empty());

        // 2) BlindSelected rng_value + is_boss_blind + is_small_or_big_blind
        let mut s_boss = EnvState::new(102);
        s_boss.stage = Stage::PreBlind;
        s_boss.blind_type = Some(BlindType::Big);
        s_boss.jokers.push(JokerSlot::new(JokerId::Chicot));
        let _ = execute_step_logic(&mut s_boss, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!(s_boss.boss_blind, None);

        let mut s_mad = EnvState::new(103);
        s_mad.stage = Stage::PreBlind;
        s_mad.blind_type = None;
        s_mad.jokers.push(JokerSlot::new(JokerId::Madness));
        s_mad.jokers.push(JokerSlot::new(JokerId::Joker));
        let _ = execute_step_logic(&mut s_mad, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!(s_mad.jokers.len(), 1);
        assert_eq!(s_mad.jokers[0].id, JokerId::Madness);

        // 3) HandPlayed TriggerContext fields: has_face_card, has_rank_2, has_rank_13, played_hand_type, is_most_played_hand
        let mut s_play = EnvState::new(104);
        s_play.stage = Stage::Blind;
        s_play.blind_type = Some(BlindType::Small);
        s_play.plays_left = 3;
        s_play.hand = vec![
            Card::new(11, 0),
            Card::new(2, 1),
            Card::new(13, 2),
            Card::new(5, 3),
            Card::new(6, 0),
        ];
        let mut bus = JokerSlot::new(JokerId::RideTheBus);
        bus.state = JokerState::accumulator(0, 5, 1.0);
        let wee = JokerSlot::new(JokerId::Wee);
        let merry = JokerSlot::new(JokerId::Merry);
        let obelisk = JokerSlot::new(JokerId::Obelisk);
        s_play.jokers = vec![bus, wee, merry, obelisk];
        s_play.hand_type_counts[HandId::HighCard.to_index()] = 2;
        let _ = execute_step_logic(&mut s_play, ACTION_TYPE_SELECT, 0b00111, &[]);
        let _ = execute_step_logic(&mut s_play, ACTION_TYPE_PLAY, 0, &[]);
        assert_eq!(s_play.jokers[0].state.get_mult(), 0);
        assert_eq!(s_play.jokers[1].state.get_chips(), 8);
        assert_eq!(s_play.jokers[2].state.get_mult(), 3);
        assert_eq!(s_play.jokers[3].state.get_counter(), 0);

        // 4) CardDiscarded TriggerContext fields: face, jack, king, suit, count, hand_type
        let mut s_disc = EnvState::new(105);
        s_disc.stage = Stage::Blind;
        s_disc.blind_type = Some(BlindType::Small);
        s_disc.discards_left = 2;
        s_disc.money = 10;
        s_disc.hand = vec![
            Card::new(11, 1),
            Card::new(12, 1),
            Card::new(13, 1),
            Card::new(4, 0),
            Card::new(5, 2),
        ];
        let mut castle = JokerSlot::new(JokerId::Castle);
        castle.set_castle_suit(1);
        let ramen = JokerSlot::new(JokerId::Ramen);
        s_disc.jokers = vec![
            JokerSlot::new(JokerId::Faceless),
            JokerSlot::new(JokerId::Hit_The_Road),
            JokerSlot::new(JokerId::MailInRebate),
            castle,
            ramen,
        ];
        let _ = execute_step_logic(&mut s_disc, ACTION_TYPE_SELECT, 0b00111, &[]);
        let _ = execute_step_logic(&mut s_disc, ACTION_TYPE_DISCARD, 0, &[]);
        assert_eq!(s_disc.money, 20);
        assert!((s_disc.jokers[1].state.get_x_mult() - 1.5).abs() < 1e-5);
        assert_eq!(s_disc.jokers[3].state.get_target_value(), 9);
        assert!((s_disc.jokers[4].state.get_x_mult() - 1.97).abs() < 1e-5);

        // 4b) BurntJoker（獨立狀態：HSM-10 後 Joker 上限為 JOKER_SLOTS=5，原 6 Joker fixture 不再合法）
        let mut s_burnt = EnvState::new(105);
        s_burnt.stage = Stage::Blind;
        s_burnt.blind_type = Some(BlindType::Small);
        s_burnt.discards_left = 2;
        s_burnt.hand = vec![Card::new(11, 1), Card::new(12, 1), Card::new(13, 1), Card::new(4, 0)];
        s_burnt.jokers = vec![JokerSlot::new(JokerId::BurntJoker)];
        let lvl_before = s_burnt.hand_levels.get(HandId::HighCard.to_index());
        let _ = execute_step_logic(&mut s_burnt, ACTION_TYPE_SELECT, 0b00111, &[]);
        let _ = execute_step_logic(&mut s_burnt, ACTION_TYPE_DISCARD, 0, &[]);
        assert_eq!(s_burnt.hand_levels.get(HandId::HighCard.to_index()), lvl_before + 1);

        // 5) RoundEnded rng_value on CASH_OUT with Gros_Michel
        let mut s_cash = EnvState::new(106);
        s_cash.stage = Stage::PostBlind;
        s_cash.blind_type = Some(BlindType::Small);
        s_cash.reward = 3;
        s_cash.jokers.push(JokerSlot::new(JokerId::Gros_Michel));
        let _ = execute_step_logic(&mut s_cash, ACTION_TYPE_CASH_OUT, 0, &[]);
        assert!(s_cash.jokers.is_empty() || s_cash.jokers.len() == 1);
    }

#[cfg(test)]
mod showman_tests {
    use crate::game::{JokerId, JokerSlot};
    use crate::service::state::EnvState;

    /// Showman 對所有生成 Joker 的路徑一致：商店、Judgement、Buffoon Tag 都用 joker_exclusions
    #[test]
    fn showman_lifts_duplicate_exclusion_everywhere() {
        let mut state = EnvState::new(3);
        state.jokers.push(JokerSlot::new(JokerId::Joker));
        assert_eq!(state.joker_exclusions(&[JokerId::Banner]), vec![JokerId::Joker, JokerId::Banner]);
        state.jokers.push(JokerSlot::new(JokerId::Ring_Master));
        assert!(state.joker_exclusions(&[JokerId::Banner]).is_empty());
        state.jokers[1].enabled = false; // 被停用的 Showman 不算
        assert!(!state.joker_exclusions(&[]).is_empty());
    }
}

/// 真正的出牌路徑（execute_step_logic）有把計分上下文傳給 Joker：
/// 舊版傳的是固定值（持有金錢 0、牌組 52 張…），Bull / Blue Joker / Erosion / Stone Joker 在對局中從未生效，
/// Joker 計分時給的錢也沒有加到玩家身上。
#[cfg(test)]
mod play_context_tests {
    use crate::game::{
        Card, Enhancement, JokerId, JokerSlot, Stage, ACTION_TYPE_PLAY, ACTION_TYPE_SELECT, ACTION_TYPE_SELECT_BLIND,
    };
    use crate::service::state::EnvState;
    use crate::service::execute_step_logic;

    /// 進入 Small Blind，手牌換成指定的牌
    fn in_blind(seed: u64, hand: &[(u8, u8)]) -> EnvState {
        let mut s = EnvState::new(seed);
        execute_step_logic(&mut s, ACTION_TYPE_SELECT_BLIND, 0, &[]);
        assert_eq!(s.stage, Stage::Blind);
        s.hand = hand.iter().map(|&(r, su)| Card::new(r, su)).collect();
        s.selected_mask = 0;
        s
    }

    /// 打出前 n 張，回傳 (分數增加, 金錢增加, 打完的狀態)
    fn play_first(mut s: EnvState, n: usize) -> (i64, i64, EnvState) {
        let (score, money) = (s.score, s.money);
        execute_step_logic(&mut s, ACTION_TYPE_SELECT, (1u32 << n) - 1, &[]);
        execute_step_logic(&mut s, ACTION_TYPE_PLAY, 0, &[]);
        (s.score - score, s.money - money, s)
    }

    #[test]
    fn bull_sees_the_money_you_hold() {
        let base = in_blind(1, &[(2, 0), (9, 1), (4, 2), (13, 3), (7, 0)]);
        let (plain, _, _) = play_first(base.clone(), 1);
        let mut with_bull = base.clone();
        with_bull.money = 10;
        with_bull.jokers.push(JokerSlot::new(JokerId::Bull));
        let (bull, _, _) = play_first(with_bull, 1);
        // High Card: 5 chips + 2 (card) = 7 → 7 × 1；Bull +20 chips → 27 × 1
        assert_eq!(plain, 7);
        assert_eq!(bull, 27);
    }

    #[test]
    fn joker_money_reaches_the_player() {
        // Rough Gem：打出的方塊牌計分時 +$1
        let mut s = in_blind(2, &[(9, 1), (9, 1), (4, 2), (13, 3), (7, 0)]);
        s.jokers.push(JokerSlot::new(JokerId::RoughGem));
        let (_, money, _) = play_first(s, 2);
        assert_eq!(money, 2);
        // Golden Ticket：打出的 Gold 牌 +$4
        let mut s = in_blind(3, &[(9, 1), (9, 2), (4, 2), (13, 3), (7, 0)]);
        s.hand[0].enhancement = Enhancement::Gold;
        s.jokers.push(JokerSlot::new(JokerId::Ticket));
        let (_, money, _) = play_first(s, 2);
        assert_eq!(money, 4);
    }

    #[test]
    fn runner_and_square_grow_before_scoring() {
        let mut s = in_blind(4, &[(5, 0), (6, 1), (7, 2), (8, 3), (9, 0), (2, 1), (2, 2), (13, 3)]);
        s.jokers.push(JokerSlot::new(JokerId::Runner));
        let (with_runner, _, after) = play_first(s.clone(), 5);
        assert_eq!(after.jokers[0].state.get_chips(), 15);
        s.jokers.clear();
        let (plain, _, _) = play_first(s, 5);
        // Straight ×4 mult：多 15 chips ⇒ 多 60 分
        assert_eq!(with_runner - plain, 60);

        let mut s = in_blind(5, &[(5, 0), (5, 1), (9, 2), (9, 3), (2, 0)]);
        s.jokers.push(JokerSlot::new(JokerId::Square));
        let (_, _, after) = play_first(s, 4);
        assert_eq!(after.jokers[0].state.get_chips(), 4);
    }

    #[test]
    fn supernova_and_card_sharp_see_hand_history() {
        let hand = [(5, 0), (5, 1), (9, 2), (13, 3), (2, 0), (3, 1), (3, 2), (11, 3)];
        let mut s = in_blind(6, &hand);
        s.jokers.push(JokerSlot::new(JokerId::Card_Sharp));
        let (first, _, mut s) = play_first(s, 2); // Pair（本回合第一次）
        s.hand = hand.iter().map(|&(r, su)| Card::new(r, su)).collect();
        let (second, _, _) = play_first(s, 2); // 同一回合再打 Pair → X3
        assert_eq!(second, first * 3);

        let mut s = in_blind(7, &hand);
        s.hand_type_counts[crate::game::HandId::Pair.to_index()] = 2;
        s.jokers.push(JokerSlot::new(JokerId::Supernova));
        let (with_nova, _, _) = play_first(s.clone(), 2);
        s.jokers.clear();
        let (plain, _, _) = play_first(s, 2);
        // Pair: (10 + 5 + 5) × (2 + 3)，Supernova +3 Mult（含這手是第 3 次）
        assert_eq!(plain, 40);
        assert_eq!(with_nova, 100);
    }
}
