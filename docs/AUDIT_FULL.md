# Full engine audit against Balatro

Goal: every rule, number and effect in the engine is either verified against the real game or fixed, and a test locks it in. This document is the ledger: one row per item.

## Source of truth

Order of authority:

1. **The game's own Lua source, version 1.0.1o**, from the user's purchased copy — **the source used from area A on.** It is read locally only. Its code is never committed, pasted or quoted here; behaviour is described in our own words, and only plain values (numbers, names, flags) are copied into `data/` files, each of which says where it came from.
2. The live game through [BalatroBot](https://github.com/coder/balatrobot). Not available yet (needs a runnable game); when it is, a sample of games will be replayed and diffed step by step.
3. The Balatro wiki ([balatrowiki.org](https://balatrowiki.org)): used to find things quickly; where it and the source disagree, the source wins. Rows checked only against the wiki say "wiki" in the source column and count as **verified vs wiki**.

`data/*.json` from before this audit is **not** a source of truth (it is known to be wrong, e.g. its endless scaling); it is checked like everything else. `data/joker-meta.json` is new and comes from the 1.0.1o source.

## Engine version

`ENGINE_VERSION` (Rust `joker_env::ENGINE_VERSION`, Python `joker_core.ENGINE_VERSION`) is written into every checkpoint and every results file. Results from different engine versions are not comparable.

| version | what changed |
|---|---|
| 0.1.x | engine before this audit (and the fidelity fixes of PRs #4, #5) |
| 0.2.0-audit.1 | audit areas A+B (decks, stakes, stickers, antes, blinds, boss selection, endless scaling) and the official joker table (rarity, cost, sticker compatibility) |
| 0.6.0 | action 17 `PLAY_BEST` (macro: select the scoring cards of the best hand among the visible cards and play them in one step; mask 76 → 77, info reports PLAY); observation `power` (4: best single hand of this or the previous blind vs the next blind and boss targets) after `ox_hand`, and `jokerN.value` (4: accumulated chips / mult / x_mult / counter of growing jokers) after each joker's flags. Full 4343 / compact 608 (605 used). EnvInfo `joker_bought_id` (37). Reward options off by default (bit-identical): `shop_fix` (xMult buys count double with a corrected id list, no penalty for full-row sells from ante 3, no base / saturation reroll penalty above $25) and potential-based shaping (`potential`, `potential_gamma`; `configs/reward/pbrs.json`). Game rules unchanged; 0.5 checkpoints cannot be loaded. |
| 0.5.0 | observation: `boss_block` (12: hand types the active boss blocks right now: The Eye, already played this blind; The Mouth, anything but the first hand) and `ox_hand` (The Ox's target hand, also on the blind-select screen). The game shows both; the engine already enforced them but the agent could not see them. Full 4307 / compact 576. Rules and rewards unchanged; 0.4 checkpoints cannot be loaded. |
| 0.4.0 | observation: each hand card gets 3 helper features (`handN.aux`: same-rank count, same-suit count by flush rules, scores in the best hand of the visible cards). Full 4283 / compact 560. Game rules and rewards are unchanged; checkpoints from 0.3 cannot be resumed or evaluated. |
| 0.3.1 | reward fix: buying a free shop joker or a free pack (Coupon / Uncommon / Rare Tag) counted as a failed purchase; EnvInfo.shop_item_bought now also reports packs (4) and both rewards decide success from it. Observation and actions unchanged, so 0.3.0 checkpoints still load. |
| 0.3.0 | release: the audit is complete (areas A–O). Invented ids removed (150 jokers, 32 vouchers, 24 tags, 15 decks; Standard = Red). Packs are a stage (pick / skip, pack hand, Jumbo / Mega), typed shop cards, boss reroll, selling consumables, Negative consumables, Ghost Deck Hex. **New observation** from one schema: full 4247 / compact 520; **action mask 46 → 76**, 23 action heads; EnvInfo gains shop_item_bought. Checkpoints from 0.2 cannot be resumed or evaluated. Also: state-machine and mutation-testing fixes (cards leave the hand at round end, Magic Deck starts with 3 consumable slots), see STATE_MACHINE_AUDIT.md and MUTATION_TESTING.md. |
| 0.2.0-audit.8 | audit area N (state machine): sell and use consumables before a blind and at cash-out, held cards at round end with retriggers (before interest), Hieroglyph / Petroglyph step the ante back; observation size unchanged |
| 0.2.0-audit.7 | audit area K (tags): the 24 game tags with ante limits, tags fixed per ante, Double Tag, money tags, free packs and Boss Tag right after the skip, Uncommon / Rare in the shop, Voucher and Juggle Tags; observation size unchanged |
| 0.2.0-audit.6 | audit area I (booster packs): game pack odds, first-shop Buffoon, pack contents (pools, The Soul / Black Hole, Omen Globe, Telescope, Standard cards), picked Planets used at once; observation size unchanged |
| 0.2.0-audit.5 | audit areas H and J (shop and vouchers): game prices, sell values, editions on created jokers, joker pool gates, reroll cost, one voucher per ante, the 32 real vouchers; observation size unchanged |
| 0.2.0-audit.4 | audit area G (consumables): usage rules, pools, Familiar / Grim / Incantation / Immolate / Cryptid / Ectoplasm / Hex / Wheel / Aura / Fool; observation size unchanged |
| 0.2.0-audit.3 | audit areas C, D, E, F: game-faithful poker hands, scoring pipeline (f64) and all 150 jokers; interest; observation size unchanged |
| 0.2.0-audit.2 | audit area L (all 28 bosses); jokers can be sold during a blind; face-down cards and jokers hidden in the observation; **observation 1654 → 1655** (boss one-hot 27 → 28) |

The audit is done with 0.3.0. Every checkpoint and evaluation summary carries the engine version; `fast_ppo` refuses to resume or evaluate a checkpoint from another engine release (major.minor).

## Progress

<!-- audit-summary:begin -->
**393 items listed.** OK: 136, WRONG: 202, MISSING: 47, INVENTED: 8, UNVERIFIED: 0. Of the WRONG / MISSING / INVENTED items, **257 fixed**, **0 still open**.

| area | OK | WRONG | MISSING | INVENTED | UNVERIFIED |
|---|---|---|---|---|---|
| A | 19 | 9 | 5 | 1 | 0 |
| B | 5 | 8 | 4 | 0 | 0 |
| C | 4 | 7 | 1 | 0 | 0 |
| D | 1 | 6 | 0 | 2 | 0 |
| E | 2 | 8 | 2 | 0 | 0 |
| F | 61 | 86 | 3 | 0 | 0 |
| G | 11 | 16 | 2 | 0 | 0 |
| H | 2 | 6 | 4 | 1 | 0 |
| I | 1 | 6 | 5 | 0 | 0 |
| J | 4 | 8 | 4 | 2 | 0 |
| K | 3 | 11 | 4 | 1 | 0 |
| L | 7 | 21 | 8 | 1 | 0 |
| M | 11 | 1 | 0 | 0 | 0 |
| N | 2 | 3 | 3 | 0 | 0 |
| O | 3 | 6 | 2 | 0 | 0 |
<!-- audit-summary:end -->

Verdicts: **OK** engine matches the source; **WRONG** engine differs; **MISSING** the game has it, the engine does not; **INVENTED** the engine has something the game does not; **UNVERIFIED** not checked yet. A WRONG / MISSING / INVENTED row with a PR in the last column is fixed; without one it is open (and has a GitHub issue).

Columns: area · item · engine behaviour (before the fix, if fixed) · real behaviour · source · verdict · test · fix PR.

## A. Run setup — decks, stakes, stickers

| area | item | engine | real | source | verdict | test | fix |
|---|---|---|---|---|---|---|---|
| A | Red Deck | +1 discard per round | +1 discard per round | game 1.0.1o (deck table) | OK | a_deck_starting_values | |
| A | Blue Deck | +1 hand per round | +1 hand per round | game 1.0.1o | OK | a_deck_starting_values | |
| A | Yellow Deck | +$10 at start | +$10 at start | game 1.0.1o | OK | a_deck_starting_values | |
| A | Green Deck | $2 per remaining hand, no interest; nothing for discards | $2 per remaining hand and $1 per remaining discard at round end; no interest | game 1.0.1o | WRONG | a_green_deck_round_money | #6 |
| A | Black Deck | +1 joker slot, −1 hand | +1 joker slot, −1 hand | game 1.0.1o | OK | a_deck_starting_values | |
| A | Magic Deck | Crystal Ball voucher + 2 × The Fool | same | game 1.0.1o | OK | a_deck_starting_items | |
| A | Nebula Deck | Telescope voucher, −1 consumable slot | same (what Telescope does is checked under J) | game 1.0.1o | OK | a_deck_starting_items | |
| A | Ghost Deck | flag "×2 spectral rate", never read | Spectral cards can appear in the shop (rate 2); start with a Hex | game 1.0.1o | MISSING | o_shop_has_two_card_slots_plus_overstock_and_typed_cards | #29 |
| A | Abandoned Deck | 40 cards, no face cards | no face cards | wiki Decks | OK | a_deck_compositions | |
| A | Checkered Deck | 26 Spades + 26 **Diamonds** (wrong suit id) | 26 Spades + 26 Hearts | game 1.0.1o | WRONG | a_deck_compositions | #6 |
| A | Zodiac Deck | Tarot Merchant, Planet Merchant, Overstock | same | game 1.0.1o | OK | a_deck_starting_items | |
| A | Painted Deck | +2 hand size, −1 joker slot | same | game 1.0.1o | OK | a_deck_starting_values | |
| A | Anaglyph Deck | Double Tag after each Boss | Double Tag after each Boss only | game 1.0.1o | OK | a_anaglyph_double_tag_after_boss | |
| A | Plasma Deck: blind size | not applied | base blind size ×2 | game 1.0.1o | MISSING | b_required_score_uses_stake_table_and_plasma | #6 |
| A | Plasma Deck: chips/mult balancing | chips and mult both set to ⌊(chips+mult)/2⌋ at the end | same | game 1.0.1o | OK | a_plasma_deck_balances_chips_and_mult | |
| A | Erratic Deck | 52 random rank/suit cards | all ranks and suits randomized | wiki Decks | OK | a_deck_compositions | |
| A | `DeckType::Standard` | default deck for every run | does not exist (the game's default is Red Deck) | game 1.0.1o | INVENTED | test_standard_deck_config | #28 |
| A | Starting values | $4, 4 hands, 3 discards, hand size 8, 5 joker, 2 consumable slots | same | wiki Decks (implicit), game defaults | OK | a_deck_starting_values | |
| A | Blind start: hands/discards from deck + stake | deck + stake modifiers | deck + stake modifiers | wiki Decks, Stakes | OK | a_blind_start_hands_and_discards | |
| A | Stakes stack cumulatively | yes | yes | game 1.0.1o (run start) | OK | a_stake_effects_stack | |
| A | White Stake | base | base | wiki Stakes | OK | a_stake_effects_stack | |
| A | Red Stake | Small Blind pays no cash | same | game 1.0.1o | OK | b_blind_cash_rewards_and_red_stake_rule | |
| A | Green Stake | required score ×1.25 | required score follows a steeper per-ante table | game 1.0.1o | WRONG | b_ante_base_chips_white_green_purple | #6 |
| A | Black Stake | Eternal jokers in the shop | same | game 1.0.1o | OK | a_stake_effects_stack | |
| A | Blue Stake | −1 discard | same | game 1.0.1o | OK | a_stake_effects_stack | |
| A | Purple Stake | −1 hand size | steeper per-ante table again; no hand size change | game 1.0.1o | WRONG | a_stake_effects_stack | #6 |
| A | Orange Stake | Perishable jokers; packs +$1 | Perishable jokers; no pack price change | game 1.0.1o | WRONG | a_stake_effects_stack | #6 |
| A | Gold Stake | −1 hand per round | Rental jokers; no hand change | game 1.0.1o | WRONG | a_stake_effects_stack | #6 |
| A | Eternal / Perishable odds | 30 % Eternal, then 30 % of the rest Perishable (21 % overall) | one roll: top 30 % Eternal, next 30 % Perishable, never both | game 1.0.1o | WRONG | a_sticker_odds_gold_stake | #6 |
| A | Rental sticker | never applied | separate 30 % roll from Gold Stake; price $1; −$3 at each round end | game 1.0.1o | MISSING | a_sticker_odds_gold_stake | #6 |
| A | Rental: unpaid rent | joker destroyed if you cannot pay | rent is always taken, money may go negative; nothing is destroyed | game 1.0.1o | WRONG | a_rental_and_perishable_at_round_end | #6 |
| A | Perishable: after 5 rounds | destroyed, counted when leaving the shop | debuffed (stays, no effect), counted at round end | game 1.0.1o | WRONG | a_rental_and_perishable_at_round_end | #6 |
| A | Jokers that cannot be Eternal / Perishable | no restriction | 11 jokers cannot be Eternal, 18 cannot be Perishable (per-joker flags) | game 1.0.1o | MISSING | a_sticker_odds_gold_stake | #6 |
| A | Stickers on Buffoon-pack jokers | never | rolled the same way as shop jokers | game 1.0.1o | MISSING | a_sticker_odds_gold_stake | #6 |

#7 (Ghost Deck) fixed by #29. #8 (DeckType::Standard) fixed by #28: removed; the default and the name "standard" mean Red Deck.

## B. Antes and blinds

| area | item | engine | real | source | verdict | test | fix |
|---|---|---|---|---|---|---|---|
| B | Base chips, ante 1–8, White/Red | 300, 800, 2k, 5k, 11k, 20k, 35k, 50k | same | game 1.0.1o | OK | b_ante_base_chips_white_green_purple | |
| B | Base chips, Green stake and up | White table ×1.25 | 300, 900, 2.6k, 8k, 20k, 36k, 60k, 100k | game 1.0.1o | WRONG | b_ante_base_chips_white_green_purple | #6 |
| B | Base chips, Purple stake and up | White table ×1.25 | 300, 1k, 3.2k, 9k, 25k, 60k, 110k, 200k | game 1.0.1o | WRONG | b_ante_base_chips_white_green_purple | #6 |
| B | Ante 0 and below | not representable | 100 chips | game 1.0.1o | MISSING | n_hieroglyph_steps_the_ante_back | #27 |
| B | Small / Big multiplier | ×1 / ×1.5 | same | game 1.0.1o | OK | b_blind_multipliers | |
| B | Boss multiplier: The Needle | ×2 | ×1 | game 1.0.1o | WRONG | b_blind_multipliers | #6 |
| B | Boss multiplier: Wall ×4, Violet Vessel ×6, others ×2 | same | same | game 1.0.1o | OK | b_blind_multipliers | |
| B | Cash reward Small / Big / Boss | $3 / $4 / $5 | same | game 1.0.1o | OK | b_blind_cash_rewards_and_red_stake_rule | |
| B | Cash reward Showdown boss | $5 | $8 | game 1.0.1o | WRONG | b_blind_cash_rewards_and_red_stake_rule | #6 |
| B | Endless scaling (ante 9+) | previous ×1.5 per ante | ante-8 value × (1.6 + (0.75k)^(1+0.2k))^k, k = ante−8, floored, then cut to 2 significant digits | game 1.0.1o (matches the wiki table) | WRONG | b_endless_scaling_matches_wiki_table | #6 |
| B | Endless ceiling (naneinf at ante 39) | scores are i64 | chip target overflows the double range at ante 39 | game 1.0.1o | MISSING | b_endless_scaling_matches_wiki_table | #16 |
| B | Boss minimum ante | none (any boss at any ante) | each boss has a minimum ante; 8 bosses possible at ante 1 | game 1.0.1o | MISSING | b_boss_min_antes_and_ante1_pool | #6 |
| B | No boss repeats until all have appeared | uniform random | only the least-used eligible bosses can be drawn | game 1.0.1o | MISSING | b_boss_selection_respects_min_ante_showdown_and_no_repeats | #6 |
| B | Showdown bosses | ante 8 | antes that are a multiple of 8 | game 1.0.1o | WRONG | b_boss_selection_respects_min_ante_showdown_and_no_repeats | #6 |
| B | Win condition | beat the ante-8 boss | same | wiki Blinds and Antes | OK | b_win_after_ante_8 | |
| B | Hieroglyph / Petroglyph | lower the ante needed to win | send you back one ante (−1 hand / −1 discard each round) | game 1.0.1o | WRONG | n_hieroglyph_steps_the_ante_back | #27 |
| B | Skipping: which tag | rolled at the moment of skipping, from 25 tags (one invented), no ante limits | one of the game's 24 tags (some only from ante 2), fixed for the Small and Big blind of each ante; details in area K | game 1.0.1o | WRONG | k_blind_tags_are_fixed_for_the_ante | #25 |

Open issues for B: none (#9 fixed by #27). #10 (f64 scores, endless ceiling) is fixed by #16.

## L. Boss blinds

All 28 bosses checked against the 1.0.1o blind table and blind behaviour. Effects are switched off while a boss is disabled (`EnvState::active_boss`).

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| L | Boss roster | 27 bosses: an invented TheHead, no The Water, no The Tooth | 23 regular + 5 showdown = 28 | game 1.0.1o | WRONG | l_boss_roster_matches_the_game | #14 |
| L | Boss names | TheDiamond / TheHeart / TheSpade | The Window / The Head / The Goad (ids 6–8 kept) | game 1.0.1o | WRONG | l_boss_roster_matches_the_game | #14 |
| L | Engine-only "TheHead" | hearts score only in the first hand | no such boss (id 21 is reused for The Water) | game 1.0.1o | INVENTED | l_boss_roster_matches_the_game | #14 |
| L | The Water | — | start the blind with 0 discards; given back if disabled | game 1.0.1o | MISSING | l_water_needle_wall_violet_and_disabling | #14 |
| L | The Tooth | — | −$1 for every card played (money may go negative); min ante 3 | game 1.0.1o | MISSING | l_tooth_costs_one_dollar_per_played_card | #14 |
| L | Suit bosses (Goad, Window, Head, Club) | Wild cards exempt; Smeared ignored | a card is debuffed if it counts as that suit: Wild always, Smeared pairs Hearts/Diamonds and Spades/Clubs, Stone never | game 1.0.1o | WRONG | l_suit_bosses_debuff_wild_and_smeared_but_not_stone | #14 |
| L | Debuffed cards | dropped from the poker hand as well as from scoring | still form the poker hand; give no chips, enhancement, seal or held effect | game 1.0.1o | WRONG | l_debuffed_cards_still_form_the_hand_but_do_not_score | #14 |
| L | Debuffed cards: seals and held effects | Gold cards, Blue / Purple Seals and Reserved Parking still paid | no effect while debuffed | game 1.0.1o | WRONG | l_debuffed_cards_lose_seals_and_held_effects | #14 |
| L | The Plant | face cards don't score | face cards debuffed | game 1.0.1o | OK | l_debuffed_cards_still_form_the_hand_but_do_not_score |  |
| L | The Pillar | only cards played earlier in the Pillar blind, matched by rank and suit | every card played earlier in the ante (any blind) is debuffed; the record clears when a boss is beaten | game 1.0.1o | WRONG | l_pillar_debuffs_cards_played_earlier_this_ante_and_resets_after_the_boss | #14 |
| L | The Hook | discards 2 cards at blind start and after each draw | when a hand is played, discards 2 random held cards before scoring; discard jokers and Purple Seals trigger; no discard is used | game 1.0.1o | WRONG | l_hook_discards_two_held_cards_before_scoring | #14 |
| L | The Ox | −$1 when the hand with index = ante is played | money set to $0 when the most played hand is played; that hand is fixed when the previous boss is beaten (High Card at the start) | game 1.0.1o | WRONG | l_ox_zeroes_money_on_the_most_played_hand | #14 |
| L | The Arm | lowers the hand after scoring, also at level 1 | lowers the hand by 1 before scoring, only above level 1 | game 1.0.1o | WRONG | l_arm_lowers_the_hand_before_scoring_only_above_level_1 | #14 |
| L | The Flint | halves total chips and mult, cards and jokers included | halves only the hand's base chips and mult: mult ⌊x/2+½⌋ (min 1), chips ⌊x/2+½⌋ | game 1.0.1o | WRONG | test_calculate_play_score_flint_halves_base | #14 |
| L | The Psychic / The Eye / The Mouth | hand scores 0 if broken | same (Royal Flush counts as Straight Flush) | game 1.0.1o | OK | l_psychic_eye_mouth_block_hands_and_pay_matador |  |
| L | Matador trigger | only on hands blocked by Psychic / Eye / Mouth | also The Arm (when it lowers), The Ox (when it hits) and The Flint; not The Hook or The Tooth | game 1.0.1o | WRONG | l_psychic_eye_mouth_block_hands_and_pay_matador | #14 |
| L | The Wheel | 1 in 7 cards face down at blind start only | every drawn card: 1 in 7 (doubled by Oops! All 6s) | game 1.0.1o | WRONG | l_house_mark_fish_wheel_face_down_rules | #14 |
| L | The House | first hand face down | same | game 1.0.1o | OK | l_house_mark_fish_wheel_face_down_rules |  |
| L | The Mark | face cards flipped at start and after plays, not after discards | every drawn face card stays face down | game 1.0.1o | WRONG | l_house_mark_fish_wheel_face_down_rules | #14 |
| L | The Fish | shuffles the face-down cards at start | cards drawn after each played hand are face down | game 1.0.1o | WRONG | l_house_mark_fish_wheel_face_down_rules | #14 |
| L | Face-down cards | dropped from hand type and scoring; rank and suit visible in the observation | score normally; hidden from the player (and now from the observation) | game 1.0.1o | WRONG | l_face_down_cards_score_normally_but_are_hidden_in_the_observation | #14 |
| L | The Serpent | after a play: draw 3 (no change after discards) | after any play or discard, draw exactly 3 regardless of hand size | game 1.0.1o | WRONG | l_serpent_always_draws_three_after_play_or_discard | #14 |
| L | The Manacle | −1 hand size | same; disabling it draws 1 card | game 1.0.1o | OK | l_water_needle_wall_violet_and_disabling |  |
| L | The Needle | 1 hand | same; given back if disabled | game 1.0.1o | OK | l_water_needle_wall_violet_and_disabling |  |
| L | The Wall / Violet Vessel | ×4 / ×6 | same; disabled: ×2 | game 1.0.1o | OK | l_water_needle_wall_violet_and_disabling |  |
| L | Crimson Heart | −1 hand | one random joker debuffed at the first draw and after every hand, never the same one twice in a row (unless only one) | game 1.0.1o | WRONG | l_crimson_heart_debuffs_a_different_joker_each_hand | #14 |
| L | Cerulean Bell | forces the first consumable to be used | one random card in hand is always selected; a new one after each draw | game 1.0.1o | WRONG | l_cerulean_bell_forces_one_selected_card | #14 |
| L | Amber Acorn | consumables cannot be used | jokers flipped face down and shuffled; consumables work | game 1.0.1o | WRONG | l_amber_acorn_flips_jokers_and_hides_them | #14 |
| L | Verdant Leaf | all cards face down | all cards debuffed until any joker is sold | game 1.0.1o | WRONG | l_verdant_leaf_debuffs_everything_until_a_joker_is_sold | #14 |
| L | Chicot | removes the boss (no showdown $8, boss id gone) | disables the boss: effects undone (discards / hands given back, cards and jokers flipped up, debuffs cleared), Wall and Violet Vessel drop to ×2 | game 1.0.1o | WRONG | l_water_needle_wall_violet_and_disabling | #14 |
| L | Luchador | no effect (jokers could only be sold in the shop) | selling it during a boss disables the boss; a debuffed Luchador does nothing | game 1.0.1o | MISSING | l_disabling_a_boss_clears_the_blind_when_the_score_is_already_met | #14 |
| L | Selling jokers during a blind | not allowed | allowed | game 1.0.1o | MISSING | l_verdant_leaf_debuffs_everything_until_a_joker_is_sold | #14 |
| L | Disabling when the score is already met | — | the blind is won at once | game 1.0.1o | MISSING | l_disabling_a_boss_clears_the_blind_when_the_score_is_already_met | #14 |
| L | Debuffed Luchador | — | no boss disable | game 1.0.1o | OK | l_debuffed_luchador_does_not_disable_the_boss |  |
| L | Observation: per-card debuff and forced flags | — | the game shows both | game 1.0.1o | MISSING | o_observation_shows_debuffed_and_forced_cards | #29 |
| L | Pareidolia with The Plant / The Mark | — | every card is a face card | game 1.0.1o | MISSING | l_pareidolia_makes_the_plant_debuff_every_card | #16 |
| L | Oops! All 6s and boss odds | — | doubles The Wheel's odds (done); rest of the card is area F | game 1.0.1o | MISSING | l_oops_all_sixes_doubles_joker_odds | #16 |

#11 (observation flags) fixed by #29. #12 (Pareidolia) and #13 (Oops! All 6s) are fixed by #16.

## C. Cards

Enhancements, editions and seals, checked with the game's own scoring code (`scripts/oracle`).

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| C | Card chips | rank value (2–10, J/Q/K 10, A 11) | same | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| C | Bonus / Mult / Stone | +30 chips / +4 mult / 50 chips | same; a Stone card always scores and has no rank or suit | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| C | Glass | ×2, breaks 1 in 4 | ×2 after the card's chips and mult; breaks 1 in 4 (doubled by Oops! All 6s), not when debuffed | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| C | Lucky | +20 mult 1 in 5, $20 1 in 15 | same, rolled on every retrigger; sets Lucky Cat's trigger | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| C | Steel (held) | ×1.5 per held Steel card | same; Red Seal and Mime retrigger it | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| C | Gold (held at round end) | $3 per held Gold card, even when debuffed | $3 per held Gold card that is not debuffed | game 1.0.1o | WRONG | l_debuffed_cards_lose_seals_and_held_effects | #16 |
| C | Editions on cards | Foil added to the card's chips, Polychrome applied with all other ×mult | after the card's own effect: Foil +50 chips, Holo +10 mult, Polychrome ×1.5 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| C | Gold Seal | $3 when scored | same (not when debuffed) | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| C | Red Seal | retrigger | retrigger played cards; held cards only if they have an effect | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| C | Purple Seal | Tarot on discard, even when debuffed | Tarot on discard if there is room and the card is not debuffed | game 1.0.1o | WRONG | f_discard_jokers_match_the_game | #16 |
| C | Blue Seal / Gold card with Mime or Red Seal at round end | one trigger each, Gold money paid at cash-out (after interest) | retriggered by Red Seal and Mime (Blueprint / Brainstorm too); paid at round end, before interest | game 1.0.1o | MISSING | n_held_cards_at_round_end_are_retriggered | #27 |
| C | Permanent chips (Hiker) | added to all played cards after scoring | +5 to each scoring card while it scores (counts from its next trigger) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |

## D. Poker hands

The game's own hand evaluation was run on 3000 random hands; `game/poker.rs` matches all of them.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| D | Poker hand detection | own classifier | 12 hands; checked against the game's code on 3000 hands (Four Fingers, Shortcut, Smeared, Wild, Stone, debuffed cards) | game 1.0.1o | WRONG | d_poker_hands_match_the_game | #16 |
| D | Royal Flush | separate hand with its own level and planet slot | display name of a Straight Flush only | game 1.0.1o | INVENTED | d_poker_hands_match_the_game | #16 |
| D | Hand level values | +10 chips / +1 mult per level for every hand | per-hand values (e.g. Straight +30/+3, Flush Five +50/+3); chips ≥ 0, mult ≥ 1 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| D | Scoring cards | every played card scored | only the cards that make the hand (plus Stone cards; Splash: all) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| D | Shortcut | at most one gap | any number of single gaps | game 1.0.1o | WRONG | test_shortcut_with_two_gaps_fails | #16 |
| D | Debuffed Wild card in a flush | still wild | not wild while debuffed | game 1.0.1o | WRONG | d_poker_hands_match_the_game | #16 |
| D | Contained hands | exact hand type only | a hand contains smaller ones (Full House has a Pair, Two Pair and Three of a Kind) — Jolly, Sly, Duo… use this | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| D | High Card scoring card | — | highest rank, then J<Q<K<A, then suit (♦<♣<♥<♠) | game 1.0.1o | OK | d_poker_hands_match_the_game |  |
| D | Oops! All 6s in hands | 6s are wild for flushes | no effect on hands (it doubles probabilities) | game 1.0.1o | INVENTED | fast_classifier_matches_game_rules | #16 |

## E. Scoring pipeline

`service/pipeline.rs` follows the game's evaluate_play. Before this audit the engine got 308 of 600 random no-joker hands right; now all 80 000 random hands (with and without jokers, bosses, Plasma) match the game's own code.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| E | Scoring order | all joker +chips/+mult summed, then all ×mult; cards and jokers not interleaved | cards left to right (each trigger: card, then each joker), held cards, then jokers left to right (edition chips/mult → effect → Baseball → Polychrome), then Observatory, then the deck's last step | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | Number type | i64 score, mult truncated to an integer | double (f64) everywhere; score = ⌊chips × mult⌋ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | Hands-played counters | after scoring | this hand counts before scoring (Supernova, Card Sharp, Obelisk) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | Jokers' before-scoring effects | after scoring (Space Joker, Vampire, Midas Mask, Runner…) | before scoring, so this hand uses them | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | Debuffed scoring card | skipped | skipped and marks the boss as triggered (Matador) | game 1.0.1o | MISSING | e_scoring_matches_the_game | #16 |
| E | Observatory | ×1.5 per scoring card | ×1.5 per matching Planet card held | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | Per-frame counts (Steel / Stone Joker, Driver's License, Swashbuckler) | live | values from before the hand (the game updates them between frames) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | Money gained during a hand | added at the end | added at once (Bull / Bootstraps see it) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| E | DNA copy | — | goes into the hand before held cards score | game 1.0.1o | MISSING | e_scoring_matches_the_game | #16 |
| E | Plasma Deck | balance | same | game 1.0.1o | OK | a_plasma_deck_balances_chips_and_mult |  |
| E | Interest | 10% of money, cap $5 (+$25 with Seed Money) | $1 per $5 held, up to $25 held ($50 Seed Money, $100 Money Tree); To the Moon +$1 per $5 | game 1.0.1o | WRONG | e_interest_follows_the_game | #16 |
| E | Golden tests | — | 600 scoring + 3000 poker-hand + 300 discard positions from the game's own code; 80 000 scoring and 23 000 discard positions matched locally | game 1.0.1o | OK | e_scoring_matches_the_game |  |

## F. Jokers (150)

Scoring effects are in `service/pipeline.rs`, other timings in `service/joker_events.rs`, all values in `JokerSlot.ab` (f64). "Before" verdicts for scoring jokers come from running the pre-audit engine on single-joker hands where its no-joker score was already right; event jokers were compared by reading the old code. The 9 engine-only jokers and 5 placeholders were never offered and are removed from `JokerId` in #28 (engine ids keep their numbers, with gaps).

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| F | Joker | same effect (scoring order was wrong for every joker, see E) | +4 mult | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Greedy Joker | different (see real behaviour) | +3 mult per scoring ♦ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Lusty Joker | different (see real behaviour) | +3 mult per scoring ♥ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Wrathful Joker | different (see real behaviour) | +3 mult per scoring ♠ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Gluttonous Joker | different (see real behaviour) | +3 mult per scoring ♣ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Jolly Joker | different (see real behaviour) | +8 mult if the hand contains a Pair | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Zany Joker | different (see real behaviour) | +12 mult if it contains Three of a Kind | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Mad Joker | same effect (scoring order was wrong for every joker, see E) | +10 mult if it contains Two Pair | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Crazy Joker | different (see real behaviour) | +12 mult if it contains a Straight | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Droll Joker | different (see real behaviour) | +10 mult if it contains a Flush | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Sly Joker | different (see real behaviour) | +50 chips if it contains a Pair | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Wily Joker | different (see real behaviour) | +100 chips if it contains Three of a Kind | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Clever Joker | different (see real behaviour) | +80 chips if it contains Two Pair | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Devious Joker | different (see real behaviour) | +100 chips if it contains a Straight | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Crafty Joker | different (see real behaviour) | +80 chips if it contains a Flush | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Half Joker | different (see real behaviour) | +20 mult if 3 or fewer cards played | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Joker Stencil | different (see real behaviour) | ×(empty slots + Stencils) when above 1 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Four Fingers | same effect (scoring order was wrong for every joker, see E) | flushes and straights with 4 cards | game 1.0.1o | OK | d_poker_hands_match_the_game |  |
| F | Mime | different (see real behaviour) | retrigger held cards that have an effect | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Credit Card | same effect (scoring order was wrong for every joker, see E) | may go to −$20 | game 1.0.1o | OK | f_passive_jokers |  |
| F | Ceremonial Dagger | different (see real behaviour) | on blind start, destroys the joker to its right and gains 2× its sell value as mult | game 1.0.1o | WRONG | f_blind_start_marks_removals_and_adds_new_jokers_afterwards | #16 |
| F | Banner | same effect (scoring order was wrong for every joker, see E) | +30 chips per remaining discard | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Mystic Summit | same effect (scoring order was wrong for every joker, see E) | +15 mult with 0 discards left | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Marble Joker | same effect (scoring order was wrong for every joker, see E) | adds a Stone card to the deck on blind start | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Loyalty Card | different (see real behaviour) | ×4 every 6th hand since it was bought | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | 8 Ball | one 1-in-4 roll per 8 Ball whenever any selected card is an 8 (scoring or not); any Tarot, pool rules ignored | 1 in 4 per scoring 8: Tarot (needs room; normal Tarot pool) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Misprint | +0..23 mult, but taken from a random byte modulo 24, so 0..15 came up slightly more often | +0..23 mult, each value equally likely | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Dusk | different (see real behaviour) | retrigger scoring cards on the final hand | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Raised Fist | different (see real behaviour) | +2× the lowest held rank (last one on ties, not Stone) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Chaos the Clown | same effect (scoring order was wrong for every joker, see E) | 1 free reroll per shop | game 1.0.1o | OK | f_passive_jokers |  |
| F | Fibonacci | different (see real behaviour) | +8 mult per scoring A, 2, 3, 5, 8 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Steel Joker | different (see real behaviour) | ×(1 + 0.2 per Steel card in the deck) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Scary Face | different (see real behaviour) | +30 chips per scoring face card | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Abstract Joker | different (see real behaviour) | +3 mult per joker held | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Delayed Gratification | same effect (scoring order was wrong for every joker, see E) | $2 per discard left if none used | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Hack | different (see real behaviour) | retrigger scoring 2–5 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Pareidolia | not implemented | every card is a face card (also for The Plant / The Mark) | game 1.0.1o | MISSING | e_scoring_matches_the_game | #16 |
| F | Gros Michel | different (see real behaviour) | +15 mult; 1 in 6 to go extinct at round end, then Cavendish can appear | game 1.0.1o | WRONG | f_round_end_and_shop_events | #16 |
| F | Even Steven | different (see real behaviour) | +4 mult per scoring even card (2–10) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Odd Todd | different (see real behaviour) | +31 chips per scoring odd card (A, 3–9) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Scholar | same effect (scoring order was wrong for every joker, see E) | +20 chips +4 mult per scoring Ace | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Business Card | same effect (scoring order was wrong for every joker, see E) | 1 in 2 per scoring face card: $2 | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Supernova | different (see real behaviour) | +mult = times this hand was played (this one included) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Ride the Bus | different (see real behaviour) | +1 mult per hand without a scoring face card, reset by one | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Space Joker | different (see real behaviour) | 1 in 4 to level up the hand before scoring | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Egg | same effect (scoring order was wrong for every joker, see E) | +$3 sell value per round | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Burglar | not copied by Blueprint / Brainstorm; still fired when Ceremonial Dagger had just cut it | +3 hands, no discards, on blind start (copyable; a joker being destroyed does nothing) | game 1.0.1o | WRONG | f_blind_start_skips_marked_jokers_and_counts_copied_burglars | #16 |
| F | Blackboard | different (see real behaviour) | ×3 if all held cards are ♠/♣ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Runner | different (see real behaviour) | +15 chips each time a hand contains a Straight (before scoring) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Ice Cream | different (see real behaviour) | +100 chips, −5 after each hand | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | DNA | different (see real behaviour) | first hand of a round with 1 card: copy it into the hand at once (it counts as held this hand; other jokers hear of the new card) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Splash | same effect (scoring order was wrong for every joker, see E) | every played card scores | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Blue Joker | same effect (scoring order was wrong for every joker, see E) | +2 chips per card left in the deck | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Sixth Sense | same effect (scoring order was wrong for every joker, see E) | first hand, a single 6: destroy it and give a Spectral | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Constellation | same effect (scoring order was wrong for every joker, see E) | +×0.1 per Planet used | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Hiker | different (see real behaviour) | +5 permanent chips to each scoring card | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Faceless Joker | same effect (scoring order was wrong for every joker, see E) | $5 when 3+ face cards are discarded together | game 1.0.1o | OK | f_discard_jokers_match_the_game |  |
| F | Green Joker | different (see real behaviour) | +1 mult per hand, −1 per discard (never resets) | game 1.0.1o | WRONG | f_discard_jokers_match_the_game | #16 |
| F | Superposition | different (see real behaviour) | Tarot if the hand has a scoring Ace and contains a Straight | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | To Do List | different (see real behaviour) | $4 when the target hand is played; new target each round | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Cavendish | different (see real behaviour) | ×3; 1 in 1000 to go extinct; appears only after Gros Michel | game 1.0.1o | WRONG | f_round_end_and_shop_events | #16 |
| F | Card Sharp | different (see real behaviour) | ×3 if this hand was already played this round | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Red Card | grows only when a pack is skipped; the engine cannot skip a pack (area I) | +3 mult per booster pack skipped | game 1.0.1o | MISSING | o_skipping_a_pack_feeds_red_card | #29 |
| F | Madness | different (see real behaviour) | on Small/Big blind start: +×0.5 and destroy another joker | game 1.0.1o | WRONG | f_blind_start_marks_removals_and_adds_new_jokers_afterwards | #16 |
| F | Square Joker | different (see real behaviour) | +4 chips each time exactly 4 cards are played | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Seance | same effect (scoring order was wrong for every joker, see E) | Spectral if the hand contains a Straight Flush | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Riff-raff | new jokers took part in the same blind start and could repeat owned jokers | 2 Common jokers on blind start if room, added after the event, not already owned | game 1.0.1o | WRONG | f_blind_start_marks_removals_and_adds_new_jokers_afterwards | #16 |
| F | Vampire | different (see real behaviour) | before scoring: removes enhancements of scoring cards, +×0.1 each | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Shortcut | different (see real behaviour) | straights may skip single ranks | game 1.0.1o | WRONG | test_shortcut_with_two_gaps_fails | #16 |
| F | Hologram | same effect (scoring order was wrong for every joker, see E) | +×0.25 per card added to the deck | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Vagabond | different (see real behaviour) | Tarot if the hand is played with $4 or less | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Baron | same effect (scoring order was wrong for every joker, see E) | ×1.5 per held King | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Cloud 9 | same effect (scoring order was wrong for every joker, see E) | $1 per 9 in the deck at round end | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Rocket | different (see real behaviour) | $1 at round end, +$2 per boss beaten | game 1.0.1o | WRONG | f_round_end_and_shop_events | #16 |
| F | Obelisk | different (see real behaviour) | +×0.2 per hand that is not the strictly most played, reset otherwise | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Midas Mask | different (see real behaviour) | before scoring: scoring face cards become Gold | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Luchador | not implemented | sell during a boss to disable it | game 1.0.1o | MISSING | l_disabling_a_boss_clears_the_blind_when_the_score_is_already_met | #16 |
| F | Photograph | same effect (scoring order was wrong for every joker, see E) | ×2 for the first scoring face card | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Gift Card | same effect (scoring order was wrong for every joker, see E) | +$1 sell value to every joker per round | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Turtle Bean | same effect (scoring order was wrong for every joker, see E) | +5 hand size, −1 per round | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Erosion | different (see real behaviour) | +4 mult per card below the starting deck size | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Reserved Parking | different (see real behaviour) | 1 in 2 per held face card: $1 (while scoring) | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Mail-In Rebate | same effect (scoring order was wrong for every joker, see E) | $5 per discarded card of the round's rank | game 1.0.1o | OK | f_discard_jokers_match_the_game |  |
| F | To the Moon | different (see real behaviour) | +$1 interest per $5 | game 1.0.1o | WRONG | e_interest_follows_the_game | #16 |
| F | Hallucination | different (see real behaviour) | 1 in 2 on opening a pack: Tarot | game 1.0.1o | WRONG | f_round_end_and_shop_events | #16 |
| F | Fortune Teller | same effect (scoring order was wrong for every joker, see E) | +1 mult per Tarot used | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Juggler | same effect (scoring order was wrong for every joker, see E) | +1 hand size | game 1.0.1o | OK | f_passive_jokers |  |
| F | Drunkard | same effect (scoring order was wrong for every joker, see E) | +1 discard | game 1.0.1o | OK | f_passive_jokers |  |
| F | Stone Joker | different (see real behaviour) | +25 chips per Stone card in the deck | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Golden Joker | same effect (scoring order was wrong for every joker, see E) | $4 at round end | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Lucky Cat | different (see real behaviour) | +×0.25 each time a Lucky card triggers | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Baseball Card | same effect (scoring order was wrong for every joker, see E) | ×1.5 per Uncommon joker | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Bull | same effect (scoring order was wrong for every joker, see E) | +2 chips per $1 held | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Diet Cola | same effect (scoring order was wrong for every joker, see E) | sell: Double Tag | game 1.0.1o | OK | f_passive_jokers |  |
| F | Trading Card | different (see real behaviour) | first discard of 1 card: destroy it, +$3 | game 1.0.1o | WRONG | f_discard_jokers_match_the_game | #16 |
| F | Flash Card | same effect (scoring order was wrong for every joker, see E) | +2 mult per reroll | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Popcorn | same effect (scoring order was wrong for every joker, see E) | +20 mult, −4 per round | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Spare Trousers | different (see real behaviour) | +2 mult per hand containing Two Pair | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Ancient Joker | different (see real behaviour) | ×1.5 per scoring card of the round's suit | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Ramen | same effect (scoring order was wrong for every joker, see E) | ×2, −0.01 per card discarded | game 1.0.1o | OK | f_discard_jokers_match_the_game |  |
| F | Walkie Talkie | different (see real behaviour) | +10 chips +4 mult per scoring 10 or 4 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Seltzer | different (see real behaviour) | retrigger all scoring cards for 10 hands | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Castle | different (see real behaviour) | +3 chips per discarded card of the round's suit | game 1.0.1o | WRONG | f_discard_jokers_match_the_game | #16 |
| F | Smiley Face | different (see real behaviour) | +5 mult per scoring face card | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Campfire | same effect (scoring order was wrong for every joker, see E) | +×0.25 per card sold, reset after a boss | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| F | Golden Ticket | same effect (scoring order was wrong for every joker, see E) | $4 per scoring Gold card | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Mr. Bones | same effect (scoring order was wrong for every joker, see E) | prevents a loss at 25% of the target, then destroyed | game 1.0.1o | OK | f_mr_bones_saves_at_a_quarter |  |
| F | Acrobat | same effect (scoring order was wrong for every joker, see E) | ×3 on the final hand | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Sock and Buskin | different (see real behaviour) | retrigger scoring face cards | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Swashbuckler | different (see real behaviour) | +mult = other jokers' sell value | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Troubadour | same effect (scoring order was wrong for every joker, see E) | +2 hand size, −1 hand | game 1.0.1o | OK | f_passive_jokers |  |
| F | Certificate | same effect (scoring order was wrong for every joker, see E) | adds a random sealed card to the hand at round start | game 1.0.1o | OK | f_passive_jokers |  |
| F | Smeared Joker | same effect (scoring order was wrong for every joker, see E) | ♥=♦, ♠=♣ | game 1.0.1o | OK | d_poker_hands_match_the_game |  |
| F | Throwback | different (see real behaviour) | ×0.25 per blind skipped | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Hanging Chad | different (see real behaviour) | retrigger the first scoring card twice | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Rough Gem | same effect (scoring order was wrong for every joker, see E) | $1 per scoring ♦ | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Bloodstone | different (see real behaviour) | 1 in 2 per scoring ♥: ×1.5 | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Arrowhead | different (see real behaviour) | +50 chips per scoring ♠ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Onyx Agate | different (see real behaviour) | +7 mult per scoring ♣ | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Glass Joker | counted only Glass cards that broke by chance | +×0.75 per Glass card destroyed, by any cause (e.g. Sixth Sense) | game 1.0.1o | WRONG | f_glass_destroyed_by_sixth_sense_counts_as_shattered | #16 |
| F | Showman | same effect (scoring order was wrong for every joker, see E) | duplicates allowed | game 1.0.1o | OK | f_passive_jokers |  |
| F | Flower Pot | same effect (scoring order was wrong for every joker, see E) | ×3 if the scoring cards cover all four suits | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Blueprint | different (see real behaviour) | copies the joker to its right (nothing if it is debuffed) | game 1.0.1o | WRONG | copy_jokers_stop_at_a_debuffed_neighbour | #16 |
| F | Wee Joker | different (see real behaviour) | +8 chips each time a 2 scores | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Merry Andy | different (see real behaviour) | +3 discards, −1 hand size | game 1.0.1o | WRONG | f_passive_jokers | #16 |
| F | Oops! All 6s | different (see real behaviour) | doubles every probability | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | The Idol | different (see real behaviour) | ×2 per scoring card of the round's rank and suit | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Seeing Double | same effect (scoring order was wrong for every joker, see E) | ×2 if scoring cards include a ♣ and another suit | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Matador | different (see real behaviour) | $8 when the boss is triggered (The Flint always triggers) | game 1.0.1o | WRONG | l_flint_counts_as_triggered_for_matador | #16 |
| F | Hit the Road | same effect (scoring order was wrong for every joker, see E) | +×0.5 per Jack discarded, reset each round | game 1.0.1o | OK | f_discard_jokers_match_the_game |  |
| F | The Duo | same effect (scoring order was wrong for every joker, see E) | ×2 if the hand contains a Pair | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | The Trio | same effect (scoring order was wrong for every joker, see E) | ×3 if it contains Three of a Kind | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | The Family | same effect (scoring order was wrong for every joker, see E) | ×4 if it contains Four of a Kind | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | The Order | same effect (scoring order was wrong for every joker, see E) | ×3 if it contains a Straight | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | The Tribe | same effect (scoring order was wrong for every joker, see E) | ×2 if it contains a Flush | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Stuntman | same effect (scoring order was wrong for every joker, see E) | +250 chips, −2 hand size | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Invisible Joker | same effect (scoring order was wrong for every joker, see E) | sell after 2 rounds to copy another joker | game 1.0.1o | OK | f_passive_jokers |  |
| F | Brainstorm | same effect (scoring order was wrong for every joker, see E) | copies the leftmost joker | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Satellite | different (see real behaviour) | $1 per distinct Planet used | game 1.0.1o | WRONG | f_round_end_and_shop_events | #16 |
| F | Shoot the Moon | same effect (scoring order was wrong for every joker, see E) | +13 mult per held Queen | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Driver's License | same effect (scoring order was wrong for every joker, see E) | ×3 with 16+ enhanced cards | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Cartomancer | different (see real behaviour) | Tarot on blind start (not on skip; not when it is being destroyed, even through Blueprint) | game 1.0.1o | WRONG | f_blind_start_skips_marked_jokers_and_counts_copied_burglars | #16 |
| F | Astronomer | Celestial packs priced normally | Planets and Celestial packs are free | game 1.0.1o | WRONG | j_paint_brush_antimatter_astronomer | #23 |
| F | Burnt Joker | same effect (scoring order was wrong for every joker, see E) | first discard of the round levels up the discarded hand | game 1.0.1o | OK | f_discard_jokers_match_the_game |  |
| F | Bootstraps | same effect (scoring order was wrong for every joker, see E) | +2 mult per $5 | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Canio | same effect (scoring order was wrong for every joker, see E) | +×1 per face card destroyed | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| F | Triboulet | different (see real behaviour) | ×2 per scoring K or Q | game 1.0.1o | WRONG | e_scoring_matches_the_game | #16 |
| F | Yorick | same effect (scoring order was wrong for every joker, see E) | +×1 every 23 cards discarded | game 1.0.1o | OK | f_discard_jokers_match_the_game |  |
| F | Chicot | different (see real behaviour) | disables every boss | game 1.0.1o | WRONG | l_water_needle_wall_violet_and_disabling | #16 |
| F | Perkeo | now copies a held consumable on leaving the shop, but the copy takes a slot: the engine has no Negative consumables (area G) | copy of a held consumable on leaving the shop (Negative in the game) | game 1.0.1o | WRONG | f_round_end_and_shop_events | #29 |

#18 (Red Card) and #19 (Perkeo) fixed by #29. Astronomer fixed in #23 (area H).

## G. Consumables

Tarot, Planet and Spectral cards checked against the 1.0.1o consumable code: when each can be used, and what it does. The selection limits are plain values from the game's card table.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| G | Selection limits | every Tarot took 1–3 selected cards, Death 2 or more, Spectrals 1 or more | per card: Lovers / Chariot / Justice / Devil / Tower 1; Magician / Empress / Hierophant / Strength / Hanged Man 1–2; suit Tarots 1–3; Death exactly 2; Talisman / Déjà Vu / Trance / Medium / Cryptid exactly 1 | game 1.0.1o | WRONG | g_selection_limits_follow_the_game | #20 |
| G | Cards that need a hand | Sigil / Ouija / Immolate with any hand, Familiar / Grim / Incantation with a selected card | only while choosing a hand, with more than 1 card in hand; no selection needed | game 1.0.1o | WRONG | g_selection_limits_follow_the_game | #20 |
| G | Use in the shop | Hermit, Temperance, Emperor, High Priestess, Planets, Black Hole, Judgement, Wraith, Soul, Wheel, Ankh, Hex, Ectoplasm, Fool | same set; card-selection cards only with a hand | game 1.0.1o | OK | g_selection_limits_follow_the_game |  |
| G | Use during blind select | not allowed | the cards that need no hand can be used | game 1.0.1o | MISSING | n_sell_and_use_before_a_blind_and_at_cash_out | #27 |
| G | Enhancement Tarots | set the enhancement | same (edition and seal kept) | game 1.0.1o | OK | g_selection_limits_follow_the_game |  |
| G | Suit Tarots (Star, Moon, Sun, World) | set the suit | same | game 1.0.1o | OK | g_selection_limits_follow_the_game |  |
| G | Strength | rank +1, King → Ace, Ace → 2 | same | game 1.0.1o | OK | g_strength_death_hermit_temperance |  |
| G | Death | left card becomes a copy of the right one | same (rightmost selected card is copied) | game 1.0.1o | OK | g_strength_death_hermit_temperance |  |
| G | The Hanged Man | destroys the selected cards | same; Canio and Glass Joker react | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| G | The Hermit / Temperance | money ×2 up to +$20 / joker sell values up to $50 | same | game 1.0.1o | OK | g_strength_death_hermit_temperance |  |
| G | The Fool | copies the last Tarot/Planet; using it did not update the last card, so Fools could chain | after use the last card is The Fool, so a second Fool cannot be used; Spectrals do not count | game 1.0.1o | WRONG | g_the_fool_cannot_follow_the_fool | #20 |
| G | The Emperor / The High Priestess | any Tarot / Planet, held ones and itself included | pool without held cards (or itself; Showman allows repeats); Planet X, Ceres, Eris only after their hand was played | game 1.0.1o | WRONG | g_created_consumables_follow_the_pool | #20 |
| G | Cards created by jokers and seals (8 Ball, Cartomancer, Sixth Sense, Séance, Superposition, Vagabond, Purple Seal…) | any card of the set; Spectral pool included Black Hole and The Soul | same pool rules as above; Spectral pool never has Black Hole or The Soul | game 1.0.1o | WRONG | g_created_consumables_follow_the_pool | #20 |
| G | The Wheel of Fortune | any joker; 1 in 4 regardless of Oops! All 6s; editions equally likely | a joker without an edition; 1 in 4 (Oops! All 6s doubles it); Foil 50% / Holographic 35% / Polychrome 15% | game 1.0.1o | WRONG | g_hex_and_wheel_pick_editionless_jokers | #20 |
| G | Judgement | random joker, owned excluded | same | game 1.0.1o | OK | roll_offerable_follows_game_odds_and_exclusions |  |
| G | Planets | level up their hand | same; Constellation and Satellite react | game 1.0.1o | OK | f_round_end_and_shop_events |  |
| G | Planet X / Ceres / Eris | levelled the wrong slot (Royal Flush / Five of a Kind / Flush House); Blue Seal gave the wrong secret planet | level Five of a Kind / Flush House / Flush Five | game 1.0.1o | WRONG | g_secret_planets_level_their_own_hands | #20 |
| G | Black Hole | +1 level to every hand slot, the unused Royal Flush slot included | +1 level to the 12 poker hands | game 1.0.1o | WRONG | g_black_hole_wraith_soul | #20 |
| G | Familiar / Grim / Incantation | destroyed the selected card; plain new cards went into the deck | destroys a random card in hand; 3 face cards / 2 Aces / 4 number cards, each with a random enhancement (not Stone), go into the hand; Hologram reacts | game 1.0.1o | WRONG | g_familiar_grim_incantation_destroy_a_random_card_and_add_to_the_hand | #20 |
| G | Immolate | destroyed the selected cards | destroys 5 random cards in hand, +$20 | game 1.0.1o | WRONG | g_immolate_cryptid_sigil_ouija | #20 |
| G | Cryptid | 2 copies into the deck | 2 copies into the hand | game 1.0.1o | WRONG | g_immolate_cryptid_sigil_ouija | #20 |
| G | Sigil / Ouija | whole hand to one suit / one rank (Ouija −1 hand size) | same | game 1.0.1o | OK | g_immolate_cryptid_sigil_ouija |  |
| G | Aura | any selected card; editions equally likely | one selected card without an edition; Foil 50% / Holographic 35% / Polychrome 15% | game 1.0.1o | WRONG | g_guaranteed_editions_are_half_foil | #20 |
| G | Talisman / Déjà Vu / Trance / Medium | seal on the selected card | same | game 1.0.1o | OK | g_selection_limits_follow_the_game |  |
| G | Ectoplasm | a non-Negative joker; −1 hand size each time | a joker without an edition (Negative counts as one); hand size −1, then −2, −3… | game 1.0.1o | WRONG | g_ectoplasm_takes_one_more_hand_size_each_time | #20 |
| G | Hex | any joker becomes Polychrome | a joker without an edition; other non-Eternal jokers destroyed | game 1.0.1o | WRONG | g_hex_and_wheel_pick_editionless_jokers | #20 |
| G | Ankh | usable with full joker slots | needs a free joker slot and a joker limit above 1 | game 1.0.1o | WRONG | g_joker_targets_and_room | #20 |
| G | Wraith / The Soul | random Rare / Legendary, owned ones included | pool without owned jokers (Showman allows repeats); Wraith sets money to $0 | game 1.0.1o | WRONG | g_black_hole_wraith_soul | #20 |
| G | Negative consumables | not modelled | Perkeo copies and Negative consumables take no slot | game 1.0.1o | MISSING | o_perkeo_copy_is_negative_and_takes_no_slot | #29 |

#19 (Negative consumables) fixed by #29, #21 fixed by #27.

## H. Shop and economy

Shop generation, prices, rerolls and sell values checked against the 1.0.1o shop code (create_card_for_shop, create_card, set_cost, calculate_reroll_cost).

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| H | Joker price | base cost plus a random $0–4 by rarity | base cost + edition (Foil +2, Holographic +3, Polychrome +5, Negative +5), then the discount: max(1, ⌊(cost + 0.5) × (100 − discount) / 100⌋); Rental jokers cost $1 | game 1.0.1o | INVENTED | h_joker_prices_follow_set_cost | #23 |
| H | Sell value | half the price, no minimum; edition ignored | max(1, ⌊price / 2⌋) + extra value (Egg, Gift Card); recomputed when the discount changes | game 1.0.1o | WRONG | h_discount_vouchers_reprice_everything | #23 |
| H | Shop joker editions | never | every created joker rolls an edition: Negative 0.3%, Polychrome 0.6%, Holographic 2%, Foil 4% (the last three × Hone 2 / Glow Up 4) | game 1.0.1o | MISSING | h_created_jokers_roll_editions | #23 |
| H | Editions on other created jokers (Judgement, Riff-raff, Wraith, The Soul, tags) | never | same roll as the shop | game 1.0.1o | MISSING | h_created_jokers_roll_editions | #23 |
| H | Shop joker pool | owned and same-shop jokers excluded; Gros Michel / Cavendish flag ignored | also the Gros Michel / Cavendish flag, and Steel Joker, Stone Joker, Lucky Cat, Golden Ticket, Glass Joker only when the deck has that enhancement | game 1.0.1o | WRONG | h_shop_pool_excludes_owned_seen_and_gated_jokers | #23 |
| H | Rarity odds | 70 / 25 / 5 | same | game 1.0.1o | OK | roll_offerable_follows_game_odds_and_exclusions |  |
| H | Shop cards other than jokers (Tarot, Planet, Spectral, playing cards) | jokers only | weights Joker 20, Tarot 4, Planet 4, Spectral 0 (Ghost 2), playing card 0 (Magic Trick 4) | game 1.0.1o | MISSING | o_shop_has_two_card_slots_plus_overstock_and_typed_cards | #29 |
| H | Reroll cost | $5 + rerolls − voucher discount, floored at 0 | ($5 − $2 per Reroll Surplus / Glut, or $0 for the shop after D6) + paid rerolls this shop | game 1.0.1o | WRONG | h_reroll_cost_follows_the_game | #23 |
| H | Free rerolls (Chaos the Clown) | free, but still raised the next price | free and the next price does not go up | game 1.0.1o | WRONG | h_reroll_cost_follows_the_game | #23 |
| H | Coupon Tag | prices set to 0 once | items and packs in that shop stay free even after repricing | game 1.0.1o | WRONG | h_discount_vouchers_reprice_everything | #23 |
| H | Astronomer | Celestial packs priced normally | Planets and Celestial packs are free while Astronomer is held | game 1.0.1o | MISSING | j_paint_brush_antimatter_astronomer | #23 |
| H | Credit Card | can go to −$20 | same | game 1.0.1o | OK | h_reroll_cost_follows_the_game |  |
| H | Pack price | $4 (discount rounded up) | $4 for a normal pack through the same set_cost formula | game 1.0.1o | WRONG | h_discount_vouchers_reprice_everything | #23 |

#22 (shop cards other than jokers, more shop slots) fixed by #29.

## J. Vouchers

The 32 vouchers in 16 base / upgrade pairs, checked against the 1.0.1o voucher table and Card:apply_to_run.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| J | Voucher list | 36 ids: invented Nadir, Blank Plus, Antimatter Plus, Observatory Plus; Antimatter and Observatory as base vouchers | 32 vouchers; Telescope → Observatory, Blank → Antimatter; the 4 invented ids are kept as unused slots until the versioned release | game 1.0.1o | INVENTED | test_all_voucher_effects_apply | #23 |
| J | One voucher per ante | a new random voucher in every shop | one voucher per ante, the same in every shop of that ante until bought; a new one after the boss | game 1.0.1o | WRONG | j_one_voucher_per_ante | #23 |
| J | Voucher price | $10 with the discount rounded up | $10 through set_cost | game 1.0.1o | WRONG | h_discount_vouchers_reprice_everything | #23 |
| J | Overstock / Overstock Plus | no effect | +1 shop slot each | game 1.0.1o | MISSING | o_shop_has_two_card_slots_plus_overstock_and_typed_cards | #29 |
| J | Clearance Sale / Liquidation | −25% each, rounded up | 25% / 50% off (set, not added), rounded down, minimum $1 | game 1.0.1o | WRONG | test_discount_calculation | #23 |
| J | Hone / Glow Up | edition rate ×2 each, never used | edition rate 2 / 4 for created jokers | game 1.0.1o | WRONG | h_created_jokers_roll_editions | #23 |
| J | Reroll Surplus / Reroll Glut | −$2 each | same | game 1.0.1o | OK | h_reroll_cost_follows_the_game |  |
| J | Crystal Ball | +1 consumable slot, Omen Globe +1 more | Crystal Ball +1 slot; Omen Globe lets Spectral cards appear in Arcana packs | game 1.0.1o | WRONG | test_all_voucher_effects_apply | #23 |
| J | Telescope / Observatory | planet rate ×2 (unused) / X1.5 per matching held Planet | Telescope: Celestial packs always include the planet of the most played hand (area I); Observatory: X1.5 for each held Planet of the played hand | game 1.0.1o | WRONG | e_scoring_matches_the_game | #23 |
| J | Grabber / Nacho Tong | +1 hand each | same | game 1.0.1o | OK | test_all_voucher_effects_apply |  |
| J | Wasteful / Recyclomancy | +1 discard each | same | game 1.0.1o | OK | test_all_voucher_effects_apply |  |
| J | Seed Money / Money Tree | interest cap $50 / $100 | same | game 1.0.1o | OK | e_interest_follows_the_game |  |
| J | Blank / Antimatter | +1 joker slot each (Blank Plus and Antimatter Plus invented) | Blank does nothing; Antimatter +1 joker slot | game 1.0.1o | WRONG | j_paint_brush_antimatter_astronomer | #23 |
| J | Paint Brush / Palette | +$3 sell value on every joker | +1 hand size each | game 1.0.1o | INVENTED | j_paint_brush_antimatter_astronomer | #23 |
| J | Tarot / Planet Merchant and Tycoon | extra tarot draw counter (unused) | shop weight of Tarots / Planets 9.6 / 32 | game 1.0.1o | MISSING | o_merchant_vouchers_raise_tarot_and_planet_weights | #29 |
| J | Magic Trick / Illusion | extra shop slot counter (unused) | playing cards in the shop (Illusion: some enhanced, with editions) | game 1.0.1o | MISSING | o_buying_a_playing_card_adds_it_to_the_deck | #29 |
| J | Director's Cut / Retcon | flags only, no action | reroll the boss for $10, once per ante / any number of times | game 1.0.1o | MISSING | o_boss_reroll_needs_the_voucher_and_ten_dollars | #29 |
| J | Hieroglyph / Petroglyph | see area B | see area B | game 1.0.1o | WRONG | n_hieroglyph_steps_the_ante_back | #27 |

#22 (Overstock, Merchants, Magic Trick, Crystal Ball slot, boss reroll) fixed by #29; #9 Hieroglyph / Petroglyph fixed by #27.

## I. Booster packs

Pack kinds, sizes and contents checked against the 1.0.1o booster table, get_pack and Card:open.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| I | Pack kind odds in the shop | 5 kinds equally likely | by the summed booster weights: Arcana, Celestial, Standard 6.5 each, Buffoon 1.95, Spectral 0.97 | game 1.0.1o | WRONG | i_pack_kinds_follow_the_game_weights | #24 |
| I | First shop | random packs | the first pack of the run's first shop is a Buffoon pack | game 1.0.1o | MISSING | i_pack_kinds_follow_the_game_weights | #24 |
| I | Pack prices | Buffoon $6, others $4 | normal $4, Jumbo $6, Mega $8, through set_cost | game 1.0.1o | WRONG | h_discount_vouchers_reprice_everything | #24 |
| I | Jumbo / Mega packs | only normal size in the shop | Jumbo (more cards) and Mega (more cards, choose 2) | game 1.0.1o | MISSING | o_skipping_a_pack_feeds_red_card | #29 |
| I | Normal pack size | from an internal table | Arcana / Celestial / Standard 3 cards, Spectral / Buffoon 2 | game 1.0.1o | OK | i_pack_kinds_follow_the_game_weights |  |
| I | Arcana / Celestial / Spectral contents | any card of the set, held cards included; no The Soul / Black Hole | consumable pool (no held or repeated cards, Showman excepted); 0.3% The Soul (Arcana, Spectral) and 0.3% Black Hole (Celestial, Spectral); Omen Globe: each Arcana card 20% Spectral | game 1.0.1o | WRONG | i_consumable_packs_follow_the_pool | #24 |
| I | Telescope | no effect | first Celestial card is the planet of the most played hand | game 1.0.1o | MISSING | i_telescope_gives_the_most_played_planet | #24 |
| I | Standard pack cards | invented enhancement / edition / seal odds | 40% enhanced (any of 8), editions at twice the joker rate without Negative, 20% sealed (Red / Blue / Gold / Purple 1 in 4) | game 1.0.1o | WRONG | i_standard_cards_follow_the_game_odds | #24 |
| I | Buffoon pack jokers | invented edition odds (15% any edition), no Negative | same joker creation as the shop (editions, stickers, pool) | game 1.0.1o | WRONG | i_buffoon_and_celestial_packs | #24 |
| I | Choosing from a pack, skipping a pack | the first card is taken automatically; packs cannot be skipped | the player chooses (or skips); Red Card counts skips | game 1.0.1o | MISSING | o_buying_a_pack_opens_it_and_only_pack_actions_are_legal | #29 |
| I | Using a picked Planet / Black Hole | stored in a consumable slot | used at once (no slot needed) | game 1.0.1o | WRONG | i_buffoon_and_celestial_packs | #24 |
| I | Using a picked Tarot / Spectral | stored in a consumable slot | used at once on a hand dealt for the pack | game 1.0.1o | MISSING | o_arcana_pack_deals_a_hand_and_tarots_act_on_it | #29 |

#22 (pack choice and skip, pack hand, Jumbo / Mega) and #18 (Red Card) fixed by #29.

## K. Tags

The 24 tags checked against the 1.0.1o tag table and Tag:apply_to_run, including when each one fires.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| K | Tag pool | 25 tags (an invented Celestial Tag), no ante limits | the 24 game tags; Negative, Standard, Meteor, Buffoon, Handy, Garbage, Ethereal, Top-up and Orbital only from ante 2 | game 1.0.1o | WRONG | k_tag_pool_is_the_games_24_with_min_ante | #25 |
| K | Celestial Tag | a free pack of 2 planets | does not exist (kept as an unused slot until the versioned release) | game 1.0.1o | INVENTED | k_tag_pool_is_the_games_24_with_min_ante | #25 |
| K | Which tag a skip gives | rolled at the moment of skipping | fixed for the Small and Big blind of each ante, new after the boss | game 1.0.1o | WRONG | k_blind_tags_are_fixed_for_the_ante | #25 |
| K | Offered tag in the observation | not shown | shown before deciding to skip | game 1.0.1o | MISSING | o_offered_tags_are_observed | #29 |
| K | Double Tag | one Double Tag turns the next tag into 2 | every unused Double Tag adds one copy of the next non-Double tag | game 1.0.1o | WRONG | k_double_tags_copy_the_next_tag | #25 |
| K | Skip Tag | +$25 | +$5 per blind skipped this run (this one included) | game 1.0.1o | WRONG | k_immediate_money_tags | #25 |
| K | Economy Tag | +$10 | doubles money, at most +$40 | game 1.0.1o | WRONG | k_immediate_money_tags | #25 |
| K | Handy Tag | +$4 | +$1 per hand played this run | game 1.0.1o | WRONG | k_immediate_money_tags | #25 |
| K | Garbage Tag | +$3 | +$1 per unused discard this run | game 1.0.1o | WRONG | k_immediate_money_tags | #25 |
| K | Orbital Tag | at the next shop, a random slot (unused and secret hands included) +3 levels | right after the skip, +3 levels to a hand fixed when the tag is gained (only visible hands) | game 1.0.1o | WRONG | k_immediate_money_tags | #25 |
| K | Top-up Tag | at the next shop, any common jokers | right after the skip, up to 2 commons from the joker pool | game 1.0.1o | WRONG | k_immediate_money_tags | #25 |
| K | Charm / Meteor / Ethereal / Standard / Buffoon Tag | at the next shop: 2 Tarots / 2 Planets / 1 Spectral into slots, 3 plain cards, 1 joker | right after the skip, a free Mega Arcana / Mega Celestial / Spectral / Mega Standard / Mega Buffoon pack | game 1.0.1o | WRONG | k_pack_tags_open_mega_packs_right_away | #25 |
| K | Boss Tag | no effect | rerolls the boss right after the skip | game 1.0.1o | MISSING | k_pack_tags_open_mega_packs_right_away | #25 |
| K | Uncommon / Rare Tag | the joker goes straight into the joker slots | the next shop card becomes a free Uncommon / Rare joker (Rare waits if all Rares are owned); also after rerolls | game 1.0.1o | WRONG | k_shop_tags | #25 |
| K | Foil / Holographic / Polychrome / Negative Tag | the next editionless shop joker | same | game 1.0.1o | OK | h_edition_tags_pick_editionless_jokers_and_wait |  |
| K | Coupon Tag / D6 Tag | initial shop cards and packs free / rerolls from $0 | same | game 1.0.1o | OK | h_reroll_cost_follows_the_game |  |
| K | Voucher Tag | no effect | an extra voucher in that shop (the engine shows it after the first one is bought; two at once needs the versioned release) | game 1.0.1o | MISSING | k_shop_tags | #25 |
| K | Juggle Tag | no effect | +3 hand size for the next round | game 1.0.1o | MISSING | k_juggle_tag_is_one_round | #25 |
| K | Investment Tag | +$25 after the boss | same | game 1.0.1o | OK | f_round_end_and_shop_events |  |

#22 (offered tag in the observation, two vouchers at once, choosing from tag packs) fixed by #29.

## M. Probabilities

Every chance in the game is "probabilities.normal in n", and each Oops! All 6s that is in play and not debuffed doubles probabilities.normal. Checked site by site against the 1.0.1o source. The scoring-time chances are compared with the game's own scoring code: the oracle now models Oops! All 6s, and 40 golden cases combine it with these effects.

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| M | Oops! All 6s | doubles every listed chance; debuffed copies do not count | same | game 1.0.1o | OK | m_round_end_and_pack_odds_double_with_oops |  |
| M | Lucky card | 1 in 5 +20 mult, 1 in 15 +$20 | same | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| M | Glass card | breaks 1 in 4 | same | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| M | 8 Ball / Business Card / Space Joker / Bloodstone | 1 in 4 / 1 in 2 / 1 in 4 / 1 in 2 | same | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| M | Gros Michel / Cavendish | 1 in 6 / 1 in 1000 at round end | same | game 1.0.1o | OK | m_round_end_and_pack_odds_double_with_oops |  |
| M | Hallucination | 1 in 2 per pack opened | same | game 1.0.1o | OK | m_round_end_and_pack_odds_double_with_oops |  |
| M | The Wheel of Fortune (Tarot) | 1 in 4 | same | game 1.0.1o | OK | g_hex_and_wheel_pick_editionless_jokers |  |
| M | The Wheel (boss) | each card 1 in 7 face down | same | game 1.0.1o | OK | l_house_mark_fish_wheel_face_down_rules |  |
| M | Misprint | +0 to +23 mult, not affected by Oops | same | game 1.0.1o | OK | e_scoring_matches_the_game |  |
| M | Joker rarity, editions, stickers | see areas A and H | same | game 1.0.1o | OK | h_created_jokers_roll_editions |  |
| M | Pack and tag odds | see areas I and K | same | game 1.0.1o | OK | i_pack_kinds_follow_the_game_weights |  |
| M | Oracle coverage of Oops! All 6s | the oracle stub ignored Oops (add_to_deck is stubbed) | the oracle sets the doubled base itself | game 1.0.1o | WRONG | e_scoring_matches_the_game | #26 |

## N. State machine

What each stage allows, the order of the round end and how the ante moves, checked against the 1.0.1o state functions (end_round, can_use_consumeable, the skip and cash-out buttons).

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| N | Blind select | select or skip only | also sell jokers and use consumables that need no hand | game 1.0.1o | MISSING | n_sell_and_use_before_a_blind_and_at_cash_out | #27 |
| N | Cash-out screen | cash out only | also sell jokers and use consumables that need no hand | game 1.0.1o | MISSING | n_sell_and_use_before_a_blind_and_at_cash_out | #27 |
| N | Round end order | Gold card money and Blue Seal planets at cash-out | jokers, then held cards (Gold, Blue Seal, with retriggers), all before the round reward and interest | game 1.0.1o | WRONG | n_held_cards_at_round_end_are_retriggered | #27 |
| N | Ante after Hieroglyph / Petroglyph | win target lowered | the ante goes back one step (can reach 0 or below, 100 chips); the run is still won at ante 8 | game 1.0.1o | WRONG | n_hieroglyph_steps_the_ante_back | #27 |
| N | Skip | the tag and its effects at the next shop | tag gained at once, immediate tags and free packs right after the skip (area K) | game 1.0.1o | WRONG | k_pack_tags_open_mega_packs_right_away | #25 |
| N | The boss cannot be skipped | same | same | game 1.0.1o | OK | test_step_state_machine_skip_boss_blocked_and_deck_conservation |  |
| N | Lose / win | lose when no hands are left below the target (Mr. Bones saves at 25%); win after the ante 8 boss | same | game 1.0.1o | OK | f_mr_bones_saves_at_a_quarter |  |
| N | Pack opening as its own stage | packs resolve inside the buy action | packs are a stage with their own choices (and a hand for Arcana / Spectral) | game 1.0.1o | MISSING | o_buying_a_pack_opens_it_and_only_pack_actions_are_legal | #29 |

#22 (pack stage) fixed by #29.

## O. Observation and action mask

What the agent sees and may do, checked against what the game shows the player and which buttons it enables. Layout from release 0.3 on: one table (`rust-engine/src/game/obs_schema.rs`) defines the full and compact observations; Python reads a generated copy (`scripts/gen_obs_schema.py --check` in CI).

| area | item | engine behaviour | real behaviour | source | verdict | test | fix PR |
|---|---|---|---|---|---|---|---|
| O | Hand slots | 8 cards observed; hand size above 8 was cut | hand size 8, up to 12 with Juggler, Troubadour, Stuntman, Juggle Tag… | game 1.0.1o | WRONG | k_juggle_tag_is_one_round | #29 |
| O | Joker slots | 5 observed | 5, more with Negatives, Antimatter, Black Deck (observed up to 8) | game 1.0.1o | WRONG | hsm10_jokers_capped_at_observable_slots | #29 |
| O | Joker stickers and editions | enabled / eternal / negative only | the player sees face-down, debuff, Eternal, Perishable, Rental and every edition | game 1.0.1o | WRONG | l_amber_acorn_flips_jokers_and_hides_them | #29 |
| O | Consumable slots | 2 observed | 2, more with Crystal Ball, Negatives (observed up to 4) | game 1.0.1o | WRONG | o_perkeo_copy_is_negative_and_takes_no_slot | #29 |
| O | Shop | 2 joker slots with price | 2–4 card slots of any kind, up to 3 vouchers, 2 packs, all with prices | game 1.0.1o | WRONG | o_shop_has_two_card_slots_plus_overstock_and_typed_cards | #29 |
| O | Open pack | not observed | its kind, size, picks left and every card | game 1.0.1o | MISSING | o_buying_a_pack_opens_it_and_only_pack_actions_are_legal | #29 |
| O | Face-down cards and jokers | hidden | hidden (only the back is shown) | game 1.0.1o | OK | l_face_down_cards_score_normally_but_are_hidden_in_the_observation | |
| O | Mask agrees with the engine | a masked-out action never changes the state | — | invariant I5 | OK | prop_all_invariants_hold | |
| O | Compact observation | same information as the full one | — | design | OK | o_layout_sizes_and_compact_round_trip | |
| O | Python layout | hand-written offsets | — | design | WRONG | test_generated_schema_matches_joker_core | #29 |
| O | Actions | 13 types | also pick from / skip a pack, reroll the boss, sell a consumable | game 1.0.1o | MISSING | o_selling_consumables_anytime | #29 |
