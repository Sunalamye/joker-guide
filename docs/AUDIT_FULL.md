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
| 0.2.0-audit.2 | audit area L (all 28 bosses); jokers can be sold during a blind; face-down cards and jokers hidden in the observation; **observation 1654 → 1655** (boss one-hot 27 → 28) |

Until the audit is done, only small training runs are made, each labelled with the engine version.

## Progress

<!-- audit-summary:begin -->
**88 items listed.** OK: 31, WRONG: 37, MISSING: 17, INVENTED: 2, UNVERIFIED: 1. Of the WRONG / MISSING / INVENTED items, **48 fixed**, **8 still open**.

| area | OK | WRONG | MISSING | INVENTED | UNVERIFIED |
|---|---|---|---|---|---|
| A | 19 | 9 | 5 | 1 | 0 |
| B | 5 | 7 | 4 | 0 | 1 |
| L | 7 | 21 | 8 | 1 | 0 |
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
| A | Ghost Deck | flag "×2 spectral rate", never read | Spectral cards can appear in the shop (rate 2); start with a Hex | game 1.0.1o | MISSING | | |
| A | Abandoned Deck | 40 cards, no face cards | no face cards | wiki Decks | OK | a_deck_compositions | |
| A | Checkered Deck | 26 Spades + 26 **Diamonds** (wrong suit id) | 26 Spades + 26 Hearts | game 1.0.1o | WRONG | a_deck_compositions | #6 |
| A | Zodiac Deck | Tarot Merchant, Planet Merchant, Overstock | same | game 1.0.1o | OK | a_deck_starting_items | |
| A | Painted Deck | +2 hand size, −1 joker slot | same | game 1.0.1o | OK | a_deck_starting_values | |
| A | Anaglyph Deck | Double Tag after each Boss | Double Tag after each Boss only | game 1.0.1o | OK | a_anaglyph_double_tag_after_boss | |
| A | Plasma Deck: blind size | not applied | base blind size ×2 | game 1.0.1o | MISSING | b_required_score_uses_stake_table_and_plasma | #6 |
| A | Plasma Deck: chips/mult balancing | chips and mult both set to ⌊(chips+mult)/2⌋ at the end | same | game 1.0.1o | OK | a_plasma_deck_balances_chips_and_mult | |
| A | Erratic Deck | 52 random rank/suit cards | all ranks and suits randomized | wiki Decks | OK | a_deck_compositions | |
| A | `DeckType::Standard` | default deck for every run | does not exist (the game's default is Red Deck) | game 1.0.1o | INVENTED | | |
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

Open issues for A: #7 (Ghost Deck), #8 (DeckType::Standard).

## B. Antes and blinds

| area | item | engine | real | source | verdict | test | fix |
|---|---|---|---|---|---|---|---|
| B | Base chips, ante 1–8, White/Red | 300, 800, 2k, 5k, 11k, 20k, 35k, 50k | same | game 1.0.1o | OK | b_ante_base_chips_white_green_purple | |
| B | Base chips, Green stake and up | White table ×1.25 | 300, 900, 2.6k, 8k, 20k, 36k, 60k, 100k | game 1.0.1o | WRONG | b_ante_base_chips_white_green_purple | #6 |
| B | Base chips, Purple stake and up | White table ×1.25 | 300, 1k, 3.2k, 9k, 25k, 60k, 110k, 200k | game 1.0.1o | WRONG | b_ante_base_chips_white_green_purple | #6 |
| B | Ante 0 and below | not representable | 100 chips | game 1.0.1o | MISSING | b_ante_base_chips_white_green_purple | |
| B | Small / Big multiplier | ×1 / ×1.5 | same | game 1.0.1o | OK | b_blind_multipliers | |
| B | Boss multiplier: The Needle | ×2 | ×1 | game 1.0.1o | WRONG | b_blind_multipliers | #6 |
| B | Boss multiplier: Wall ×4, Violet Vessel ×6, others ×2 | same | same | game 1.0.1o | OK | b_blind_multipliers | |
| B | Cash reward Small / Big / Boss | $3 / $4 / $5 | same | game 1.0.1o | OK | b_blind_cash_rewards_and_red_stake_rule | |
| B | Cash reward Showdown boss | $5 | $8 | game 1.0.1o | WRONG | b_blind_cash_rewards_and_red_stake_rule | #6 |
| B | Endless scaling (ante 9+) | previous ×1.5 per ante | ante-8 value × (1.6 + (0.75k)^(1+0.2k))^k, k = ante−8, floored, then cut to 2 significant digits | game 1.0.1o (matches the wiki table) | WRONG | b_endless_scaling_matches_wiki_table | #6 |
| B | Endless ceiling (naneinf at ante 39) | scores are i64 | chip target overflows the double range at ante 39 | game 1.0.1o | MISSING | b_endless_scaling_matches_wiki_table | |
| B | Boss minimum ante | none (any boss at any ante) | each boss has a minimum ante; 8 bosses possible at ante 1 | game 1.0.1o | MISSING | b_boss_min_antes_and_ante1_pool | #6 |
| B | No boss repeats until all have appeared | uniform random | only the least-used eligible bosses can be drawn | game 1.0.1o | MISSING | b_boss_selection_respects_min_ante_showdown_and_no_repeats | #6 |
| B | Showdown bosses | ante 8 | antes that are a multiple of 8 | game 1.0.1o | WRONG | b_boss_selection_respects_min_ante_showdown_and_no_repeats | #6 |
| B | Win condition | beat the ante-8 boss | same | wiki Blinds and Antes | OK | b_win_after_ante_8 | |
| B | Hieroglyph / Petroglyph | lower the ante needed to win | send you back one ante (−1 hand / −1 discard each round) | game 1.0.1o | WRONG | | |
| B | Skipping: which tag | | | wiki Tags | UNVERIFIED | | |

Open issues for B: #9 (Hieroglyph / Petroglyph, antes ≤ 0), #10 (f64 scores, endless ceiling).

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
| L | Observation: per-card debuff and forced flags | — | the game shows both | game 1.0.1o | MISSING |  |  |
| L | Pareidolia with The Plant / The Mark | — | every card is a face card | game 1.0.1o | MISSING |  |  |
| L | Oops! All 6s and boss odds | — | doubles The Wheel's odds (done); rest of the card is area F | game 1.0.1o | MISSING |  |  |

Open issues for L: #11 (observation flags), #12 (Pareidolia), #13 (Oops! All 6s).

## C–K, M–O

Not audited yet: C (cards), D (poker hands), E (scoring pipeline), F (jokers), G (consumables), H (shop and economy), I (booster packs), J (vouchers), K (tags), M (probabilities), N (state machine), O (observation and mask). Each gets its own section when audited.
