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

Until the audit is done, only small training runs are made, each labelled with the engine version.

## Progress

<!-- audit-summary:begin -->
**51 items listed.** OK: 24, WRONG: 16, MISSING: 9, INVENTED: 1, UNVERIFIED: 1. Of the WRONG / MISSING / INVENTED items, **21 fixed**, **5 still open**.

| area | OK | WRONG | MISSING | INVENTED | UNVERIFIED |
|---|---|---|---|---|---|
| A | 19 | 9 | 5 | 1 | 0 |
| B | 5 | 7 | 4 | 0 | 1 |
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

## C–O

Not audited yet: C (cards), D (poker hands), E (scoring pipeline), F (jokers), G (consumables), H (shop and economy), I (booster packs), J (vouchers), K (tags), L (bosses — see the known findings in `docs/FIDELITY_AUDIT.md`), M (probabilities), N (state machine), O (observation and mask). Each gets its own section when audited.
