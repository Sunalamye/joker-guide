# Fidelity audit: engine vs. the real game

> **Superseded (engine 0.3.0).** The full item-by-item audit against the game's 1.0.1o code is [AUDIT_FULL.md](AUDIT_FULL.md): 393 items, none open. This file is kept as the record of the first, name-level pass; its "bottom line" describes the engine before that audit. What is still not done is a comparison with the *live* game (BalatroBot, listed at the end).

Date: 2026-12-11. Engine at the commit that added this file.

The engine re-implements Balatro's rules. A win in the simulator only means something if the simulator plays like the real game, so this file records where the two are known to differ. It is a **code-level** audit against the reference data in `data/*.json` (counts, names and effect texts taken from the game); it has **not** yet been checked against the live game (see the last section).

**Bottom line: the engine currently plays a different game from Balatro.** Every win rate measured on it — including the ones in this repository — describes this simulator, not the real game.

Two passes so far:
1. Content lists by name (`scripts/fidelity_audit.py`).
> **Update (engine 0.2.0-audit.3, PR #16):** the scoring pipeline and all 150 jokers were rewritten from the game's code and checked against the game's own scoring on 80 000 random hands; see sections C–F of `docs/AUDIT_FULL.md`.

2. A second review that also read the effect implementations: all 28 bosses, and the joker ids that share a name with a real card. It found invented effects behind real-looking names and seven wrong boss effects. The effects of the other jokers have **not** been checked one by one yet.

Re-run it any time:

```bash
python scripts/fidelity_audit.py          # content lists: engine vs. data/*.json
python scripts/fidelity_audit.py --shop   # plus the shop's joker pool (builds a small Rust example)
```

## Summary

| Area | Real game | Engine | Status |
|------|-----------|--------|--------|
| Jokers | 150 | 164 ids = all 150 + **9 invented cards** (6 of them reuse or resemble a real card's name) + 5 empty placeholders | ✗ |
| Jokers the shop can offer | 145 (150 − 5 legendary) | **145 official, 0 invented** — fixed in step (a) and the follow-up | ✓ |
| Joker rarities / shop odds | 61 / 64 / 20 / 5, odds 70 / 25 / 5 % | **matches** — fixed in step (a) (was 81 / 28 / 36 / 5, uniform odds) | ✓ |
| Joker effects | — | not yet checked card by card | ? |
| Vouchers | 32 (16 base → 16 upgrades) | 36 (18 chains; two chains wrong, four vouchers do not exist) | ✗ |
| Boss blinds | 28 (23 + 5 showdown) | 28, effects match (fixed in PR #14; before: 27, two missing, many effects wrong, one invented) | ✓ |
| Tags | 24 | 25 (`CelestialTag` does not exist) | ✗ |
| Decks | 15 | 16 (`Standard` does not exist; it is the Red Deck without its +1 discard) | ✗ (fixed for training: use `--deck red`) |
| Stakes | 8 | 8 | ✓ |
| Consumables | 22 tarot + 12 planet + 18 spectral = 52 | 52 | ✓ (counts) |
| Poker hands | 13 | 13 | ✓ |

## Details

### Jokers

Every official joker has an engine id. On top of that:

- **Invented cards that look like real ones** (the engine's own comments show a different effect). Four of them can be bought in the shop, next to the real card:

  | Engine id | Engine effect | Real card |
  |-----------|---------------|-----------|
  | `Even_Steven` | X2 Mult if all scoring cards are even | Even Steven (`EvenSteven`): even cards give +4 Mult |
  | `Odd_Todd_2` | X2 Mult if all scoring cards are odd | Odd Todd (`OddTodd`): odd cards give +31 Chips |
  | `Caino` | gains X0.1 Mult per face card destroyed | Canio (`Canio`): gains X1 |
  | `Trousers` | +4 Mult if the hand has Two Pair | Spare Trousers (`Spare_Trousers`): gains +2 Mult per Two Pair |
  | `SquareJoker` (not in shop) | +4 Mult per card when the deck has exactly 52 cards | Square Joker (`Square`) |
  | `Golden_Ticket` (not in shop) | Gold cards give +$3 at round end (the Gold enhancement's own effect) | Golden Ticket (`Ticket`) |

  In the first version of this report these pairs were wrongly listed as aliases ("two ids for one card", "double odds"). They are different cards.
- **Invented cards** with no real counterpart: `Courier`, `Opal` (both in the shop), `SteakJoker`.
- **Placeholders** (marked "Reserved", no effect, never offered): `BluePrint`, `Perkeo_2`, `Stuntman_2`, `Rough_Gem_2`, `Cloud9`. Harmless apart from the observation slots they take.
- **Shop and pack pools — fixed (step a).** Before: the shop drew uniformly from 116 ids (110 official + 6 invented, legendaries included), 40 official jokers never appeared, every joker had the same odds regardless of rarity, and Buffoon packs used a different, looser pool. Rarities themselves were wrong for most cards (81 common / 28 uncommon / 36 rare instead of 61 / 64 / 20).
  Now there is **one rule** (`JokerId::is_offerable`: official, effect implemented, not legendary) used by the shop, Buffoon packs, Judgement, Buffoon/Riff-Raff/Top-up/Uncommon/Rare tags and Wraith, and one draw (`JokerId::roll_offerable`): rarity first with the game's 70 / 25 / 5 % odds, then uniform within the rarity, never a joker you already own or one already in the same shop, unless you hold Showman. Rarities come from `data/joker-meta.json` (source: balatrowiki.org joker table; counts check out at 61 / 64 / 20 / 5) through the generated `rust-engine/src/game/joker_rarity.rs` (CI checks it is up to date). The Soul picks from the game's 5 legendaries (it used to pick from 2).
  The 29 official jokers whose rules live in `service/` (8 Ball, Burglar, Certificate, Chaos the Clown, Cloud 9, Credit Card, Delayed Gratification, Diet Cola, Drunkard, Egg, Gift Card, Hallucination, Hiker, Invisible Joker, Juggler, Luchador, Marble Joker, Midas Mask, Mime, Reserved Parking, Riff-Raff, Rocket, Satellite, Séance, Space Joker, To the Moon, Troubadour, Turtle Bean, Vagabond) plus Showman are now offered (`IMPLEMENTED_IN_SERVICE`). Their effects were not re-checked one by one (that is step c).
  Chaos the Clown also had an invented second effect (the shop showed only one joker while you held it); removed — its real effect, one free reroll per shop, was already implemented.
- **The 10 missing jokers — implemented** (follow-up to step a): Blackboard, Bootstraps, Business Card, Card Sharp, Fortune Teller, Golden Ticket, Runner, Steel Joker, Supernova, Throwback, with the game's costs. All 145 non-legendary jokers can now appear.
- **Fixed while doing it** (each found because the new jokers needed the same code path):
  - The real play path passed placeholder values to joker scoring: money held 0, deck size 52, Stone count 0. So **Bull, Blue Joker, Erosion and Stone Joker never worked in an actual game** (unit tests set the values by hand). It now passes the real values. Erosion counts the full deck, Blue Joker the cards left to draw.
  - Money that jokers give while scoring was computed and **never added to the player** (Rough Gem, To Do List, …). It is now.
  - **Greedy / Lusty / Wrathful / Gluttonous Joker** gave +$3 per suited card instead of the game's +3 Mult. Combined with the bug above they did nothing at all. Now +3 Mult.
  - **Square Joker** was a flat "+4 Chips on a 4-card hand"; in the game it gains +4 Chips each time (scaling). Now scaling, like Runner.
  - Banner also paid an invented $2 per remaining discard at round end (its real effect is +30 Chips per discard when scoring); removed. Delayed Gratification paid a flat $2 instead of $2 per remaining discard; fixed.
  - Interest went negative while in debt with Credit Card; it is now 0, as in the game.
  - Buffoon packs now skip jokers you own and repeats within a pack, unless you hold Showman (same rule as the shop, Judgement and the Buffoon tag).
- **Known simplification**: "when scored" effects count every played card, not only the scoring ones (the engine has no per-card scoring step for jokers). This affects every per-card joker, not just the new ones.
- **Not touched by step (a)**: real shops also sell Tarot and Planet cards in the same slots (the engine's shop slots are jokers only), and joker prices are the engine's own.
- **Effects of the official jokers**: not audited yet. Given the invented look-alikes above, wrong effects behind correct names are likely.

### Vouchers

The engine's upgrade chains differ from the game's:

| Real game | Engine |
|-----------|--------|
| Telescope → Observatory | Telescope → `Nadir`, and Observatory → `ObservatoryPlus` as a separate chain |
| Blank → Antimatter | Blank → `BlankPlus`, and Antimatter → `Antimatter_Plus` as a separate chain |
| Grabber → Nacho Tong | Grabber → `GrabberPlus` (same card, different name) |
| Wasteful → Recyclomancy | Wasteful → `WastefulPlus` (same card, different name) |

`Nadir`, `BlankPlus`, `ObservatoryPlus` and `Antimatter_Plus` do not exist in the game.

### Boss blinds

> **Fixed in engine 0.2.0-audit.2 (PR #14).** All 28 bosses now follow the game; see section L of `docs/AUDIT_FULL.md`. The table below records what the engine did before.

Missing: **The Tooth** (lose $1 per card played) and **The Water** (start with 0 discards).

Wrong effects (engine comment vs. the game's effect text in `data/blinds.json`):

| Boss | Engine | Real game |
|------|--------|-----------|
| The Ox | lose $1 when playing a certain hand | playing your most-played hand sets money to $0 |
| The Head (`TheHead`) | hearts only playable in the first hand | all Heart cards are debuffed — this is what the engine's `TheHeart` does |
| The Fish | face-down cards shuffled at the start | cards drawn face down after each hand played |
| Crimson Heart | one fewer hand | one random Joker disabled every hand |
| Cerulean Bell | forced to use a consumable at the start | one card is always forced to be selected |
| Amber Acorn | consumables cannot be used | flips and shuffles all Jokers |
| Verdant Leaf | all cards face down at the start of the round | all cards debuffed until a Joker is sold |
| The Serpent | draw 3, discard 3 after each play | after a play or discard, always draw 3 cards |

So `TheHeart` is the real The Head, and the engine's `TheHead` is an invented boss. The suit bosses are named by suit: `TheDiamond` is The Window, `TheSpade` is The Goad.

### Decks and tags

- `DeckType::Standard` is not a deck in the game. It was the default for every run until `--deck` was added; the game's default run uses the Red Deck (+1 discard per round). Train and evaluate with `--deck red --stake white` (see `docs/EVALUATION.md`).
- `TagId::CelestialTag` does not exist in the game.

## What this means for results

- Strategies that depend on the 40 jokers the shop never offers cannot be learned, and the agent can learn strategies around invented jokers (for example `Even_Steven`'s X2) that do not exist in the real game.
- Several bosses play differently (Crimson Heart, Amber Acorn, Verdant Leaf, The Ox, ...), and two are missing, so both the difficulty and the right play differ from the real game.

So simulator win rates say little about the real game until these are fixed — not even whether they are too high or too low.

## Suggested fixes, in order

1. **Shop and pack pools** — done, including the 10 missing jokers (see Jokers above). Remaining: Tarot/Planet cards in shop slots, Mega Buffoon packs.
2. **Boss effects**: fix the seven wrong ones, swap `TheHeart` / `TheHead`, add The Tooth and The Water.
3. **One versioned release** for everything that changes the number of ids, because the observation size changes and existing checkpoints stop working: correct the voucher chains, remove the invented vouchers, tag, deck, jokers and placeholders, and check every joker's effect against the game.
4. **Live parity** with BalatroBot (below), starting with scoring.

## Checking against the live game (not done yet)

[BalatroBot](https://github.com/coder/balatrobot) is a Balatro mod that exposes the running game's state and actions over a JSON-RPC API. Two levels of checking are possible with it:

1. **Scoring parity**: play hands in the real game and compare the game's score with the engine's scoring for the same cards, jokers, enhancements and hand levels. This needs a small mapping from BalatroBot's card and joker keys to engine ids and a Python binding for the engine's scoring function.
2. **Step parity**: load each real game state into the engine, apply the same action and compare the next state. This also needs a state-import API in the engine, because the game's random number generator differs from the engine's.

Both need a copy of the game, so they are left for whoever runs them; record the results here.
