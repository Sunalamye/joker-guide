# Fidelity audit: engine vs. the real game

Date: 2026-12-11. Engine at the commit that added this file.

The engine re-implements Balatro's rules. A win in the simulator only means something if the simulator plays like the real game, so this file records where the two are known to differ. It is a **code-level** audit against the reference data in `data/*.json` (counts and names taken from the game); it has **not** yet been checked against the live game (see the last section).

Re-run it any time:

```bash
python scripts/fidelity_audit.py          # content lists: engine vs. data/*.json
python scripts/fidelity_audit.py --shop   # plus the shop's joker pool (builds a small Rust example)
```

## Summary

| Area | Real game | Engine | Status |
|------|-----------|--------|--------|
| Jokers | 150 | 164 ids = 153 distinct cards (11 cards have two ids, 3 cards do not exist in the game) | ✗ |
| Jokers the shop can offer | 150 | 110 official jokers + 2 non-existent ones; 4 jokers at double odds | ✗ |
| Vouchers | 32 (16 base → 16 upgrades) | 36 (18 chains; two chains wrong, four vouchers do not exist) | ✗ |
| Boss blinds | 28 (23 + 5 showdown) | 27; The Tooth and The Water missing | ✗ |
| Tags | 24 | 25 (`CelestialTag` does not exist) | ✗ |
| Decks | 15 | 16 (`Standard` does not exist; it is the Red Deck without its +1 discard) | ✗ (fixed for training: use `--deck red`) |
| Stakes | 8 | 8 | ✓ |
| Consumables | 22 tarot + 12 planet + 18 spectral = 52 | 52 | ✓ (counts) |
| Poker hands | 13 | 13 | ✓ |

## Details

### Jokers

- **Two ids for one card** (11): Blueprint/BluePrint, Canio/Caino, Cloud 9 (CloudNine/Cloud9), Even Steven (EvenSteven/Even_Steven), Odd Todd (OddTodd/Odd_Todd_2), Perkeo/Perkeo_2, Rough Gem (RoughGem/Rough_Gem_2), Spare Trousers (Trousers/Spare_Trousers), Square Joker (Square/SquareJoker), Stuntman/Stuntman_2, Golden Ticket (Ticket/Golden_Ticket).
- **Not in the game** (3): `Courier`, `Opal`, `SteakJoker`. `Courier` and `Opal` can be bought in the shop.
- **Shop pool** (`JokerId::all_shop_eligible`): 116 ids. After merging duplicates, **110 of the 150 official jokers** can appear. Canio, Even Steven, Odd Todd and Spare Trousers each appear under two ids, so the shop offers them at twice the normal odds.
- **Never offered by the shop** (40): 8 Ball, Blackboard, Bootstraps, Burglar, Business Card, Card Sharp, Certificate, Chaos the Clown, Cloud 9, Credit Card, Delayed Gratification, Diet Cola, Drunkard, Egg, Fortune Teller, Gift Card, Golden Ticket, Hallucination, Hiker, Invisible Joker, Juggler, Luchador, Marble Joker, Midas Mask, Mime, Reserved Parking, Riff-Raff, Rocket, Runner, Satellite, Séance, Showman, Space Joker, Steel Joker, Supernova, Throwback, To the Moon, Troubadour, Turtle Bean, Vagabond.
  The shop filter keeps only jokers whose effect is defined in `joker_def.rs` (`has_implemented_effect`). Some of these 40 do have rules elsewhere (for example Drunkard, Burglar and Troubadour in `service/step.rs`, Rocket in `service/step.rs`), so for them the filter is too strict rather than the effect missing. Each needs checking.
- **Packs use a different pool**: Buffoon packs draw from `JokerId::by_rarity`, which only drops five reserved ids. Packs can therefore contain jokers the shop never offers, including ones whose effect is not implemented.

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

The Tooth (lose $1 per card played) and The Water (start with 0 discards) are missing. The suit bosses are named by suit in the engine: `TheDiamond` is The Window and `TheSpade` is The Goad. The engine has both `TheHeart` (hearts debuffed) and `TheHead`; check that they match the game's single heart boss, The Head.

### Decks and tags

- `DeckType::Standard` is not a deck in the game. It was the default for every run until `--deck` was added; the game's default run uses the Red Deck (+1 discard per round). Train and evaluate with `--deck red --stake white` (see `docs/EVALUATION.md`).
- `TagId::CelestialTag` does not exist in the game.

## What this means for results

- Strategies that depend on the 40 jokers the shop never offers cannot be learned. The agent plays a smaller game than the real one.
- A policy trained here may value Canio, Even Steven, Odd Todd and Spare Trousers wrongly, because it sees them twice as often.
- The missing bosses (The Water in particular) make some antes easier than in the real game.

So simulator win rates are an **upper bound** on what the same policy would do in the real game until these are fixed.

## Suggested fixes, in order

1. **Shop and pack pools** (no change to the observation layout): one id per card, drop `Courier` / `Opal`, and use the same eligibility rule for shops and packs. Then review the 40 never-offered jokers one by one: enable the ones that are implemented elsewhere, implement the rest.
2. **Bosses**: add The Tooth and The Water; settle `TheHeart` vs `TheHead`.
3. **Vouchers**: restore the real chains (Telescope → Observatory, Blank → Antimatter) and drop the four invented vouchers.
4. **Remove invented content** (`CelestialTag`, the three invented jokers, `DeckType::Standard` as a default).
   Changing the number of joker, voucher, boss or tag ids changes the observation size, so items 2–4 break existing checkpoints; group them into one versioned release.
5. **Live parity** (below).

## Checking against the live game (not done yet)

[BalatroBot](https://github.com/coder/balatrobot) is a Balatro mod that exposes the running game's state and actions over a JSON-RPC API. Two levels of checking are possible with it:

1. **Scoring parity**: play hands in the real game and compare the game's score with the engine's scoring for the same cards, jokers, enhancements and hand levels. This needs a small mapping from BalatroBot's card and joker keys to engine ids and a Python binding for the engine's scoring function.
2. **Step parity**: load each real game state into the engine, apply the same action and compare the next state. This also needs a state-import API in the engine, because the game's random number generator differs from the engine's.

Both need a copy of the game, so they are left for whoever runs them; record the results here.
