# What the strongest agent does (1B steps, engine 0.4.0)

`scripts/behavior_report.py` on the 1B-step checkpoint (`v040_big_1B/big1b_s0/ckpt_1000013824.pt`, sha256 `716ba3d7…0939e`), 1,000 games on the red deck, white stake, sampled actions. Data: [results/2026-12-12_behavior_1B.json](../results/2026-12-12_behavior_1B.json). Run it on engine 0.4.0 (commit `f14c2da`); the checkpoint does not load on later engines.

**45 wins / 1,000, mean ante 4.97** (the JG-Eval run of the same checkpoint gave 58 / 1,000, CI 4.5–7.4%; same seed, but that run sampled actions on the GPU and this one on the CPU, so the games differ).

## Summary

- **It wins with flat mult and chips, not with poker hands.** In won games 43% of the hands played are High Card and 39% Pair; Flush, Straight and Full House together are under 6%. Over all games Pair (38%), High Card (27%) and Two Pair (19%) are 84% of all hands.
- **The jokers it buys most add mult or chips whatever the hand is:** Banner, Abstract Joker, Blue Joker, Green Joker, Misprint, Swashbuckler, Raised Fist, Gros Michel, Ice Cream, Supernova. Jokers held at the end of won games: Green Joker (31 of 45 wins), Banner (20), Bootstraps (17), Stuntman (16), Bull (15). Bootstraps and Bull scale with money, which fits the next point.
- **It keeps a lot of money.** Won games end with $150 on average (all games: $45); interest stops at $25. It buys 7.3 jokers per won game (5.5 over all games) and sells the cheap hand-type jokers (Jolly, Sly, Mad, Clever, Even Steven, Odd Todd).
- **Consumables: mostly planets for the hand it plays.** Mercury (Pair) is used most (649 times), then The Hermit (money), The Wheel of Fortune, Temperance (money), Uranus (Two Pair), Pluto (High Card). About 3.9 per game.
- **Vouchers: Hieroglyph is the most bought (224 times)**, then Grabber, Hone, Wasteful, Director's Cut, Telescope. Hieroglyph sets the ante back by one at the cost of a hand per round, which gives the scaling jokers more rounds to grow (our reading; the report counts purchases, not reasons). 1.3 vouchers per game, 3.1 per won game.
- **Actions:** 27% SELECT, 21% PLAY, 6% DISCARD; rerolls 4.5 per game, skips 1.0 per game (1.8 in won games).

## One won game

The first game won during the run (not a picked highlight). Score is the blind's final score against its target; hands are the hand types played in that blind; "shop / packs" lists what changed between blinds.


### Ante 1

- **Small**: cleared, 408 / 300 with Two Pair ×1, Straight ×1; 2 hands left, $4 after; jokers: none
- shop / packs before this blind: +Satellite (pack), +Credit Card, +Stencil
- **Big**: cleared, 864 / 450 with Flush ×1; 3 hands left, $-9 after; jokers: Satellite, Credit Card, Stencil
- shop / packs before this blind: +Jolly Joker (pack), voucher Grabber
- **Boss (The Window)**: cleared, 672 / 600 with Pair ×1, Two Pair ×1; 3 hands left, $-16 after; jokers: Satellite, Credit Card, Stencil, Jolly Joker

### Ante 2

- **Small**: cleared, 888 / 800 with Pair ×3; 2 hands left, $-8 after; jokers: Satellite, Credit Card, Stencil, Jolly Joker
- **Big**: cleared, 1,704 / 1,200 with Pair ×2, Two Pair ×2; 1 hand left, $-3 after; jokers: Satellite, Credit Card, Stencil, Jolly Joker
- shop / packs before this blind: -Stencil (sold), +Banner, +Popcorn
- **Boss (The Head)**: cleared, 4,020 / 1,600 with Pair ×1; 4 hands left, $-4 after; jokers: Satellite, Credit Card, Jolly Joker, Banner, Popcorn

### Ante 3

- **Small**: cleared, 2,312 / 2,000 with High Card ×1; 4 hands left, $5 after; jokers: Satellite, Credit Card, Jolly Joker, Banner, Popcorn
- **Big**: cleared, 3,300 / 3,000 with Pair ×1; 4 hands left, $13 after; jokers: Satellite, Credit Card, Jolly Joker, Banner, Popcorn
- **Boss (The Needle)**: cleared, 3,240 / 2,000 with Two Pair ×1; 0 hands left, $23 after; jokers: Satellite, Credit Card, Jolly Joker, Banner, Popcorn

### Ante 4

- skipped a blind for **Holographic Tag**
- shop / packs before this blind: -Satellite (sold), +Swashbuckler
- **Big**: cleared, 10,584 / 7,500 with Pair ×2, High Card ×1, Three of a Kind ×1; 1 hand left, $22 after; jokers: Credit Card, Jolly Joker, Banner, Swashbuckler
- shop / packs before this blind: +Bull
- **Boss (The Flint)**: cleared, 13,585 / 10,000 with High Card ×2, Two Pair ×1; 2 hands left, $31 after; jokers: Credit Card, Jolly Joker, Banner, Swashbuckler, Bull

### Ante 5

- **Small**: cleared, 15,025 / 11,000 with High Card ×2, Pair ×1; 2 hands left, $43 after; jokers: Credit Card, Jolly Joker, Banner, Swashbuckler, Bull
- shop / packs before this blind: -Credit Card (sold), +Misprint
- **Big**: cleared, 27,362 / 16,500 with Three of a Kind ×1, Two Pair ×1; 3 hands left, $50 after; jokers: Jolly Joker, Banner, Swashbuckler, Bull, Misprint
- **Boss (The Hook)**: cleared, 30,388 / 22,000 with Pair ×2, High Card ×1; 2 hands left, $62 after; jokers: Jolly Joker, Banner, Swashbuckler, Bull, Misprint

### Ante 6

- **Small**: cleared, 24,276 / 20,000 with Pair ×1, High Card ×1; 3 hands left, $71 after; jokers: Jolly Joker, Banner, Swashbuckler, Bull, Misprint
- shop / packs before this blind: -Jolly Joker (sold), +Bootstraps
- **Big**: cleared, 31,175 / 30,000 with High Card ×2; 3 hands left, $76 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps
- **Boss (The Water)**: cleared, 51,365 / 40,000 with High Card ×3, Pair ×1; 1 hand left, $88 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps

### Ante 7

- **Small**: cleared, 54,863 / 35,000 with High Card ×2; 3 hands left, $99 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps
- **Big**: cleared, 83,209 / 52,500 with High Card ×2, Pair ×1; 2 hands left, $110 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps
- **Boss (The Ox)**: cleared, 86,550 / 70,000 with High Card ×3; 2 hands left, $121 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps

### Ante 8

- **Small**: cleared, 64,465 / 50,000 with Pair ×1, High Card ×1; 3 hands left, $133 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps
- **Big**: cleared, 84,759 / 75,000 with Pair ×2; 3 hands left, $144 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps
- shop / packs before this blind: voucher Paint Brush
- **Boss (Crimson Heart)**: cleared, 107,034 / 100,000 with Pair ×3, High Card ×1; 1 hand left, $146 after; jokers: Banner, Swashbuckler, Bull, Misprint, Bootstraps

Consumables used: Mercury.
Vouchers bought: Grabber, Paint Brush.
