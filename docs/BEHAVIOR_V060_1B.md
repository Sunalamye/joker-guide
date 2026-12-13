# Engine 0.6.0: How the 1B-Step Agent Plays

[繁體中文](BEHAVIOR_V060_1B.zh-TW.md) · [README](../README.md) · [0.6.0 Release & Reproduction Guide](RELEASE_0.6.0.md) · [Historical 0.4.0 Behavior](BEHAVIOR_1B.md)

Recorded behavior and loss-diagnostics run of `v060_silu_2x256_1B` (`ckpt_1000013824.pt`, SiLU 256×2, training seed 0) over **1,000 games** on Red Deck / White Stake with stochastic action sampling (evaluation seed `20261211`): **197 wins (19.7%, Wilson 95% CI 17.35–22.28%), mean ante 6.069, Ante ≥ 2: 94.0%, Ante ≥ 3: 89.6%**.

Raw data: [results/2026-12-13_behavior_v060_1B.json](../results/2026-12-13_behavior_v060_1B.json) · [results/2026-12-13_hazard_v060_1B.json](../results/2026-12-13_hazard_v060_1B.json).

---

## 1. Executive Summary

1. **Multi-card hands replace High Card spam:** In 0.4.0 (1B), 43% of winning hands were High Card and Straight + Flush + Full House were under 6%. In 0.6.0 (1B), **Pair (29.7%) and Two Pair (28.9%) make up 58.6%** of the 11,080 hands played in winning games, High Card drops to **11.9%**, and **Straight + Flush + Full House rise to 24.8%**.
2. **`PLAY_BEST` dominates hand play:** The new 0.6 macro action (`PLAY_BEST`, action 17) accounts for **26.79%** of all actions while manual `PLAY` is only **1.44%**. Manual `SELECT` drops from 27.3% (in 0.4.0) to **8.10%** — used largely to pick cards for `DISCARD` (4.29%).
3. **Scaling jokers and cash synergy drive wins:** Won games end with **$161.64** mean cash (all games: $68.68). The most frequent end-of-win jokers are **Green Joker** (91/197 wins, 46.2%), **Banner** (70, 35.5%), **Abstract Joker** (63, 32.0%), **Bull** (62, 31.5%), **Blue Joker** (60, 30.5%), and **Bootstraps** (60, 30.5%). Money-scaling jokers (Bull, Bootstraps) appear roughly **3× as often** at the end of wins as at the end of losses (observed association, not causal proof).
4. **Decaying early-game jokers are bought and cycled out:** Across 1,000 games, **Ice Cream** is bought 235 times and sold 160 times (#1 most-sold joker); **Popcorn** is bought 213 times and sold 80 times (#5 most-sold). (Aggregate event counts, not paired transactions.)
5. **More active shop & voucher play, yet late losses still die rich:** Rerolls rise from 4.53 (0.4.0) to **7.41/game**, vouchers from 1.27 to **2.73/game** (**4.28/win**). Even so, 673 late losses (Antes 4–8) still end with **$52.86** mean cash, 5.22 jokers, and 76.8% of the blind target — and **75.8% (510/673) of late losses occur at Boss Blinds**.
6. **Ante 1 is nearly solved; Ante 8 Showdown Bosses are the wall:** Only 0.7% (7/1,000) die on Ante 1 Small Blind (6.0% total in Ante 1). The deadliest bosses are **Violet Vessel (87.2%, 41/47)**, **Crimson Heart (52.5%, 21/40)**, **Verdant Leaf (41.8%, 33/79)**, **Amber Acorn (26.9%, 21/78)**, and **The Mouth (25.3%, 59/233)** — down from ~50% on 0.4.0 and 36% on 0.5.0.

---

## 2. Hand Types Played (All Games vs. Winning Games)

Denominators: **42,510** played hands across all 1,000 games; **11,080** played hands across the 197 winning games.

| Hand Type | All 1,000 Games | All Share | 197 Winning Games | Win Share | 0.4.0 1B Win Share *(descriptive)* |
|---|---:|---:|---:|---:|---:|
| Pair | 11,538 | 27.1% | 3,295 | **29.7%** | 38.5% |
| Two Pair | 13,053 | **30.7%** | 3,197 | **28.9%** | 11.0% |
| High Card | 4,087 | 9.6% | 1,322 | 11.9% | 42.7% |
| Straight | 4,987 | 11.7% | 1,170 | 10.6% | 2.4% |
| Flush | 4,133 | 9.7% | 951 | 8.6% | 1.8% |
| Full House | 2,621 | 6.2% | 622 | 5.6% | 1.1% |
| Three of a Kind | 1,836 | 4.3% | 458 | 4.1% | 2.4% |
| Four of a Kind | 147 | 0.3% | 33 | 0.3% | 0.2% |
| Straight Flush | 107 | 0.3% | 32 | 0.3% | 0.0% |
| Five of a Kind | 1 | 0.0% | 0 | 0.0% | 0.0% |

*Descriptive comparison note: 0.4.0 (`v040_big_1B`, 45 CPU wins / 2,464 win hands) and 0.6.0 (`v060_silu_2x256_1B`, 197 wins / 11,080 win hands) differ in observations, actions (`PLAY_BEST`), and network architecture.*

---

## 3. Action Mix & Economy

### Action distribution (all 1,000 games)

| Action | 0.6.0 1B Share | 0.4.0 1B Share *(descriptive)* | Notes |
|---|---:|---:|---|
| `PLAY_BEST` | **26.79%** | — | New macro in 0.6.0; replaces most `SELECT` + `PLAY` sequences |
| `SELECT_BLIND` | 11.68% | 8.75% | Higher share because episodes survive more blinds |
| `CASH_OUT` | 11.14% | 8.17% | |
| `NEXT_ROUND` | 11.14% | 8.17% | |
| `SELECT` | 8.10% | 27.28% | Mostly paired with `DISCARD` (4.29%) and occasional manual `PLAY` (1.44%) |
| `BUY_JOKER` | 6.68% | 4.94% | |
| `REROLL` | 4.92% | 2.78% | Active shop searching |
| `DISCARD` | 4.29% | 5.95% | |
| `BUY_PACK` | 2.95% | 3.74% | |
| `USE_CONSUMABLE` | 2.52% | 1.75% | |
| `PICK_PACK_CARD` | 2.44% | 2.90% | |
| `SELL_JOKER` | 1.96% | 1.31% | Cycling decaying/early jokers |
| `BUY_VOUCHER` | 1.81% | 0.78% | More than 2× higher share than 0.4.0 |
| `PLAY` (manual) | 1.44% | 21.20% | Used sparingly when deviating from `PLAY_BEST` |
| `SKIP_BLIND` | 0.86% | 0.64% | |
| `SKIP_PACK` | 0.71% | 1.08% | |
| `SELL_CONSUMABLE` | 0.39% | 0.53% | |
| `REROLL_BOSS` | 0.16% | 0.04% | Used via Director's Cut voucher |

### Per-game and per-won-game means

| Metric | 0.6.0 All Games | 0.6.0 Winning Games | 0.4.0 All Games *(desc.)* | 0.4.0 Winning Games *(desc.)* |
|---|---:|---:|---:|---:|
| Rerolls | **7.41** | 6.77 | 4.53 | 4.33 |
| Blinds skipped | 1.29 | 1.46 | 1.04 | 1.78 |
| Final cash | **$68.68** | **$161.64** | $44.87 | $149.62 |
| Jokers bought | **6.71** | **7.78** | 5.48 | 7.27 |
| Consumables used | 4.54 | 4.86 | 3.94 | 5.38 |
| Vouchers bought | **2.73** | **4.28** | 1.27 | 3.07 |

---

## 4. Joker, Consumable, and Voucher Patterns

### Top 10 Jokers Bought vs. Sold (all 1,000 games)

| Rank | Most Bought | Count | Most Sold | Count |
|---:|---|---:|---|---:|
| 1 | Banner | 283 | **Ice Cream** | **160** |
| 2 | Blue Joker | 274 | Odd Todd | 100 |
| 3 | Abstract Joker | 263 | Raised Fist | 92 |
| 4 | Swashbuckler | 241 | Delayed Gratification | 89 |
| 5 | **Ice Cream** | **235** | **Popcorn** | **80** |
| 6 | Green Joker | 234 | Joker | 79 |
| 7 | **Popcorn** | **213** | Sly Joker | 77 |
| 8 | Gros Michel | 212 | Jolly Joker | 77 |
| 9 | Supernova | 175 | Smiley Face | 74 |
| 10 | Misprint | 158 | Misprint | 67 |

*(Acquired any way including packs — top 5: Banner 322, Blue Joker 315, Abstract Joker 304, Green Joker 283, Swashbuckler 278.)*

### Top 10 Jokers Held at Game End (197 Wins vs. 803 Losses)

| Rank | Held at End of Wins | Count (% of 197) | Held at End of Losses | Count (% of 803) |
|---:|---|---:|---|---:|
| 1 | **Green Joker** | **91 (46.2%)** | Banner | 235 (29.3%) |
| 2 | Banner | 70 (35.5%) | Abstract Joker | 215 (26.8%) |
| 3 | Abstract Joker | 63 (32.0%) | Blue Joker | 205 (25.5%) |
| 4 | **Bull** | **62 (31.5%)** | Swashbuckler | 186 (23.2%) |
| 5 | Blue Joker | 60 (30.5%) | Green Joker | 184 (22.9%) |
| 6 | **Bootstraps** | **60 (30.5%)** | Supernova | 124 (15.4%) |
| 7 | Swashbuckler | 40 (20.3%) | Misprint | 115 (14.3%) |
| 8 | Ramen | 37 (18.8%) | Bull | 86 (10.7%) |
| 9 | Stuntman | 36 (18.3%) | Ramen | 82 (10.2%) |
| 10 | Burglar | 36 (18.3%) | Bootstraps | 80 (10.0%) |

*Association note: end-of-game holdings reflect both joker strength and survivor bias (longer runs see more shops and accumulate more cash for Bull/Bootstraps).*

### Top 10 Consumables & Vouchers (all 1,000 games)

| Rank | Consumable Used | Count | Voucher Bought | Count |
|---:|---|---:|---|---:|
| 1 | **Uranus** *(Two Pair)* | **705** | **Grabber** *(+1 hand)* | **285** |
| 2 | **Mercury** *(Pair)* | **560** | Paint Brush *(+1 hand size)* | 276 |
| 3 | The Wheel of Fortune | 426 | Director's Cut *(boss reroll)* | 264 |
| 4 | **Saturn** *(Straight)* | **378** | Hieroglyph *(-1 ante, -1 hand)* | 263 |
| 5 | The Hermit *(money)* | 374 | Overstock *(+1 shop slot)* | 238 |
| 6 | Temperance *(money)* | 357 | Seed Money *(interest cap $10)* | 217 |
| 7 | **Jupiter** *(Flush)* | **273** | Hone *(2× edition rate)* | 209 |
| 8 | The Fool | 267 | Wasteful *(+1 discard)* | 153 |
| 9 | The High Priestess | 237 | Reroll Surplus *(-$2 reroll)* | 153 |
| 10 | **Earth** *(Full House)* | **192** | Blank | 121 |

Planet usage aligns tightly with played hands: Uranus (Two Pair) → Mercury (Pair) → Saturn (Straight) → Jupiter (Flush) → Earth (Full House).

---

## 5. Where the 0.6.0 Agent Loses (Mortality & Boss Hazard)

From [results/2026-12-13_hazard_v060_1B.json](../results/2026-12-13_hazard_v060_1B.json) (`scripts/diagnose_losses.py`, same 1,000 games, 197 wins / 803 losses):

- **Early game (Ante 1):** Only **60 losses** (6.0% of games); Ante 1 Small Blind loss rate is **0.7%** (7/1,000, down from 34% on 0.3.1). Mean Ante 1 loss reaches 78.4% of target with 0.0 hands left, 0.33 discards left, 0.9 jokers, and $5.18.
- **Mid/Late game (Antes 4–8):** **673 losses** (83.8% of all losses), of which **510 (75.8%) occur at Boss Blinds**. Mean late loss reaches **76.8%** of the target score while holding **5.22 jokers** and **$52.86** unspent cash — the agent still dies rich, though less severely than 0.4.0.
- **Ante 8 survival:** 341 games reach Ante 8; 320 reach the Ante 8 Showdown Boss; **197 clear it (61.6% Ante 8 boss clear rate)** and 123 die there (38.4% hazard).

![Hazard rate by ante and blind for engine 0.6.0 1B](figures/hazard_by_blind_v060_1B.png)

![Loss rate per boss blind for engine 0.6.0 1B](figures/boss_hazard_v060_1B.png)

### Deadliest Boss Blinds

| Boss | Type | Reached | Died | Hazard |
|---|---|---:|---:|---:|
| **Violet Vessel** | Showdown (Ante 8, 3× target) | 47 | 41 | **87.2%** |
| **Crimson Heart** | Showdown (Ante 8, disables 1 joker/hand) | 40 | 21 | **52.5%** |
| **Verdant Leaf** | Showdown (Ante 8, debuffs cards until joker sold) | 79 | 33 | **41.8%** |
| **Amber Acorn** | Showdown (Ante 8, flips & shuffles jokers) | 78 | 21 | **26.9%** |
| **The Mouth** | Regular (only 1 hand type allowed) | 233 | 59 | **25.3%** |
| **The Needle** | Regular (1 hand only) | 216 | 38 | **17.6%** |
| **The Wall** | Regular (2× target) | 211 | 35 | **16.6%** |
| **The Ox** | Regular (most-played hand sets cash to $0) | 45 | 7 | **15.6%** |
| **The Eye** | Regular (no repeat hand types) | 165 | 25 | **15.2%** |
| **The Serpent** | Regular (always draw 3 cards) | 126 | 19 | **15.1%** |
| **The Water** | Regular (0 discards) | 264 | 37 | **14.0%** |
| **Cerulean Bell** | Showdown (Ante 8, forces 1 card selected) | 89 | 11 | **12.4%** |

Notably, **The Mouth** hazard dropped from ~50% (0.4.0) → 36% (0.5.0) → **25.3%** (0.6.0 1B), and **The Eye** dropped from ~31% → 28% → **15.2%**. Conversely, **Violet Vessel** (300,000 chips on White Stake) remains the single steepest wall because the policy relies mainly on flat +Mult/+Chips jokers rather than exponential xMult scaling.

---

## 6. First Recorded Win (Ante by Ante)

Generated by `scripts/behavior_report.py`: the first game won during the 1,000-game run (not a cherry-picked highlight). Score is the final score of the blind against its target; hands are the hand types played in that blind.

### Ante 1
- **Small**: cleared, 308 / 300 with Full House ×1; 3 hands left, $4 after; jokers: none
- shop / packs before this blind: +Bull (pack)
- **Big**: cleared, 464 / 450 with Three of a Kind ×1, Straight ×1; 2 hands left, $6 after; jokers: Bull
- shop / packs before this blind: +Spare Trousers, +Blue Joker
- **Boss (The Goad)**: cleared, 1,692 / 600 with Two Pair ×1, Full House ×1; 2 hands left, $2 after; jokers: Bull, Spare Trousers, Blue Joker

### Ante 2
- shop / packs before this blind: +Abstract Joker
- **Small**: cleared, 2,840 / 800 with Two Pair ×1; 3 hands left, $5 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker
- **Big**: cleared, 3,784 / 1,200 with Two Pair ×1; 3 hands left, $12 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker
- **Boss (The Flint)**: cleared, 3,956 / 1,600 with Two Pair ×1; 3 hands left, $21 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker

### Ante 3
- **Small**: cleared, 5,564 / 2,000 with Two Pair ×1; 3 hands left, $33 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker
- **Big**: cleared, 6,216 / 3,000 with Two Pair ×1; 3 hands left, $44 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker
- **Boss (The Head)**: cleared, 6,020 / 4,000 with Pair ×1; 3 hands left, $56 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker

### Ante 4
- skipped a blind for **Economy Tag**
- shop / packs before this blind: voucher Director's Cut
- **Big**: cleared, 8,736 / 7,500 with Pair ×1; 3 hands left, $99 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker
- **Boss (The Eye)**: cleared, 18,187 / 10,000 with Pair ×1, High Card ×1; 2 hands left, $111 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker

### Ante 5
- shop / packs before this blind: +Ride the Bus
- **Small**: cleared, 16,192 / 11,000 with Two Pair ×1; 3 hands left, $114 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Big**: cleared, 17,672 / 16,500 with Two Pair ×1; 3 hands left, $125 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Boss (The Club)**: cleared, 38,165 / 22,000 with Two Pair ×2; 2 hands left, $137 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus

### Ante 6
- **Small**: cleared, 21,216 / 20,000 with Pair ×1; 3 hands left, $149 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Big**: cleared, 43,882 / 30,000 with Three of a Kind ×1, High Card ×1; 2 hands left, $160 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Boss (The Arm)**: cleared, 49,929 / 40,000 with Flush ×1, Two Pair ×1; 2 hands left, $171 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus

### Ante 7
- **Small**: cleared, 52,823 / 35,000 with Two Pair ×1, Flush ×1; 2 hands left, $173 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Big**: cleared, 76,058 / 52,500 with Pair ×2, High Card ×1; 1 hand left, $183 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Boss (The Tooth)**: cleared, 87,144 / 70,000 with Two Pair ×2, Full House ×1; 1 hand left, $180 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus

### Ante 8
- shop / packs before this blind: voucher Seed Money
- **Small**: cleared, 59,324 / 50,000 with Flush ×1, Pair ×1; 2 hands left, $181 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Big**: cleared, 93,150 / 75,000 with Pair ×2, Three of a Kind ×1; 1 hand left, $196 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus
- **Boss (Cerulean Bell)**: cleared, 101,550 / 100,000 with Three of a Kind ×1, Two Pair ×1, Pair ×1; 1 hand left, $211 after; jokers: Bull, Spare Trousers, Blue Joker, Abstract Joker, Ride the Bus

*Vouchers bought in this game: Director's Cut, Seed Money, Money Tree. Consumables used: none. Notice the coherent synergy: Bull (+2 Chips per $1, ending at $211 = +422 Chips) paired with Spare Trousers (scaled by Two Pair throughout Antes 1–8) and Ride the Bus (+Mult scaling), skipping Ante 4 Small Blind for Economy Tag to accelerate Bull.*
