# 引擎 0.6.0：10 億步 AI 實戰行為分析報告

[English](BEHAVIOR_V060_1B.md) · [README](../README.zh-TW.md) · [0.6.0 發布與重現指南](RELEASE_0.6.0.zh-TW.md) · [歷史 0.4.0 行為報告](BEHAVIOR_1B.md)

本報告分析最強模型 `v060_silu_2x256_1B`（`ckpt_1000013824.pt`，SiLU 兩層 256×2，訓練 seed 0）在 Red Deck／White Stake 上以隨機抽樣動作實測 **1,000 局**（評估 seed `20261211`）的完整行為與失敗診斷：**197 勝（19.7%，Wilson 95% CI 17.35–22.28%）、平均 Ante 6.069、到達 Ante 2：94.0%、到達 Ante 3：89.6%**。

原始數據：[results/2026-12-13_behavior_v060_1B.json](../results/2026-12-13_behavior_v060_1B.json) · [results/2026-12-13_hazard_v060_1B.json](../results/2026-12-13_hazard_v060_1B.json)。

---

## 1. 核心行為摘要

1. **從「無腦高牌」進化到「兩對＋順子／同花」：** 在 0.4.0（1B）的勝局中，High Card 占了 43%，順子＋同花＋葫蘆合計不到 6%。到了 0.6.0（1B），197 場勝局的 11,080 次出牌中，**對子（29.7%）與兩對（28.9%）合計占 58.6%**，High Card 降至 **11.9%**，**順子＋同花＋葫蘆上升至 24.8%**。
2. **`PLAY_BEST` 成為主要出牌手段：** 0.6 新增的一鍵出最佳牌型動作（`PLAY_BEST`，動作 17）占全部動作的 **26.79%**，手動 `PLAY` 僅占 **1.44%**；手動選牌 `SELECT` 從 0.4.0 的 27.3% 大幅降到 **8.10%**，主要用來選牌執行 `DISCARD`（4.29%）。
3. **成長型 Joker 配存錢流派是贏球主力：** 勝局結算平均持有現金 **$161.64**（全 1,000 局平均 $68.68）。勝局結算最常持有的 Joker 為 **Green Joker**（91/197 勝，46.2%）、**Banner**（70 勝，35.5%）、**Abstract Joker**（63 勝，32.0%）、**Bull**（62 勝，31.5%）、**Blue Joker**（60 勝，30.5%）與 **Bootstraps**（60 勝，30.5%）。隨現金成長的 Bull 與 Bootstraps 在勝局結束時的持有比例約為敗局的 **3 倍**（此為統計關聯，非因果證明）。
4. **會買前期過渡牌、也會主動賣掉衰退牌：** 全 1,000 局中，**Ice Cream（冰淇淋）**買入 235 次、售出 160 次（賣出榜第 1 名）；**Popcorn（爆米花）**買入 213 次、售出 80 次（賣出榜第 5 名）。（註：此為總體事件計數，非單筆配對紀錄。）
5. **商店操作更積極，但後期敗局仍常「抱錢陣亡」：** 每局平均 reroll 從 0.4.0 的 4.53 次增加到 **7.41 次**，每局買 Voucher 從 1.27 張倍增到 **2.73 張（勝局達 4.28 張）**。但 673 場後期敗局（Ante 4–8）陣亡時平均仍握有 **$52.86** 與 5.22 張 Joker、分數達到目標的 76.8%，且 **75.8%（510/673）的後期敗局死在 Boss 關**。
6. **Ante 1 幾乎過關，Ante 8 終局 Boss 是最大高牆：** Ante 1 Small Blind 陣亡率僅 **0.7%**（7/1,000；整個 Ante 1 僅輸 60 局）。最致命的 Boss 為 **Violet Vessel（87.2%，41/47）**、**Crimson Heart（52.5%，21/40）**、**Verdant Leaf（41.8%，33/79）**、**Amber Acorn（26.9%，21/78）**，以及一般 Boss 中最棘手的 **The Mouth（25.3%，59/233）**——已從 0.4.0 的約 50%、0.5.0 的 36% 大幅下降。

---

## 2. 出牌牌型分布（全部 1,000 局 vs. 197 場勝局）

分母：全部 1,000 局共出牌 **42,510** 次；197 場勝局共出牌 **11,080** 次。

| 牌型 | 全 1,000 局次數 | 全體占比 | 197 勝局次數 | 勝局占比 | 0.4.0 1B 勝局占比 *（描述性對照）* |
|---|---:|---:|---:|---:|---:|
| Pair（對子） | 11,538 | 27.1% | 3,295 | **29.7%** | 38.5% |
| Two Pair（兩對） | 13,053 | **30.7%** | 3,197 | **28.9%** | 11.0% |
| High Card（高牌） | 4,087 | 9.6% | 1,322 | 11.9% | 42.7% |
| Straight（順子） | 4,987 | 11.7% | 1,170 | 10.6% | 2.4% |
| Flush（同花） | 4,133 | 9.7% | 951 | 8.6% | 1.8% |
| Full House（葫蘆） | 2,621 | 6.2% | 622 | 5.6% | 1.1% |
| Three of a Kind（三條） | 1,836 | 4.3% | 458 | 4.1% | 2.4% |
| Four of a Kind（鐵支） | 147 | 0.3% | 33 | 0.3% | 0.2% |
| Straight Flush（同花順） | 107 | 0.3% | 32 | 0.3% | 0.0% |
| Five of a Kind（五條） | 1 | 0.0% | 0 | 0.0% | 0.0% |

*註：0.4.0（`v040_big_1B`，CPU 45 勝／2,464 手勝局出牌）與 0.6.0 的觀測、動作（`PLAY_BEST`）及網路架構不同，此對照僅作描述性參考。*

---

## 3. 動作分布與經濟指標

### 動作占比（全 1,000 局）

| 動作 | 0.6.0 1B 占比 | 0.4.0 1B 占比 *（對照）* | 說明 |
|---|---:|---:|---|
| `PLAY_BEST` | **26.79%** | — | 0.6 新增巨集，取代絕大多數 `SELECT` + `PLAY` |
| `SELECT_BLIND` | 11.68% | 8.75% | 存活關卡變多，進關比例上升 |
| `CASH_OUT` | 11.14% | 8.17% | |
| `NEXT_ROUND` | 11.14% | 8.17% | |
| `SELECT` | 8.10% | 27.28% | 多數用來選牌棄牌（`DISCARD` 4.29%）或偶爾手動出牌 |
| `BUY_JOKER` | 6.68% | 4.94% | |
| `REROLL` | 4.92% | 2.78% | 刷商店明顯更積極 |
| `DISCARD` | 4.29% | 5.95% | |
| `BUY_PACK` | 2.95% | 3.74% | |
| `USE_CONSUMABLE` | 2.52% | 1.75% | |
| `PICK_PACK_CARD` | 2.44% | 2.90% | |
| `SELL_JOKER` | 1.96% | 1.31% | 主動汰換衰退／前期 Joker |
| `BUY_VOUCHER` | 1.81% | 0.78% | 占比為 0.4.0 的兩倍以上 |
| `PLAY`（手動） | 1.44% | 21.20% | 僅在不想出最佳牌型時手動出牌 |
| `SKIP_BLIND` | 0.86% | 0.64% | |
| `SKIP_PACK` | 0.71% | 1.08% | |
| `SELL_CONSUMABLE` | 0.39% | 0.53% | |
| `REROLL_BOSS` | 0.16% | 0.04% | 搭配 Director's Cut 重抽 Boss |

### 每局平均經濟與商店指標

| 指標 | 0.6.0 全 1,000 局 | 0.6.0 勝局平均 | 0.4.0 全體 *（對照）* | 0.4.0 勝局 *（對照）* |
|---|---:|---:|---:|---:|
| Reroll 次數 | **7.41** | 6.77 | 4.53 | 4.33 |
| 跳過 Blind 次數 | 1.29 | 1.46 | 1.04 | 1.78 |
| 結束時現金 | **$68.68** | **$161.64** | $44.87 | $149.62 |
| 購買 Joker 數 | **6.71** | **7.78** | 5.48 | 7.27 |
| 使用消耗品數 | 4.54 | 4.86 | 3.94 | 5.38 |
| 購買 Voucher 數 | **2.73** | **4.28** | 1.27 | 3.07 |

---

## 4. Joker、消耗品與 Voucher 偏好

### Top 10 最常買入 vs. 最常賣出 Joker（全 1,000 局）

| 排名 | 最常買入（商店） | 次數 | 最常賣出 | 次數 |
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

*（含卡包在內之總取得前五名：Banner 322、Blue Joker 315、Abstract Joker 304、Green Joker 283、Swashbuckler 278。）*

### 終局持有 Top 10 Joker（197 勝局 vs. 803 敗局）

| 排名 | 勝局結束持有 | 次數（占 197 勝） | 敗局結束持有 | 次數（占 803 敗） |
|---:|---|---:|---|---:|
| 1 | **Green Joker** | **91（46.2%）** | Banner | 235（29.3%） |
| 2 | Banner | 70（35.5%） | Abstract Joker | 215（26.8%） |
| 3 | Abstract Joker | 63（32.0%） | Blue Joker | 205（25.5%） |
| 4 | **Bull** | **62（31.5%）** | Swashbuckler | 186（23.2%） |
| 5 | Blue Joker | 60（30.5%） | Green Joker | 184（22.9%） |
| 6 | **Bootstraps** | **60（30.5%）** | Supernova | 124（15.4%） |
| 7 | Swashbuckler | 40（20.3%） | Misprint | 115（14.3%） |
| 8 | Ramen | 37（18.8%） | Bull | 86（10.7%） |
| 9 | Stuntman | 36（18.3%） | Ramen | 82（10.2%） |
| 10 | Burglar | 36（18.3%） | Bootstraps | 80（10.0%） |

*註：終局持有率同時反映單卡強度與倖存者偏差（打到後期的局看過更多商店、也存到更多現金供 Bull／Bootstraps 發揮）。*

### Top 10 消耗品與 Voucher（全 1,000 局）

| 排名 | 消耗品使用 | 次數 | Voucher 購買 | 次數 |
|---:|---|---:|---|---:|
| 1 | **Uranus** *（兩對）* | **705** | **Grabber** *（+1 出牌次數）* | **285** |
| 2 | **Mercury** *（對子）* | **560** | Paint Brush *（+1 手牌上限）* | 276 |
| 3 | The Wheel of Fortune | 426 | Director's Cut *（重抽 Boss）* | 264 |
| 4 | **Saturn** *（順子）* | **378** | Hieroglyph *（Ante -1，手牌 -1）* | 263 |
| 5 | The Hermit *（翻倍現金）* | 374 | Overstock *（+1 商店格）* | 238 |
| 6 | Temperance *（Joker 賣價領錢）* | 357 | Seed Money *（利息上限 $10）* | 217 |
| 7 | **Jupiter** *（同花）* | **273** | Hone *（版本出現率 2×）* | 209 |
| 8 | The Fool | 267 | Wasteful *（+1 棄牌次數）* | 153 |
| 9 | The High Priestess | 237 | Reroll Surplus *（Reroll -$2）* | 153 |
| 10 | **Earth** *（葫蘆）* | **192** | Blank | 121 |

星球牌的使用排序（Uranus → Mercury → Saturn → Jupiter → Earth）與實際最常打出的牌型分布高度一致。

---

## 5. 失敗分析：0.6.0 AI 死在哪裡？

數據來源：[results/2026-12-13_hazard_v060_1B.json](../results/2026-12-13_hazard_v060_1B.json)（`scripts/diagnose_losses.py`，同一批 1,000 局，197 勝／803 敗）：

- **前期（Ante 1）：** 僅輸 **60 局**（6.0%）；第一個 Small Blind 陣亡率僅 **0.7%**（7/1,000，遠低於 0.3.1 的 34%）。Ante 1 敗局平均達到目標分數的 78.4%，剩餘出牌 0.0、剩餘棄牌 0.33、持有 0.9 張 Joker、現金 $5.18。
- **中後期（Ante 4–8）：** 占 **673 場敗局**（全部敗局的 83.8%），其中 **510 場（75.8%）死在 Boss Blind**。後期敗局平均打出目標分數的 **76.8%**，陣亡時仍持有 **5.22 張 Joker** 與 **$52.86 現金**——仍存在「抱著錢陣亡」的改進空間。
- **Ante 8 存活率：** 341 局進入 Ante 8，320 局見到 Ante 8 終局 Boss，其中 **197 局過關（終局 Boss 勝率 61.6%）**、123 局陣亡（陣亡率 38.4%）。

![引擎 0.6.0 1B 各關卡陣亡率](figures/hazard_by_blind_v060_1B.png)

![引擎 0.6.0 1B 各 Boss 陣亡率](figures/boss_hazard_v060_1B.png)

### 最致命 Boss 排行

| Boss | 類型與機制 | 遇見次數 | 陣亡次數 | 陣亡率 |
|---|---|---:|---:|---:|
| **Violet Vessel** | 終局 Boss（Ante 8，3 倍目標分數） | 47 | 41 | **87.2%** |
| **Crimson Heart** | 終局 Boss（Ante 8，每手隨機禁用 1 張 Joker） | 40 | 21 | **52.5%** |
| **Verdant Leaf** | 終局 Boss（Ante 8，賣掉 1 張 Joker 前所有牌失效） | 79 | 33 | **41.8%** |
| **Amber Acorn** | 終局 Boss（Ante 8，翻面並打亂 Joker 順序） | 78 | 21 | **26.9%** |
| **The Mouth** | 一般 Boss（整關只能打同一種牌型） | 233 | 59 | **25.3%** |
| **The Needle** | 一般 Boss（僅 1 次出牌機會） | 216 | 38 | **17.6%** |
| **The Wall** | 一般 Boss（2 倍目標分數） | 211 | 35 | **16.6%** |
| **The Ox** | 一般 Boss（打出最常打的牌型將現金歸零） | 45 | 7 | **15.6%** |
| **The Eye** | 一般 Boss（不可重複出同一種牌型） | 165 | 25 | **15.2%** |
| **The Serpent** | 一般 Boss（每次出牌／棄牌固定補 3 張） | 126 | 19 | **15.1%** |
| **The Water** | 一般 Boss（0 次棄牌） | 264 | 37 | **14.0%** |
| **Cerulean Bell** | 終局 Boss（Ante 8，強制選取 1 張牌） | 89 | 11 | **12.4%** |

對照舊版演進：**The Mouth** 陣亡率從 0.4.0 的約 50% → 0.5.0 的 36% → **0.6.0 1B 的 25.3%**；**The Eye** 從約 31% → 28% → **15.2%**。而 **Violet Vessel**（白籌碼 300,000 分）仍是最大瓶頸，反映模型主要仰賴固定加成／線性成長 Joker（+Chips／+Mult），尚未穩定建構出乘倍（xMult）指數爆發流派。

---

## 6. 第一場勝利紀錄（逐 Ante 文字戰報）

由 `scripts/behavior_report.py` 自動輸出：為 1,000 局評估中**第一場勝利**（並非人工挑選的精華局）。分數為過關時的總分／目標分。

### Ante 1
- **Small**：過關，308 / 300（Full House ×1）；剩 3 手，結算 $4；Joker：無
- 進關前商店／卡包：+Bull（卡包）
- **Big**：過關，464 / 450（Three of a Kind ×1、Straight ×1）；剩 2 手，結算 $6；Joker：Bull
- 進關前商店／卡包：+Spare Trousers、+Blue Joker
- **Boss（The Goad）**：過關，1,692 / 600（Two Pair ×1、Full House ×1）；剩 2 手，結算 $2；Joker：Bull、Spare Trousers、Blue Joker

### Ante 2
- 進關前商店／卡包：+Abstract Joker
- **Small**：過關，2,840 / 800（Two Pair ×1）；剩 3 手，結算 $5；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker
- **Big**：過關，3,784 / 1,200（Two Pair ×1）；剩 3 手，結算 $12；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker
- **Boss（The Flint）**：過關，3,956 / 1,600（Two Pair ×1）；剩 3 手，結算 $21；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker

### Ante 3
- **Small**：過關，5,564 / 2,000（Two Pair ×1）；剩 3 手，結算 $33；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker
- **Big**：過關，6,216 / 3,000（Two Pair ×1）；剩 3 手，結算 $44；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker
- **Boss（The Head）**：過關，6,020 / 4,000（Pair ×1）；剩 3 手，結算 $56；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker

### Ante 4
- 跳過 Small Blind，取得 **Economy Tag**（現金翻倍）
- 進關前商店／卡包：購買 Voucher **Director's Cut**
- **Big**：過關，8,736 / 7,500（Pair ×1）；剩 3 手，結算 $99；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker
- **Boss（The Eye）**：過關，18,187 / 10,000（Pair ×1、High Card ×1）；剩 2 手，結算 $111；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker

### Ante 5
- 進關前商店／卡包：+Ride the Bus
- **Small**：過關，16,192 / 11,000（Two Pair ×1）；剩 3 手，結算 $114；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Big**：過關，17,672 / 16,500（Two Pair ×1）；剩 3 手，結算 $125；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Boss（The Club）**：過關，38,165 / 22,000（Two Pair ×2）；剩 2 手，結算 $137；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus

### Ante 6
- **Small**：過關，21,216 / 20,000（Pair ×1）；剩 3 手，結算 $149；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Big**：過關，43,882 / 30,000（Three of a Kind ×1、High Card ×1）；剩 2 手，結算 $160；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Boss（The Arm）**：過關，49,929 / 40,000（Flush ×1、Two Pair ×1）；剩 2 手，結算 $171；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus

### Ante 7
- **Small**：過關，52,823 / 35,000（Two Pair ×1、Flush ×1）；剩 2 手，結算 $173；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Big**：過關，76,058 / 52,500（Pair ×2、High Card ×1）；剩 1 手，結算 $183；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Boss（The Tooth）**：過關，87,144 / 70,000（Two Pair ×2、Full House ×1）；剩 1 手，結算 $180；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus

### Ante 8
- 進關前商店／卡包：購買 Voucher **Seed Money**
- **Small**：過關，59,324 / 50,000（Flush ×1、Pair ×1）；剩 2 手，結算 $181；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Big**：過關，93,150 / 75,000（Pair ×2、Three of a Kind ×1）；剩 1 手，結算 $196；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus
- **Boss（Cerulean Bell）**：過關，101,550 / 100,000（Three of a Kind ×1、Two Pair ×1、Pair ×1）；剩 1 手，結算 $211；Joker：Bull、Spare Trousers、Blue Joker、Abstract Joker、Ride the Bus

*本局購入 Voucher：Director's Cut、Seed Money、Money Tree；未使用消耗品。整局陣容高度協同：Ante 1 即拿到 Bull（每 $1 提供 +2 籌碼，終局 $211 相當於 +422 籌碼）配 Spare Trousers（全場靠打兩對持續疊加倍率），Ante 4 跳關拿 Economy Tag 直接把現金拉到 $99，Ante 5 補進 Ride the Bus 繼續疊倍率，最後穩健擊敗 Cerulean Bell。*
