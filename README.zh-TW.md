# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English Version](README.md)

> **非官方粉絲專案。** 與 LocalThunk、Playstack 無關，也未經其認可。Balatro 是他們的遊戲；本 repo 為研究目的重新實作遊戲規則，不含任何遊戲程式碼或素材。請支持正版。

**快速、規則經過稽核的 Balatro 強化學習基座。** 遊戲規則在 Rust 引擎裡執行，PPO 在同一個行程裡對它訓練，Colab L4 上最快每秒約 **28.1 萬步**。引擎 0.6.0、0.7.0、0.8.0、0.9.0 與 0.10.0 全部 checkpoint、單檔 `safetensors` 權重、無盡模式與 Gold Stake 實驗、篩選／消融模型、嚴格 CRN 評測、訓練 log 與圖表均已上傳並於 Hub 完成 SHA-256 驗證。

![Joker Guide RL v0.10.0：70.40% 白籌碼單組新高 · 無盡 Ante ≥ 12 六倍躍升與 Plasma 550 萬分 · 五階段課程 · 嚴格 CRN · 核心異變 100% 擊殺](docs/figures/progress_v0100_hero.svg)

[跨引擎進展（0.3.1 → 0.10.0）](docs/figures/progress_all_engines.png) · [0.10.0 消融與架構稽核](docs/figures/v0100_ablation_and_arch.png) · [無盡模式紅牌組 vs Plasma（Ante 12 / 1,489 萬分）](docs/figures/v090_endless_red_vs_plasma.png) · [Gold Stake 最難難度突破（8.25×）](docs/figures/v090_gold_stake_comparison.png) · [40× 從零速成對比](docs/figures/v080_speedrun_vs_1B.png)

| 最強 AI | 速度與樣本效率 | 正確性 | 可重現 |
|---|---|---|---|
| 引擎 0.10.0 **JG-Eval v1 單組歷史新高 70.40%**（`v010_white_red_mse_100M`，5 種子均值 68.54%，`--auto-forced` 省 13.6% 步數；0.9.0 **70.2%**／**隨機 68.8%**；0.8.0 四種子 **69.65%**）；**無盡模式紅牌組 Ante ≥ 12 達 0.6%（0.9.0 的 6×）**、**Plasma 單手 550 萬分／Ante ≥ 11 達 9.3%**（0.9.0 紅牌組 **1,489 萬分**）；**Plasma 五階段難度課程**（Black 14.2% → Blue 15.0% → Purple 4.0% → Gold 0.70%–0.86%） | **40× 從零速成**（25M **20.5%**／100M **47.9%**）；L4 **258–281k FPS**；`--auto-forced` 縮減單局步數 **13.6%–19.2%**（T4 等效 **~155–168k 原始步/秒**） | 對照遊戲 1.0.1o 稽核 **393** 項規則；150 張 Joker 全實作；**437/437** Rust 測試與 **50/50** Python 測試；**`cargo-mutants` 0.10.0 核心 53/53 與 0.7–0.9 核心 80/80 全部 100% 擊殺** | 固定評估規範（[JG-Eval v1](docs/EVALUATION.md)）＋**嚴格逐種子 CRN Paired Bootstrap 與 McNemar 檢定**、5 種子 5,000 局驗證、[研究紀錄](docs/RESEARCH_LOG.md)、**563** 檔 SHA-256 封存於 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) |

馬上試試：點 **Open in Colab** 徽章會在 Colab GPU 上編譯引擎並開始訓練；[Hugging Face 頁面](https://huggingface.co/Soane/joker-guide-checkpoints)有幾行就能載入最強 AI 的範例。

Balatro 強化學習專案。遊戲在 Rust 引擎裡跑，訓練在 Python 端進行。兩邊可以在同一個行程裡接（PyO3 擴充 `joker_core`，`fast_ppo.py` 用的）或透過 gRPC 接（Stable-Baselines3）；見 [docs/REFERENCE.zh-TW.md](docs/REFERENCE.zh-TW.md#架構)。

規則照遊戲 1.0.1o 的程式重新實作並逐項稽核；每次訓練（包括失敗的）都記錄了指令、commit、硬體、雜湊與固定的評估（JG-Eval v1）。

## 引擎 0.10.0 發布：零配置提速、大師級合法微操、嚴格 CRN、五階段課程與架構稽核

- **零配置熱路徑與強制單選自動推進（`--auto-forced`）**：`write_action_mask_bool` 與 `step_env_info_fast` 消除 Rust 每步記憶體配置與零權重塑形計算，`--auto-forced` 自動推進唯一合法動作（`CASH_OUT`、不可跳過的 Boss `SELECT_BLIND`），將單局平均決策步數縮減 **13.6%–19.2%**。
- **100% 合法 Balatro 1.0.1o 大師級規則（`play_best.rs` 與 `step.rs`）**：`Brainstorm` 最左格與雙 `Blueprint+Brainstorm` 連鎖複製、跨階段複製切換（`Burglar`、`Riff-Raff`、`Cartomancer`、`Marble Joker`、`Burnt Joker`、`DNA`、`Perkeo`）、出牌前合法手牌排序（`Photograph+HangingChad`、`+Mult` 在 `Glass`/`Polychrome` 左側、留手 `ShootTheMoon`/`RaisedFist` 在 `Steel`/`Baron` 左側）、`DNA` 第 1 手複製、`RideTheBus`/`Obelisk`/`TheOx`/`TheTooth` 保護，以及 `Blackboard`/`Bloodstone` 花色索引修正。
- **白籌碼價值頭控制變因消融（`MSE` vs `HL-Gauss + Hazard`，5,000 局未見牌局）**：
  - `v010_white_red_mse_100M`（`256×2 MLP`、**MSE**、`γ=0.997`）：締造 **JG-Eval v1 單組歷史新高 `70.40%`**（`seed=9999999`，平均 Ante **7.39**、Ante ≥ 2 **98.3%**），5 種子均值 **68.54%**（平均步數 `145.3`），嚴格 CRN 對比 0.9.0 `+1.40 pp`（`p=0.5049`）。
  - 消融證實：在 Welford 有界 `terminal_focus` 獎勵上，連續型 **MSE** 勝過 51 桶 **HL-Gauss**（`64.96%`）達 **+3.58 pp**；而 HL-Gauss 則於重尾無界的無盡模式與多難度課程顯著提升穩定度。
- **無盡模式 40 桶 AMS（`HL-Gauss`，1,024 局確定性，`seed=1000001`）**：
  - **紅牌組（`v010_endless_red_ams_150M`）**：**Ante ≥ 12 達 `0.6%`（0.9.0 `0.1%` 的 6 倍！）**，最高 Ante 12、單手最高 **9,378,281**、P95 **849,469**。
  - **Plasma 牌組（`v010_endless_plasma_ams_150M`）**：連破三項 **Plasma 新高** — 單手最高 **`5,499,025`**（@50M）、Ante ≥ 11 達 **`9.3%`**（@50M）、P95 單手 **`592,208`**（@100M）。
- **Plasma 五階段難度課程與架構實證（鉗位 `--dynamic-loss-scale` + 硬性 `torch.isfinite` 存檔門禁，100% 零 NaN）**：
  - **Plasma 課程（`HL-Gauss + Hazard 0.15`）**：Black **14.20%** → Blue **15.00%** → Purple **4.00%** → Gold AMS **0.70%** → Gold Terminal **0.70%** 5 種子均值（平均 Ante **4.74**、Ante ≥ 2 **98.3%**）。
  - **架構稽核**：`DeepSets 512×2`（180 萬參數）僅達 Blue `4.70%` / **Gold `0.00%`**（加總池化喪失商店與既有小丑之成對關聯）；而 2 層 Pre-LN **Entity Self-Attention Transformer**（81 萬參數）從零僅跑 **5M 步** 即衝上 **平均 Ante `4.78`／Ante ≥ 2 `97.5%`／`0.30%` 勝率**（早期樣本效率為 MLP 約 **4×**，但每步慢 ~11× → 明確確立 `0.11.0` 應打造**僅於商店／卡包／Boss 啟動的事件驅動 Entity Transformer**）。
- **嚴格逐種子 CRN 與 100% 核心異變擊殺**：`eval_compare.py` 改採顯式逐局種子對齊計算 Paired Bootstrap 95% CI 與精確 McNemar 檢定；`cargo-mutants 27.1.0` 核心 0.10.0 **53/53（100.0%）** 異變全數擊殺，**437/437** Rust 測試與 **50/50** Python 測試全綠（[docs/MUTATION_TESTING.md](docs/MUTATION_TESTING.md)）。

**[引擎 0.10.0 發布指南、消融、課程學習與架構稽核報告](docs/RELEASE_0.10.0.zh-TW.md)**（[English](docs/RELEASE_0.10.0.md)） · [results/2026-12-14_v0100_release.json](results/2026-12-14_v0100_release.json) · [results/2026-12-14_endless_v0100.json](results/2026-12-14_endless_v0100.json)

## 引擎 0.9.0 發布：智慧消耗品、無盡模式首破 Ante 12（單手 1,489 萬分）、Gold Stake 8.25× 與異變測試 100% 擊殺

- **智慧消耗品自動選牌（`--smart-tarot`）與白籌碼新高（`v090_white_smart_tarot_200M`）**：純巨集模式完整解鎖 18 種手牌目標型塔羅／幻靈（`Death` 含合法交換手牌位置、`Chariot`、`Justice`、`Hanged Man`、`Strength` Q→K、`Deja Vu`、`Cryptid`、`Aura` 等），JG-Eval v1 衝上 **70.2% 歷史新高**（`seed=1000001`，平均 Ante **7.40**）、**隨機策略 68.8% 歷史新高**（較 0.8.0 大漲 +1.8 pp），5 種子共 5,000 局未見牌局均勝率 **68.76%**。
- **無盡模式突破（`--endless`，支援 Ante 38→39 `naneinf` 官方通關線與 6,000 步上限）**：
  - **紅牌組（`v090_endless_red_250M`）**：**首次突破 Ante 12**、**20.4% 抵達 Ante ≥ 11**（0.8.0 的 **2.5×**）、**57.4% Ante ≥ 10**、**79.9% Ante ≥ 8**（@150M），**單手最高分 14,889,985**（@100M，0.8.0 的 **3.4×**；單局總分 **1.30 億**，P95 單手 **962,348**）。
  - **Plasma 牌組（`v090_endless_plasma_300M`）**：在 2 倍盲注目標下達 **80.9% 抵達 Ante ≥ 8**、**65.2% 通過 Ante 8**（由 53.0% 單調攀升至 65.2%）、**Plasma 首破 Ante 12**（@250M，擊穿 2,880 萬分 Ante 11 Boss），單手最高 **5,026,564**。
- **Gold Stake（最難難度）—— 徹底消除卡死並達成 8.25×–8.6× 勝率飛躍**：
  - **Plasma Gold Stake（`v090_plasma_gold_terminal_100M`）**：5 種子 5,000 局均勝率 **0.86%**（43/5,000 勝，單組最高 **1.0%**）、平均 Ante **4.83**、Ante ≥ 2 **98.1%**、Ante ≥ 3 **91.7%**（為 0.8.0 卡死基準 0.1% 的 **8.6×**）。
  - **紅牌組 Gold Stake（`v090_gold_terminal_200M`）**：5 種子 5,000 局均勝率 **0.82%**（41/5,000 勝，單組最高 **1.3%**）、平均 Ante **4.45**、Ante ≥ 2 **93.4%**（對照從零 PPG 消融組 `v090_red_gold_scratch_200M` 僅 0.10%，證明由白籌碼冠軍遷移可帶來 8.25× 增益）。
- **完整 `cargo-mutants 27.1.0` 異變測試（`0.7.0–0.9.0`）**：核心引擎 **80/80 非等價異變 100% 擊殺**，清除 `smart_discard_best_mask` 死碼，全套 Rust 測試增至 **425/425 全數通過**（見 [docs/MUTATION_TESTING.md](docs/MUTATION_TESTING.md)）。

**[引擎 0.9.0 發布指南、無盡模式、Gold Stake 與異變測試報告](docs/RELEASE_0.9.0.zh-TW.md)**（[English](docs/RELEASE_0.9.0.md)） · [results/2026-12-14_v090_release.json](results/2026-12-14_v090_release.json) · [results/2026-12-14_endless_v090.json](results/2026-12-14_endless_v090.json)

## 引擎 0.8.0 發布：40× 從零速成、69.65% 四種子新高與無盡模式（Ante 11 / 單手 443 萬分）

- **40× 樣本效率從零速成（`v080_scratch_macro_100M`）**：0 預訓練從零開始，使用 `PLAY_BEST` + `DISCARD_BEST` 純巨集模式（`--disable-action-types 0 1 2 --relevant-heads`）+ `terminal_focus.json` + `γ=0.995` + Cosine LR + PPG=2，僅 **2,500 萬步（2.5 分鐘）達 20.5%**（1/40 步數反超 1B 0.6.0）、**5,000 萬步 41.0%**、**1 億步（10 分鐘）47.9%**。
- **四種子 4,000 局泛化新高（`v080_boss_arch6_200M`）**：**69.65% 確定性均勝率**（`seed=20261211` 69.4% 確定性／**67.0% 隨機**、`seed=42` 69.4%、`seed=999999` 69.7%、`seed=7777777` **70.1%**），剪枝優化後吞吐達 **272.3k FPS**（+27%）。
- **無盡模式實測（`BatchEnv(endless=True)`，0 無盡訓練）**：**中位數 Ante 10**（**53.4%** 到達 Ante 10+、**8.7%** 打上 **Ante 11**），**單手最高分 `4,427,691` 分**（單局總分 2,830 萬）！連 10 分鐘從零模型都打上 **Ante 11／單手 117 萬分**！

**[引擎 0.8.0 發布指南、從零速成與無盡模式報告](docs/RELEASE_0.8.0.zh-TW.md)**（[English](docs/RELEASE_0.8.0.md)） · [results/2026-12-14_v080_release.json](results/2026-12-14_v080_release.json) · [results/2026-12-14_endless_v080.json](results/2026-12-14_endless_v080.json)

## 引擎 0.7.0 發布與 Stage-2/3 大突破（19.7% → 69.7%）

透過三項各自完成控制變因消融的升級，JG-Eval v1 勝率（1,000 局、紅牌組／白籌碼、確定性評測）較 0.6.0 1B 模型暴漲 **3.54×**（較 0.4.0 1B 暴漲 **15.5×**）：

1. **引擎 0.6.0 不改規則 Stage-2 終局微調（19.7% → 37.2%）**：改用 `configs/reward/terminal_focus.json`（移除商店／Reroll／賣牌 shaping 懲罰）與 60 輪 critic warmup，僅 150M 步（Colab L4 約 9 分鐘）勝率大漲 **+17.5%**（同條件預設獎勵控制組僅 25.0%）；見 [results/2026-12-13_stage2_v060.json](results/2026-12-13_stage2_v060.json)。
2. **引擎 0.7.0 Boss 合法智慧 `PLAY_BEST` + Amber Acorn 安全 Joker 自動排序（37.2% → 47.9% Zero-Shot）**：完全不重訓，同一組 0.6.0 權重零訓練直接多拿 **+10.7%**；見 [results/2026-12-13_v070_zeroshot.json](results/2026-12-13_v070_zeroshot.json)。
3. **長視界折扣因子（`γ = 0.99 → 0.995 → 0.997`）與 Stage-3 低 LR 精修（47.9% → 63.6% → 69.7%）**：200M 步控制變因對照下，`γ=0.995` 完勝 `γ=0.99` **+8.9%**（61.2% vs 52.3%），350M 達 **63.6%**，Stage-3 精修（`γ=0.997`、`LR=2e-5`）衝上 **69.7%**（`mean_ante 7.373`、`Ante≥2 98.2%`、`Ante≥3 96.0%`；**4 種子共 4,000 局全新未見牌局均勝率 68.19%**、隨機取樣 JG-Eval **65.3%**，完全零背題）。見 [results/2026-12-13_v070_stage2_stage3.json](results/2026-12-13_v070_stage2_stage3.json)。

**69.7% 冠軍 AI 的實戰打法：** Ante 1 Small Blind 陣亡率降至 **0/1,024（0.0%）**；**79.0%** 牌局打進 Ante 8 Boss 且 **88.3%** 成功通關；Violet Vessel 致死率由 87.2% 暴跌至 **36.4%**、Verdant Leaf 由 43.2% 降至 **3.5%**。每局主動刷店 **15.0 次**，懂得先買過渡牌（Ice Cream、Chaos the Clown、Golden Joker）再賣掉換乘算收尾核心（**Ramen**、**Throwback**、**Card Sharp**），搭配 **Mercury（×1,409）** 對子流與 **The Hermit（×1,084）／Temperance（×956）** 經濟循環及 **Director's Cut（×308）** 換 Boss。

**[引擎 0.7.0 發布指南、重現指令、多種子驗證與冠軍行為報告](docs/RELEASE_0.7.0.zh-TW.md)**（[English](docs/RELEASE_0.7.0.md)） · 全部 97 個 Stage-2／0.7.0 檔案均已於 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) 完成 SHA-256 驗證封存。

## 引擎 0.6 發布成果

原始評估為紅牌組／白籌碼、seed 0、1,000 局中勝利 197 局。參見 [1B 學習曲線](results/2026-12-13_v060_silu_2x256_1B.json)及 [51 組實驗恢復紀錄](results/2026-12-13_colab_recovery.json)。兩個還原工具均實際驗證通過：續訓檔逐位元組一致，18 個 state-dict 張量完全一致。跨引擎比較僅為描述性比較，非單一變因實驗。

## 亮點

- **單一改動中進步最多的：** 告訴模型哪幾張牌組成最佳牌型（引擎 0.4），1 億步的平均 ante 從 1.73 到 3.98，第一個 Blind 就輸的比例從 34% 降到 2% 以下。
- **哪個引擎：** 引擎 **0.10.0**（`v0100_release/`）締造白籌碼 JG-Eval v1 單組歷史新高（**70.40%**、`seed=9999999`；5 種子均值 **68.54%** 且步數少 13.6%）、紅牌組無盡 Ante ≥ 12（**0.6%**，0.9.0 的 6×）、Plasma 無盡單手（**550 萬分**）、Ante ≥ 11（**9.3%**）與 P95（**59.2 萬分**）新高，並完成嚴格逐種子 CRN、五階段 Plasma 課程與架構稽核；引擎 **0.9.0**（`v090_release/`）保有白籌碼隨機策略（**68.8%**）、紅牌組無盡單手（**1,489 萬分**）與 Gold Stake 五種子均值（**0.86% Plasma／0.82% Red**、單組 **1.3%**）紀錄；引擎 **0.8.0**（`v080_release/`）保有最高白籌碼四種子確定性均值（**69.65%**）。全部 **563** 個檔案（checkpoint、單檔 `safetensors`、訓練 log、診斷與圖表）均已於 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) 通過 SHA-256 驗證；Hub 根目錄 `config.json` 維持 0.4.0 向下相容，並將 `latest_policy` 指向 **0.10.0**。

## 0.6 AI 的實際打法

197 場勝局中，對子（29.7%）與兩對（28.9%）占出牌次數的 58.6%（高牌由 0.4.0 的 43% 降至 11.9%），`PLAY_BEST` 占全部動作的 26.8%，勝局平均最終現金為 $161.64。1,000 局中冰淇淋共買入 235 次、售出 160 次；Ante 1 Small Blind 陣亡率降至 0.7%，最大高牆為 Violet Vessel（陣亡率 87.2%）。見[完整 0.6 AI 行為分析與第一場勝利戰報](docs/BEHAVIOR_V060_1B.zh-TW.md)（[English](docs/BEHAVIOR_V060_1B.md)）。

**[引擎 0.6.0 發布與重現指南：下載最新模型、重現評估／訓練與查看全部 20 組篩選結果](docs/RELEASE_0.6.0.zh-TW.md)**（[English](docs/RELEASE_0.6.0.md)）。

## 歷史行為分析：引擎 0.4.0（10 億步）

1B 模型的 1,000 局（[docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md)，含一局逐 Ante 的勝利戰報；數據在 [results/2026-12-12_behavior_1B.json](results/2026-12-12_behavior_1B.json)）：

- 靠固定加 Mult / Chips 贏，不是靠牌型：贏的局裡 43% 打 High Card、39% 打 Pair。
- 最常買的 Joker：Banner、Abstract Joker、Blue Joker、Green Joker、Misprint、Swashbuckler、Raised Fist、Gros Michel、Ice Cream、Supernova。45 場勝利中有 31 場最後還拿著 Green Joker。
- 很會存錢：贏的局最後平均有 $150（利息上限是 $25）；隨錢變強的 Bootstraps、Bull 在勝局裡很常見。
- 星球牌只升打得最多的牌型（最常用 Mercury = Pair）；最常買的 Voucher 是 Hieroglyph。

## 快速開始

### 高速路徑（同行程引擎、PyTorch）

需要 Rust、Python 3.10+、PyTorch 與 [maturin](https://www.maturin.rs/)。`--cuda-graph` / `--amp` 需要 CUDA GPU；沒有 GPU 時拿掉這兩個旗標即可用 CPU 訓練。

```bash
pip install maturin
pip install -e ./python-env           # torch、gymnasium、sb3、grpcio 等
# 編譯同行程引擎
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install /tmp/wheels/joker_core-*.whl && cd ../..

# 訓練（不需要 gRPC 伺服器）
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 1024 --n-steps 16 --batch-size 2048 --n-epochs 3 --net-arch 512 512 256 \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy \
  --timesteps 50000000 --out runs/fast1

# 評估 / 在完全相同的牌局上與 SB3 checkpoint 比較
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast runs/fast1/ckpt_latest.pt --episodes 1000
```

輸出都在 `--out` 目錄：`ckpt_latest.pt`（再次執行時自動從這裡接續）、每 `--save-interval` 步（預設 1,048,576）一個 `ckpt_<步數>.pt`，以及 `tb/` 底下的 TensorBoard 記錄。用 `--reward-config configs/reward/<名稱>.json` 可換一套獎勵設定，設定內容會存進 checkpoint。

Colab：`notebooks/colab_train.ipynb`（使用 `fast_ppo`）。

### 當成 Gymnasium 環境使用（搭配你自己的演算法）

依上面的步驟安裝 `joker_core` 之後：

```python
import gymnasium as gym
import joker_env  # 註冊 JokerGuide/Balatro-v0

env = gym.make("JokerGuide/Balatro-v0", deck="red", stake="white")  # 可選：reward_config="configs/reward/minimal.json"
obs, info = env.reset(seed=0)
mask = info["action_mask"]           # 78 個布林值（引擎 0.8–0.10）：23 個動作頭的遮罩串接；也可用 env.action_masks()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

可直接搭配 sb3-contrib 的 `MaskablePPO`。一局結束時，`info` 裡有 `win`、`ante`、`episode_return` 與 `episode_length`。

### gRPC 路徑（SB3 MaskablePPO）

```bash
./scripts/setup.sh                   # 檢查 Python/Rust、編譯引擎、安裝 python-env
# 或手動：
cd rust-engine && cargo build --release && cd ..
cd python-env && pip install -e . && cd ..

./train.sh 4 --timesteps 100000
```

`setup.sh` 不會編譯 `joker_core`；高速路徑請用上面的 maturin 步驟。安裝細節與疑難排解請見 [INSTALL.md](INSTALL.md)。

## 文件

| | |
|---|---|
| [docs/REFERENCE.zh-TW.md](docs/REFERENCE.zh-TW.md) | 架構、各引擎版本的成績、訓練速度、觀測與動作、獎勵、訓練腳本與參數、專案結構、測試 |
| [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) | 每次實驗（含失敗的）、發現、如何新增紀錄 |
| [docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md) | 引擎 0.4 歷史行為報告 |
| [docs/BEHAVIOR_V060_1B.zh-TW.md](docs/BEHAVIOR_V060_1B.zh-TW.md) | 引擎 0.6 行為與 Boss 陣亡率分析及勝利戰報（[English](docs/BEHAVIOR_V060_1B.md)） |
| [docs/RELEASE_0.10.0.zh-TW.md](docs/RELEASE_0.10.0.zh-TW.md) | 引擎 0.10 發布指南：`--auto-forced`、大師級合法微操、70.40% 新高、無盡 6× Ante ≥ 12、五階段課程、嚴格 CRN 與架構稽核（[English](docs/RELEASE_0.10.0.md)） |
| [docs/RELEASE_0.9.0.zh-TW.md](docs/RELEASE_0.9.0.zh-TW.md) | 引擎 0.9 發布指南：智慧消耗品（`--smart-tarot`）、70.2% 新高／68.8% 隨機、無盡 Ante 12（1,489 萬分）、Gold Stake 8.25× 與異變測試（[English](docs/RELEASE_0.9.0.md)） |
| [docs/RELEASE_0.8.0.zh-TW.md](docs/RELEASE_0.8.0.zh-TW.md) | 引擎 0.8 發布指南、40× 從零速成、69.65% 四種子新高與無盡模式實測（[English](docs/RELEASE_0.8.0.md)） |
| [docs/RELEASE_0.7.0.zh-TW.md](docs/RELEASE_0.7.0.zh-TW.md) | 引擎 0.7 發布與重現指南、69.7% 冠軍多種子驗證與行為分析（[English](docs/RELEASE_0.7.0.md)） |
| [docs/RELEASE_0.6.0.zh-TW.md](docs/RELEASE_0.6.0.zh-TW.md) | 引擎 0.6 發布與重現指南、全部 20 組實驗與封存狀態（[English](docs/RELEASE_0.6.0.md)） |
| [docs/EVALUATION.md](docs/EVALUATION.md) | JG-Eval v1 固定評估規範 |
| [docs/AUDIT_FULL.md](docs/AUDIT_FULL.md) | 對照遊戲的規則稽核、引擎版本歷史 |
| [docs/STATE_MACHINE_AUDIT.md](docs/STATE_MACHINE_AUDIT.md)、[docs/MUTATION_TESTING.md](docs/MUTATION_TESTING.md) | 狀態機、隱藏狀態、異變測試 |
| [INSTALL.md](INSTALL.md) | 安裝與疑難排解 |

## 授權

MIT，見 [LICENSE](LICENSE)。授權只涵蓋本 repo 的程式碼，不包括 Balatro 本身。

## 需求

- Rust：近期的 stable 版本（光 `Cargo.toml` 就需要 1.74+）；`protoc` 已內建（要用自己的可設定 `PROTOC`）
- Python 3.10+
- Python 套件：`torch`、`gymnasium`、`numpy`、`stable-baselines3`、`sb3-contrib`、`grpcio`、`grpcio-tools`、`protobuf`、`tensorboard`（見 `python-env/pyproject.toml`）
- 高速路徑：編譯 `joker_core` 需要 `maturin`；`--cuda-graph` / `--amp` 需要 CUDA GPU
