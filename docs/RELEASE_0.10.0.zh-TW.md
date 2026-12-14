# Joker Guide 引擎 0.10.0 發布指南與重現手冊

[English](RELEASE_0.10.0.md) · [README](../README.zh-TW.md) · [Hugging Face Hub（`v0100_release/`）](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v0100_release)

![引擎 0.10.0 主視覺](figures/progress_v0100_hero.svg)

## 引擎 0.10.0 核心更新總覽

引擎 **0.10.0** 維持與 `0.8.0–0.9.0` 完全一致的觀測與遮罩維度（`compact_obs = 608`、`action_mask = 78`），可無縫繼承既有 checkpoint，同時帶來六大核心升級：

1. **零配置熱路徑與強制單選自動推進（`--auto-forced`）**：
   - `write_action_mask_bool` 消除 PyO3 每步 `Vec<f32>` 配置（`rust-engine/src/service/action_mask.rs`）。
   - `step_env_info_fast` 於 `RewardConfig.scale` 對應權重為 0 時跳過無用的 `EnvInfo` 塑形特徵（`rust-engine/src/service/info.rs`）。
   - 新增可選 `--auto-forced` 自動推進唯一合法動作（`CASH_OUT`、不可跳過的 Boss `SELECT_BLIND`），將單局平均決策步數縮減 **13.6%–19.2%**（`167.1 → 145.3 / 135.9` 步），Colab T4 等效原始環境步吞吐達 **~155–168k raw steps/s**（~110–120k decision-steps/s）。
2. **100% 合法 Balatro 1.0.1o 大師級微操規則（`play_best.rs` 與 `step.rs`）**：
   - **`Brainstorm` 最左格站位與雙 `Blueprint`+`Brainstorm` 連鎖複製**（`aim_copiers_at`），並於不同階段自動切換複製對象（`JokerPhase::{SelectBlind, FirstDiscard, PlayDna, ShopEnd}`：`Burglar`、`Riff-Raff`、`Cartomancer`、`Marble Joker`、`Burnt Joker`、`DNA`、`Perkeo`，以及 `Ceremonial Dagger` 置右保護）。
   - **出牌前合法手牌排序**（`optimize_hand_order_for_mask`）：`Photograph + Hanging Chad` 最左側人頭牌、`+Mult` 置於 `Glass`/`Polychrome` 左側、留手 `Shoot the Moon`/`Raised Fist` 置於 `Steel`/`Baron` 左側。
   - **保命與養成規則**：`DNA` 第 1 手單卡複製、`Ride the Bus` 避打人頭牌防歸零、`Obelisk` 避打最常牌型、`The Ox`/`The Tooth` Boss 避險，並修正 `Blackboard`（黑桃 `0`/梅花 `3`）與 `Bloodstone`（紅心 `2`）花色索引錯誤。
3. **40 桶自適應多層級分裂（AMS）前沿快照庫**：
   - 取代均勻快照抽樣，依 Ante 排名二次加權（`∝ (rank + 1)^2`）集中算力突破無盡模式與高難度課程的死亡斷崖。
4. **離散時間存活風險頭（Hazard Head）、FP16 數值防爆與硬性有限值存檔門禁（`fast_ppo.py`）**：
   - 新增 8-Ante 右設限二元交叉熵存活風險輔助頭（`--hazard-coef`），採 PPG 風格凍結共享 `encoder` 梯度（`with torch.no_grad()`）並自 `GraphedUpdate.params` 排除。
   - 動態 FP16 loss scale 鉗位至 `[1.0, 2^24]`（根除長程訓練下溢／溢位 NaN），並於 `save()` 加入硬性 `torch.isfinite` 檢查，杜絕任何含 NaN 的權重落盤；支援跨 `value_mode`（MSE ↔ HL-Gauss）`--init-weights` 載入。
5. **嚴格逐種子對齊 CRN 配對評估（`eval_compare.py`）**：
   - 修復舊版依完成順序索引配對的偏差，改以顯式逐局種子批次執行（`env.reset(seeds=batch)`）並嚴格依 `seed` ID 對齊計算 Paired Bootstrap 95% CI 與精確雙尾 McNemar 檢定（`--save-per-ep`、`--compare-to`）。
6. **完整 `cargo-mutants 27.1.0` 核心異變稽核（`v0.9.0..exp/engine-010`）**：
   - 清除 `step.rs` 中 7 處冗餘重複守衛並補齊 `v010_tests.rs` 後，`action_mask.rs`、`info.rs`、`step.rs` **53/53 可行異變 100.0% 擊殺（0 漏網：52 抓到 + 1 無窮遞迴逾時）**，全套 **437/437** Rust 測試與 **50/50** Python 測試全綠。見 [MUTATION_TESTING.md](MUTATION_TESTING.md)。

---

## 核心實測成果（100% 嚴格逐種子 CRN 與未見種子驗證）

### 1. 白籌碼價值頭控制變因消融（`MSE` vs `HL-Gauss + Hazard`，紅牌組，5,000 局未見牌局）

| Checkpoint | 價值頭設定 | `1000001` | `20261211` | `20260707` | `7777777` | `9999999` | **5 種子均值** | 平均步數 | 嚴格 CRN 對比 0.9.0（`s1000001`, 67.0%） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v010_white_red_mse_100M` | **MSE（`γ=0.997`）** | **68.40%** | **66.70%** | **69.10%** | **68.10%** | **70.40%** *（歷史單組新高！）* | **68.54%** | **145.3** (-13.6%) | `+1.40 pp`（`[-2.40, +5.20]`，McNemar `p=0.5049`） |
| `v010_white_red_clean_100M` | HL-Gauss + 凍結 Hazard `0.15` | 64.10% | 62.50% | 65.00% | 66.10% | 67.10% | 64.96% | **135.9** (-19.2%) | `-2.90 pp`（`[-6.70, +0.90]`，McNemar `p=0.1567`） |
| `v010_white_red_100M` *（未凍結）* | HL-Gauss + 未凍結 Hazard `0.15` | 66.00% | 66.20% | 64.20% | 64.60% | 64.70% | 65.14% | 133.9 (-19.9%) | `-2.10 pp`（`[-6.10, +2.00]`，McNemar `p=0.3398`） |

> **關鍵消融發現**：在經 Welford 標準化的有界 `terminal_focus` 獎勵上，連續型 **MSE** 在 5,000 局上領先 51 桶 **HL-Gauss** 達 **+3.58 pp**（`68.54%` vs `64.96%`，單組新高 **`70.40%`**），因為 Welford 會將回報壓縮於 `[-0.3, +1.8]`，使 HL-Gauss 僅動用約 10 個粗桶；反之在重尾無界的無盡模式（Ante ≥ 12 達 `0.6%`）與多難度課程上，HL-Gauss 能顯著穩定價值估計。

### 2. Plasma 五階段難度課程學習（`256×2 MLP`，`HL-Gauss + Hazard 0.15`，100% 零 NaN）

| 階段 | 難度 | 實驗（步數） | 勝率（`s1000001`） | 95% CI | 平均 Ante | Ante ≥ 2 | Ante ≥ 3 | 平均步數 | 說明 |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| 1 | Black | `s1_black_60M` (60M) | **14.20%** | `[12.17, 16.50]` | **5.99** | **99.8%** | **95.5%** | 119.1 | Eternal 小丑 |
| 2 | Blue | `s2_blue_60M` (60M, AMS) | **15.00%** | `[12.92, 17.35]` | **5.82** | 98.2% | 93.5% | 112.7 | −1 棄牌 |
| 3 | Purple | `s3_purple_80M_v2` (80M, AMS) | **4.00%** | `[2.95, 5.40]` | **5.28** | 98.2% | 93.9% | 102.5 | 3× 盲注成長；改用 `--dynamic-loss-scale` 乾淨重訓 |
| 4 | Gold | `s4_gold_ams_120M` (120M, AMS) | **0.70%** | `[0.34, 1.44]` | 4.60 | 98.4% | 93.1% | 82.0 | CRN 對比 0.9.0 `+0.20 pp`（`p=0.7539`） |
| 5 | Gold | `s5_gold_term_100M` (100M, 無快照) | **0.50%** *（5 種子均值 **0.70%**）* | `[0.21, 1.17]` | **4.74** | **98.3%** | 92.0% | 102.2 | 5 種子：`0.5 / 0.7 / 0.6 / 0.9 / 0.8%` |

### 3. 無盡模式 40 桶 AMS（`HL-Gauss`，1,024 局確定性，`seed=1000001`）

| 模型 | 牌組 | Ante ≥ 8 | Ante ≥ 10 | Ante ≥ 11 | **Ante ≥ 12** | **最高 Ante** | **單手最高分** | P95 單手分 | 平均 Ante |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v090` 跑於 `0.10.0`（Zero-Shot） | Red | 77.7% | 58.2% | 18.4% | 0.1% | 12 | 8,994,119 | 850,836 | 8.77 |
| `v010_endless_red_ams_150M` @100M | Red | 72.9% | 48.2% | 12.0% | 0.2% | 12 | 7,085,272 | 608,803 | 8.49 |
| `v010_endless_red_ams_150M` @150M | Red | 77.0% | 55.1% | 16.8% | **0.6%（0.9.0 的 6×！）** | **12** | **9,378,281** | 849,469 | 8.74 |
| `v090` 跑於 `0.10.0`（Zero-Shot） | Plasma (2×) | 78.6% | 40.3% | 8.3% | 0.1% | 12 | 2,122,849 | 555,846 | 8.64 |
| `v010_endless_plasma_ams_150M` @50M | Plasma (2×) | 75.7% | 37.7% | **9.3%（Plasma 新高！）** | 0.0% | 11 | **5,499,025（Plasma 新高！）** | 507,729 | 8.53 |
| `v010_endless_plasma_ams_150M` @100M | Plasma (2×) | 73.1% | 35.1% | 8.6% | 0.0% | 11 | 2,108,304 | **592,208（Plasma 新高！）** | 8.40 |

### 4. 架構稽核：扁平 MLP vs DeepSets 512 vs Entity Self-Attention Transformer

![引擎 0.10.0 消融與架構實測](figures/v0100_ablation_and_arch.png)

| 架構 | 參數量 | T4 決策步/秒 | 任務（步數） | 勝率 | 平均 Ante | Ante ≥ 2 | 實證結論 |
|---|---:|---:|---|---:|---:|---:|---|
| 扁平 `256×2 MLP` | 1.12M | **118k** | Plasma Blue (60M) / Gold (120M) | 15.0% / 0.70% | 5.82 / 4.74 | 98.2% / 98.3% | 高速基準；但在 Purple → Gold 遭遇表徵瓶頸 |
| `DeepSets 512×2` | 1.80M | 48.1k | Plasma Blue (30M 從零) → Gold (60M AMS) | 4.70% / **0.00%** | 5.17 / 4.55 | 97.3% / 98.6% | 加總池化丟失商店與既有小丑之成對關聯（Gold `p=0.0625`） |
| `Entity Self-Attention` (2 層 Pre-LN) | **0.81M** | 10.7k | Red White（**5M 從零探測**） | **0.30%** | **4.78** | **97.5%** | 早期樣本效率約 **MLP 的 4×**，但每步慢 ~11× → 明確驗證 `0.11.0` 應打造**僅於商店／卡包／Boss 啟動的事件驅動 Entity Transformer** |

---

## 重現指令

```bash
# 編譯引擎 0.10.0 同行程 PyO3 擴充
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# 嚴格逐種子 CRN 評估白籌碼 MSE 冠軍（seed=9999999 單組歷史新高 70.40%，5 種子均值 68.54%）
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v0100_release/v010_white_red_mse_100M/ckpt_100007936.pt \
  --episodes 1000 --seed 9999999 --deck red --stake white --deterministic

# 嚴格 CRN 配對檢定（Paired Bootstrap 95% CI + 精確雙尾 McNemar 檢定）
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v0100_release/v010_white_red_mse_100M/ckpt_100007936.pt \
  --episodes 1000 --seed 1000001 --deck red --stake white --deterministic \
  --compare-to v0100_release/evals/base_white_red_1000001_perep.json

# 評估無盡模式紅牌組 40 桶 AMS（Ante ≥ 12 達 0.6%，單手最高 938 萬分）
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast v0100_release/v010_endless_red_ams_150M/ckpt_150011904.pt \
  --episodes 1024 --seed 1000001 --deck red --stake white --deterministic
```

## 封存產物

引擎 0.10.0 全部 **124** 個檔案（330.0 MB — 12 組零 NaN 乾淨訓練模型、12 個 `.safetensors` 權重、16 份日誌、72 份嚴格 CRN 與逐局評測 JSON、3 張圖表）均已完成 **100% LFS SHA-256 驗證（34/34 LFS + 90 git 檔）** 並封存於 [`Soane/joker-guide-checkpoints :: v0100_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v0100_release)，使 Hub 驗證清冊 `SHA256SUMS` 總計達 **563** 個檔案。
