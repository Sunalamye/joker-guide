# Joker Guide 引擎 0.9.0 發布說明與重現指南

[English](RELEASE_0.9.0.md) · [README](../README.zh-TW.md) · [Hugging Face Hub（`v090_release/`）](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v090_release)

![Engine 0.9.0 總覽](figures/progress_v090_hero.svg)

## 引擎 0.9.0 核心改動

引擎 **0.9.0** 完整沿用 0.8.0 的觀測與動作遮罩維度（`compact_obs = 608`、`action_mask = 78`），0.8.0 權重可直接無縫遷移，並加入四大升級與完整異變測試稽核：

1. **智慧消耗品自動選牌（`--smart-tarot` / `smart_consumable_target: bool`，預設 `false`）**：
   - 在純巨集模式（`--disable-action-types 0 1 2`）下當 `selected_mask == 0` 時，自動為全部 18 種手牌目標型塔羅／幻靈挑選最佳合法目標（`Death` 含合法手牌交換位置、`The Chariot`、`Justice`、`The Hanged Man`、`Strength` 優先 Q→K 並保護 K、`The Devil`、`The Tower`、`The Empress`、`The Hierophant`、`The Magician`、`The Lovers`、花色塔羅、`Deja Vu`、`Cryptid`、`Trance`、`Medium`、`Talisman`、`Aura`），若玩家已手動選牌（`selected_mask != 0`）則完全尊重手動目標。
2. **無盡模式訓練（`--endless`）與 Ante 38→39 `naneinf` 官方通關線**：
   - `EnvState::advance_ante()` 在打通 Ante 38 Boss（進入 Ante 39 `naneinf`）時正式判定無盡通關，並將無盡模式單局步數上限提升至 `MAX_STEPS * 4`（`6,000` 步）。
   - `play_best.rs` 補齊 Plasma Deck 平衡公式 `((chips + mult) / 2)^2`、`Triboulet`、`Sock and Buskin`、`Hack`、`Dusk`、`Bloodstone` 與 `Baron`＋鋼鐵 K 的低單牌高牌留手策略。
   - 新增 `configs/reward/endless_climb.json` 與 `configs/reward/gold_climb.json`。
3. **徹底解決 Gold Stake 卡死並達成 8.25×–8.6× 勝率突破**：
   - 透過純巨集＋`--smart-tarot` 消除 0.8.0 的 `SELECT` 拖步卡死（`mean_len` 從 909 降至 110–126），Plasma Gold Stake 達到 **5 種子均值 0.86%／平均 Ante 4.83／Ante ≥ 2 98.1%**，紅牌組 Gold Stake 達 **5 種子均值 0.82%／單組最高 1.3%**。
4. **完整 `cargo-mutants 27.1.0` 異變測試稽核（`v0.6.0..exp/engine-09`）**：
   - 核心引擎（`scoring.rs`、`action_mask.rs`、`info.rs`、`state.rs`、`step.rs` 共 82 個異變）：補齊 `src/service/v09_tests.rs` 10 組規格測試後達成 **80/80 非等價異變 100% 擊殺**（全套 Rust 測試 **425/425 通過**）。
   - `play_best.rs` 結構函式（`is_xmult_slot`、`optimize_joker_order`、`next_k_subset`、`smart_discard_best_mask`）：清除 `smart_discard_best_mask` 死碼（99 → 97 異變），**80/97 擊殺**，殘留 17 個均驗證為等價優化或單調權重尺度異變。見 [MUTATION_TESTING.md](MUTATION_TESTING.md)。

---

## 核心成果總表（全部經未見種子獨立稽核）

### 1. 白籌碼（`--smart-tarot`，紅牌組）—— 創 JG-Eval v1 與隨機策略雙新高

| Checkpoint | `seed=1000001`（確定性） | `seed=1000001`（隨機） | `seed=20261211`（確定性 / 隨機） | `seed=20260707` | `seed=7777777` | `seed=9999999` | **5 種子 5,000 局均值** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v090_white_smart_tarot_200M/ckpt_150011904.pt` | **70.2%**（Ante 7.40） | **68.8%**（+1.8 pp！） | **68.6%** / 66.1% | 67.8% | 69.8% | 67.4% | **68.76%** |

### 2. 無盡模式（1,024 局確定性，紅牌組 vs Plasma 牌組）

![無盡模式紅牌組 vs Plasma](figures/v090_endless_red_vs_plasma.png)

| 模型 | 牌組 | Ante ≥ 8 | Ante ≥ 9（通關） | Ante ≥ 10 | Ante ≥ 11 | **最高 Ante** | **單手最高分** | P95 單手分 | 平均 Ante |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 引擎 0.8.0 冠軍（0 無盡訓練） | Red | 70.1% | ~68% | 51.0% | ~8.0% | 11 | 4,427,691 | ~550,000 | ~8.10 |
| `v090_endless_red_250M` @100M | Red | 73.9% | 63.6% | 51.3% | 14.8% | **12** | **14,889,985**（總分 1.30 億） | 756,167 | 8.55 |
| `v090_endless_red_250M` @150M | Red | **79.9%** | 67.6% | 57.1% | 18.4% | **12** | 5,001,093 | 907,555 | **8.87** |
| `v090_endless_red_250M` @250M | Red | 77.5% | **68.5%** | **57.4%** | **20.4%**（2.5×） | **12** | **8,516,123** | **962,348** | 8.81 |
| `v090_endless_plasma_300M` @250M | Plasma（2×） | 77.2% | 60.0% | 37.7% | 8.4% | **12**（2,880 萬 Boss！） | 2,030,625 | 527,076 | 8.50 |
| `v090_endless_plasma_300M` @300M | Plasma（2×） | **80.9%** | **65.2%** | **42.2%** | **9.0%** | 11 | 1,876,900（50M 峰值 **5,026,564**） | **551,980** | **8.70** |

### 3. Gold Stake（最難難度，5 種子 5,000 局稽核）

![Gold Stake 對比](figures/v090_gold_stake_comparison.png)

| 模型 | 牌組／起點 | `1000001` | `20260707` | `7777777` | `9999999` | `20261211` | **5 種子均值** | **平均 Ante** | **Ante ≥ 2** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 引擎 0.8.0（`v080_gold_stake_200M`） | Red／全 23 動作頭 | — | — | — | — | 0.1% | 0.10%（卡死） | 1.41 | 29.0% |
| `v090_red_gold_scratch_200M` @150M | Red／從零訓練（PPG=2） | 0.1% | 0.1% | 0.1% | 0.1% | — | 0.10%（4 種子） | 4.15 | 92.7% |
| `v090_gold_terminal_200M` @200M | Red／白→金遷移 | 0.4% | **1.3%** | 0.9% | 0.7% | 0.8% | **0.82%**（8.2×） | 4.45 | 93.4% |
| `v090_plasma_gold_terminal_100M` @100M | Plasma／Plasma→金遷移 | **1.0%** | 0.6% | 0.7% | **1.0%** | **1.0%** | **0.86%**（8.6×） | **4.83** | **98.1%** |

---

## 重現指令

```bash
# 編譯引擎 0.9.0 同行程 PyO3 模組
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# 評測白籌碼 --smart-tarot 冠軍（70.2% 確定性 / 68.8% 隨機）
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt \
  --episodes 1000 --seed 1000001 --deck red --stake white --deterministic

# 評測紅牌組無盡模式冠軍（Ante 12 / 20.4% Ante ≥ 11）
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast v090_release/v090_endless_red_250M/ckpt_250019840.pt \
  --episodes 1000 --seed 1000001 --deck red --stake white --deterministic

# 評測 Plasma Gold Stake 冠軍（5 種子 0.86% / 平均 Ante 4.83）
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v090_release/v090_plasma_gold_terminal_100M/ckpt_100007936.pt \
  --episodes 1000 --seed 1000001 --deck plasma --stake gold --deterministic
```

## 完整封存與 SHA-256 驗證

全部 **72** 個引擎 0.9.0 檔案（512.9 MB —— 含 8 組完整訓練 checkpoint、7 份冠軍 `.safetensors` 權重、訓練 log、評測 JSON 與圖表）均已封存並通過 **100% LFS SHA-256 逐檔驗證（45/45）** 於 [`Soane/joker-guide-checkpoints :: v090_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v090_release)，Hub 根目錄 `SHA256SUMS` 總計收錄 **439** 個已驗證檔案。
