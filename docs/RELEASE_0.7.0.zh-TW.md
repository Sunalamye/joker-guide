# 引擎 0.7.0 發布、重現指南與 69.7% 冠軍 AI 行為分析

[English Version](RELEASE_0.7.0.md)

引擎 0.7.0 在維持完整 608 維緊湊觀測／77 維動作遮罩相容性與 100% 規則忠實度（**413/413** Rust 測試全數通過）的前提下，將 JG-Eval v1 勝率（紅牌組／白籌碼、確定性評測）較引擎 0.6.0 十億步基準模型暴漲 **3.54×**（**19.7% → 69.7%**；4 組未見種子共 4,000 局均勝率 **68.19%**；隨機取樣 JG-Eval **65.3%**）。

![跨引擎與 Stage-2/3 勝率演進](figures/progress_all_engines.png)

## 1. 引擎 0.7.0 核心升級（`exp/engine-07`）

1. **Boss 合法且感知牌型等級與 Joker 的智慧 `PLAY_BEST`**（`rust-engine/src/service/play_best.rs` — `smart_play_best_mask`）：
   - 出牌前嚴格遵守 Boss 規則：**The Psychic** 自動補滿 5 張（挑最低非 Steel 牌）、**The Mouth** 鎖定首手牌型、**The Eye** 避開已出牌型、**Cerulean Bell** 必帶強制牌、現金 ≥ $15 時軟性避開 **The Ox**。
   - 依升級後的 `hand_levels` 與持有 Joker 預估各候選牌型得分（涵蓋 High Card 至 Straight Flush 及 Stone 牌附加），不再只看原始點數。
2. **Amber Acorn 安全的 Joker 自動最佳排序**（`optimize_joker_order`）：
   - 模擬合法玩家免費拖曳排序：`+Chips`/`+Mult` 左 → Polychrome `+Mult` 中 → `×Mult` 右 → `Ceremonial Dagger` 最右，並將 `Blueprint` 緊貼最強可複製 Joker 左側。
   - 若任一張 Joker 面朝下（`face_down == true`，即 **Amber Acorn**），完全不重排（零隱藏資訊外洩）。
3. **Stage-2 終局微調工具與純終局獎勵**：
   - `fast_ppo.py` 新增 `--init-weights`（僅載入 `.pt`／`.safetensors` 權重，重置 optimizer／reward_norm／step=0）與 `--critic-warmup-iters`（先單獨校準 `vf_net` + `value_head` 再解凍策略）。
   - 新增 `configs/reward/terminal_focus.json`（`win_reward=10.0, lose_base=-1.0, blind_clear=0.1, ante_progress=0.1`，所有 shaping 懲罰歸零）與 `configs/reward/pure_win.json`。
4. **可選 `--entity-attention` 跨實體注意力編碼器**（`python-env/src/joker_env/encoder.py`）：
   - 2 層 Pre-LN SDPA Self-Attention，涵蓋全域 `[CTX]` 與各槽位實體（`joker`、`shop`、`pack`、`consumable`、`hand`），相容 CUDA Graph 並通過 compact/full 一致性單元測試。

## 2. 逐階段演進與控制變因消融（19.7% → 69.7%）

![Stage-2/3 與 γ 消融曲線](figures/progress_v070_curves.png)

| 階段／實驗 | 引擎 | 設定與關鍵改動 | JG-Eval v1 勝率 (95% CI) | 平均 Ante | Ante≥2 | Ante≥3 |
|---|---|---|---:|---:|---:|---:|
| `v060_silu_2x256_1B`（1B 基準） | `0.6.0` | 預設 shaping、`γ=0.99` | 19.7% | 6.069 | 94.0% | 89.6% |
| `s2_default_arch5`（150M 控制組） | `0.6.0` | 預設 shaping、`LR=1e-4`、存檔重開 | 25.0% | 6.403 | 95.8% | 92.2% |
| `s2_purewin_arch5`（200M） | `0.6.0` | `pure_win.json`、存檔重開 | 28.6% | 5.881 | 88.4% | 82.8% |
| `s2_terminal_arch5`（150M） | `0.6.0` | `terminal_focus.json`、存檔重開 | 32.3% | 6.617 | 95.0% | 92.2% |
| **`s2_terminal_fresh`（150M）** | **`0.6.0`** | **`terminal_focus.json`、全新開局** | **37.2%** | 6.571 | 94.1% | 91.1% |
| 引擎 0.7.0 Zero-Shot（+0M） | `0.7.0` | 直接載入 `s2_terminal_fresh` 權重 | **47.9%** | 7.012 | — | — |
| `v070_s2_g990_200M`（200M 控制組） | `0.7.0` | `terminal_focus`、**`γ=0.99`**、`LR=5e-5` | 52.3% `[49.3, 55.4]` | 7.182 | 97.1% | 95.2% |
| `v070_s2_g995_400M`（350M） | `0.7.0` | `terminal_focus`、**`γ=0.995`**、`LR=5e-5` | **63.6%** `[60.6, 66.5]` | 7.241 | 97.6% | 95.0% |
| **`v070_s3_polish_200M`（100M）** | **`0.7.0`** | **`terminal_focus`、`γ=0.997`、`LR=2e-5`** | **69.7%** `[66.8, 72.5]` | **7.373** | **98.2%** | **96.0%** |

> **嚴謹說明：** 跨引擎比較（0.6.0 → 0.7.0）因 `PLAY_BEST` 語義改變屬描述性比較；而在同引擎內，0.6.0 的獎勵消融（37.2% vs 25.0% 控制組）與 0.7.0 的折扣因子消融（200M 步 61.2% vs 52.3%）皆為嚴格單一變因對照。

## 3. 多組未見種子泛化驗證（4,000 局完全獨立牌局，零背題）

`BatchEnv` 每局重開均以 `r.gen_range(1..u64::MAX)` 抽取全新 64-bit 隨機 seed（且 `rng_from_seed(0)` 使用 `StdRng::from_entropy()`）。以 4 組互不重疊的 1,000 局測試冠軍模型 `v070_s3_polish_200M/ckpt_100007936.pt`：

| 評測組 | 取樣模式 | 局數 | 勝率 (95% CI) | 平均 Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|---:|
| JG-Eval v1 (`seed=20261211`) | 確定性 (mode) | 1,000 | **69.7%** `[66.8, 72.5]` | 7.373 | 98.2% | 96.0% |
| JG-Eval v1 (`seed=20261211`) | 隨機取樣 (sample) | 1,000 | **65.3%** `[62.4, 68.2]` | 7.262 | 97.4% | 95.4% |
| 全新未見 `seed=42` | 確定性 (mode) | 1,000 | **68.2%** `[65.2, 70.9]` | 7.340 | 97.9% | 95.4% |
| 全新未見 `seed=999999` | 確定性 (mode) | 1,000 | **67.9%** `[64.9, 70.7]` | 7.402 | 98.2% | 96.6% |
| 全新未見 `seed=7777777` | 確定性 (mode) | 1,000 | **67.0%** `[64.1, 69.8]` | 7.422 | 98.4% | 96.8% |
| **4 種子平均** | **確定性** | **4,000** | **68.19%** | **7.384** | **98.2%** | **96.2%** |

## 4. 冠軍 AI 行為與 Boss 致死率分析（1,024 局）

![Boss 致死率劇降對比](figures/boss_hazard_v070_champion.png)

![逐關陣亡率曲線](figures/hazard_by_blind_v070_champion.png)

- **開局零失誤與決戰統治力**：Ante 1 Small Blind 陣亡率 **0/1,024（0.0%）**；**809/1,024（79.0%）** 挺進 Ante 8 Boss，且 **714/809（88.3%）** 成功斬殺通關！
- **Boss 致死率大幅崩跌（0.6.0 1B → 0.7.0 冠軍）**：
  - **Violet Vessel**：87.2% → **36.4%**（−50.8%）
  - **Crimson Heart**：53.7% → **20.2%**（−33.5%）
  - **Amber Acorn**（面朝下不作弊）：44.3% → **12.3%**（−32.0%）
  - **Verdant Leaf**：43.2% → **3.5%**（−39.7%）
  - **The Needle**：36.1% → **9.3%** · **The Wall**：27.6% → **5.1%** · **The Mouth**：25.3% → **7.8%** · **The Eye**：19.7% → **4.3%** · **The Ox**：18.2% → **4.2%**
- **主動刷店與乘算收尾陣容**：每局主動刷店 **15.02 次**（佔總動作 `7.59%`）、買入 **7.93 張 Joker**、使用 **7.59 張消耗品**、買入 **2.63 張 Voucher**。懂得賣出過渡牌（**Ice Cream** ×204、**Chaos the Clown** ×179、**Swashbuckler** ×174、**Golden Joker** ×137）轉型乘算／成長收尾陣容：**Green Joker**（290 勝場持有）、**Banner**（263）、**Bull**（195）、**Abstract Joker**（184）、**Ramen**（177）、**Bootstraps**（174）、**Throwback**（171，搭配勝場平均跳關 4.46 次）、**Card Sharp**（155，搭配 45.6% 對子與 **Mercury** ×1,409），經濟面靠 **The Hermit**（×1,084）、**Temperance**（×956）與 **Grabber**（375）／**Overstock**（310）／**Director's Cut**（308）支撐。

## 5. 重現指令與 Hugging Face Hub 封存

所有 checkpoint、`.safetensors` 權重、訓練 log、eval JSON、診斷檔與圖表皆已上傳至 [`Soane/joker-guide-checkpoints`](https://huggingface.co/Soane/joker-guide-checkpoints) 並完成 SHA-256 驗證（`SHA256SUMS` 共 311 筆）：

- **冠軍單檔權重**：`v070_stage2_stage3/v070_s3_polish_200M/model.safetensors`（`sha256: 2402a9191969cf624ee851866150f12cc8945cd8070f2881e077b25e757a8ae3`）
- **冠軍完整 checkpoint**：`v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt`

```bash
# 1. 編譯引擎 0.7.0
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# 2. 下載並於 JG-Eval v1（1,000 局）重現 69.7% 冠軍成績
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Soane/joker-guide-checkpoints', 'v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt'))"
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast <path/to/ckpt_100007936.pt> --episodes 1000 --seed 20261211 --deterministic
```
