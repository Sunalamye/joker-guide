# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English Version](README.md)

> **非官方粉絲專案。** 與 LocalThunk、Playstack 無關，也未經其認可。Balatro 是他們的遊戲；本 repo 為研究目的重新實作遊戲規則，不含任何遊戲程式碼或素材。請支持正版。

**快速、規則經過稽核的 Balatro 強化學習基座。** 遊戲規則在 Rust 裡執行，PPO 透過 PyO3 同行程訓練。已發布的引擎 0.8.0 實驗在 Colab L4 達到每秒約 **27.2 萬步**。Checkpoint、`safetensors` 權重、訓練 log、評估與封存校驗碼可在 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) 取得。

**目前正式發布版：[v0.10.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.10.0)。** 引擎 0.10 新增零配置動作遮罩／資訊快路徑、可選 `--auto-forced` 唯一合法動作自動推進、100% 合法 Balatro 1.0.1o 大師級微操（`Brainstorm` 最左格與雙連鎖複製、跨階段切換、出牌前合法手牌排序、`DNA`/`RideTheBus`/`Obelisk` 保護）、40 桶 AMS 前沿快照庫、PPG 凍結編碼器之 8-Ante 存活風險頭（`--hazard-coef`）、鉗位動態 FP16 loss scale + 硬性 `torch.isfinite` 存檔門禁，以及嚴格逐種子對齊 CRN 評估（`--save-per-ep`、`--compare-to`）。全部 124 個檔案（330 MB，34/34 LFS SHA-256 驗證；Hub 總計 563 檔）已封存於 Hugging Face 的 `v0100_release/`。所有分數來自模擬器，尚未完成原版遊戲重播驗證。

**0.11 開發候選：** [feat/engine-011](https://github.com/Sunalamye/joker-guide/tree/feat/engine-011) 已加入訓練邊界修正、明確原生事件、可選的 Entity／輔助任務與重現工具。本輪完整 Python／Rust suites、真 T4 CUDA gates 與 **110 個 production 異變**均通過；實際更新時間、來源雜湊與原始紀錄見 [工程驗收報告](docs/ENGINE_0.11_VALIDATION.md)。旗標與範圍見 [實作狀態](docs/ENGINE_0.11_STATUS.md)及 [0.11 路線圖](docs/ENGINE_0.11_ROADMAP.zh-TW.md)。多 training-seed 訓練與新 holdout 尚未執行，正式發布版仍為 **0.10.0**，原模型推薦維持不變。

![引擎 0.10.0 主視覺](docs/figures/progress_v0100_hero.svg)

## 引擎 0.10.0：發布模型、消融與評估範圍

| 發布 checkpoint（`v0100_release/`） | 評估方式 | 記錄結果 |
|---|---|---|
| `v010_white_red_mse_100M`（Red/White，MSE，`--auto-forced`） | 五組嚴格 CRN 確定性策略，每組 1,000 局 | **3,427 / 5,000 勝＝68.54%**；單組新高 **704 / 1,000（70.40%）**（`9999999`）；平均步數 **145.3**（-13.6%）；`1000001` 嚴格 CRN 對比 0.9.0 `+1.40 pp`（`p=0.5049`） |
| `v010_white_red_clean_100M`（Red/White，HL-Gauss + 凍結 Hazard `0.15`） | 五組嚴格 CRN 確定性策略，每組 1,000 局 | **3,248 / 5,000 勝＝64.96%**；平均步數 **135.9**（-19.2%）— 於 Welford 有界 `terminal_focus` 獎勵上，連續型 MSE 領先 51 桶 HL-Gauss **+3.58 pp** |
| Plasma 五階段課程（`HL-Gauss + Hazard 0.15`，100% 零 NaN） | 嚴格 CRN `1000001`（每階段 1,000 局；階段 5 五組共 5,000 局） | Black **14.20%**（142/1,000）→ Blue **15.00%**（150/1,000）→ Purple **4.00%**（40/1,000）→ Gold AMS **0.70%**（7/1,000）→ Gold Terminal **35 / 5,000＝0.70%**（平均 Ante **4.74**） |
| 無盡模式 40 桶 AMS（`HL-Gauss`，`1000001`，每組 1,024 局） | 確定性無盡模式（`--auto-forced`） | Red @150M：**6 / 1,024（0.59%）達 Ante ≥ 12**（單手 `9,378,281`）；Plasma @50M：**95 / 1,024（9.28%）達 Ante ≥ 11**、單手 **`5,499,025`**；Plasma @100M：P95 **`592,208`** |
| 架構稽核（`DeepSets 512` vs 2 層 Pre-LN `Entity Self-Attention`） | 嚴格 CRN `1000001`（每組 1,000 局） | `DeepSets 512`（180 萬參數）：Blue `4.70%` → Gold **`0.00%`**（`p=0.0625`）；`Entity Self-Attention`（81 萬參數，Red/White **5M 從零探測**）：**平均 Ante `4.78`**、**Ante ≥ 2 `97.5%`**、**`0.30%` 勝**（早期樣本效率約 MLP 的 4×，每步成本約 11×） |

五組評估種子為 `1000001`、`20260707`、`7777777`、`9999999`、`20261211`；多組列皆為單一已訓練 checkpoint 之跨組評估，非五次獨立訓練。0.10.0 核心 `cargo-mutants 27.1.0` 差異稽核（`action_mask.rs`、`info.rs`、`step.rs`）：**53/53 可行異變全數擊殺（100.0%，0 漏網：52 抓到 + 1 逾時）**，全套 **437/437** Rust 測試與 **50/50** Python 測試全綠。

**[引擎 0.10 發布、消融與架構稽核指南](docs/RELEASE_0.10.0.zh-TW.md)**（[English](docs/RELEASE_0.10.0.md)）· [一般模式與課程紀錄](results/2026-12-14_v0100_release.json) · [無盡模式紀錄](results/2026-12-14_endless_v0100.json) · [0.10.0 消融與架構圖](docs/figures/v0100_ablation_and_arch.png) · [跨引擎進展（0.3.1 → 0.10.0）](docs/figures/progress_all_engines.png)

## 引擎 0.9.0：發布模型與評估範圍

| 發布 checkpoint | 評估方式 | 記錄結果 |
|---|---|---|
| 白籌碼 Smart-Tarot，150M | 五組確定性策略，每組 1,000 局 | **3,438 / 5,000 勝＝68.76%** |
| 紅牌組金籌碼遷移，200M | 五組確定性策略，每組 1,000 局 | **41 / 5,000＝0.82%**；平均 Ante **4.4528** |
| Plasma 金籌碼遷移，100M | 五組確定性策略，每組 1,000 局 | **43 / 5,000＝0.86%**；平均 Ante **4.8396** |
| 紅牌組金籌碼從零訓練，150M | 四組確定性策略，每組 1,000 局 | **4 / 4,000＝0.10%** |

五組評估種子為 `1000001`、`20260707`、`7777777`、`9999999`、`20261211`；從零訓練那列沒有第五組。每列都是同一個已訓練 checkpoint 的多組評估，不是五次獨立訓練。白籌碼的 **70.2% 確定性／68.8% 隨機策略**來自 `1000001`；固定 benchmark 種子 `20261211` 則為 **68.6%／66.1%**。另做的隨機策略評估不包含在 5,000 局確定性合計中。

無盡模式每次記錄 **1,024 局**。紅牌組 **100M** 的最高單手分數為 **14,889,985**；紅牌組 **250M** 有 **209/1,024 局到達 Ante ≥ 11（20.4102%）**，但該 checkpoint 的最高單手是 **8,516,123**。兩者都到達 Ante 12。Plasma **250M** 到達 Ante 12，發布的 **300M** checkpoint 最高為 Ante 11；Plasma 的 **5,026,564** 最高單手來自 **50M**。到達 Ante 12 不等於已通過 Ante 12。

0.8 與 0.9 的引擎行為、checkpoint 訓練歷程及評估種子組不同，無法將成績差單獨歸因於 Smart-Tarot 或遷移學習，也不能把 0.9 五組均值寫成已證明優於 0.8 四組均值。異變測試報告另列測試抓到、逾時與尚未完整證明等價的存活異變，並不代表整個引擎已獲得完全正確性保證。

**[引擎 0.9 發布與重現指南](docs/RELEASE_0.9.0.zh-TW.md)**（[English](docs/RELEASE_0.9.0.md)）· [一般模式紀錄](results/2026-12-14_v090_release.json) · [無盡模式紀錄](results/2026-12-14_endless_v090.json) · [異變測試範圍與結果](docs/MUTATION_TESTING.md)

[勘誤後的 0.9 總覽圖](docs/figures/progress_v090_hero_corrected.svg)依據上方已封存的數值，分開標示 checkpoint 與異變測試範圍。[原始 0.9 主視覺](docs/figures/progress_v090_hero.svg)、[無盡圖表](docs/figures/v090_endless_red_vs_plasma.png)與[金籌碼圖表](docs/figures/v090_gold_stake_comparison.png)保留為發布時的歷史資產。原圖中的四組均值、倍數、不同 checkpoint 混合成績與記憶判定文字，均以本頁勘誤後的數值及限制為準。

### 歷史引擎 0.8 發布摘要

| 已發布策略 | 從零訓練成果 | v0.8.0 發布驗證紀錄 | 證據 |
|---|---|---|---|
| 四組評估種子合計 **2,854 / 4,096 勝＝69.68%**；單組最高 **70.1%**，另做隨機策略評估 **67.0%** | 100M 步達 **47.9%**；記錄的全程時間 **747 秒（12 分 27 秒）** | 對照 1.0.1o 稽核 393 項規則；150 張 Joker；發布時 414 個 Rust、15 個 Python 測試通過 | [原始評估](results/2026-12-14_v080_release.json)、[評估規範](docs/EVALUATION.md)、[研究紀錄](docs/RESEARCH_LOG.md) |

這四組是對**同一個已訓練 checkpoint**使用不同評估種子，並非四次獨立訓練。原發布的「4,000 局／69.65%」先將各組百分比四捨五入才取平均；原始紀錄實際為**每組 1,024 局**，合計勝率 **69.677734375%**。原始實驗數值保留不動，相關說明文字已修正。舊 commit 與封存圖片可能仍保留當時標示，請以此處更正後的局數與表格為準。

[原發布摘要圖](docs/figures/progress_v080_hero.svg) · [跨引擎進展](docs/figures/progress_all_engines.png) · [從零訓練比較](docs/figures/v080_speedrun_vs_1B.png) · [無盡模式](docs/figures/v080_endless_mode.png)

要評估目前的白籌碼策略，請使用下方[固定引擎 0.9.0 的載入步驟](#評估已發布的引擎-090-白籌碼策略)。[0.8 指南](docs/RELEASE_0.8.0.zh-TW.md)保留該版本的固定重現命令。**Open in Colab** 徽章會開啟 `main` 分支上的訓練 notebook。

訓練端可透過 `joker_core` PyO3 擴充與 Rust 引擎在同一個行程裡執行（`fast_ppo.py`），或透過 gRPC 使用 Stable-Baselines3；見 [docs/REFERENCE.zh-TW.md](docs/REFERENCE.zh-TW.md#架構)。[研究紀錄](docs/RESEARCH_LOG.md)與 `results/` 保存各實驗的設定與結果，也包含失敗的嘗試。

## 歷史：引擎 0.8.0 已發布成果

- **白籌碼公開策略 `v080_boss_arch6_200M`：** 四組確定性評估種子（`20261211`、`42`、`999999`、`7777777`）各 1,024 局，分別 **711、711、714、718 勝**，合計 **69.68%**。另在 `20261211` 以隨機策略評估得到 **67.0%**。此實驗末端吞吐為 **262.2k 步／秒**；另一次 `v080_champ_s4_300M` 達 **272.3k 步／秒**。
- **從隨機權重開始的 `v080_scratch_macro_100M`：** 使用 `PLAY_BEST` + `DISCARD_BEST`、`--disable-action-types 0 1 2 --relevant-heads`、`terminal_focus.json`、`γ=0.995`、Cosine LR 與 PPG=2，25M 步達 **20.5%**、50M 達 **41.0%**、100M 達 **47.9%**。記錄的全程時間為 **747 秒**；原文「約 10 分鐘」是依訓練吞吐估計的時間，不是全程計時。
- **未做無盡模式專門訓練的評估：** 公開策略在 **1,024 局**中達到**中位數 Ante 10、最高 Ante 11、單手最高 4,427,691 分**。100M 從零模型也到達 Ante 11，單手最高 **1,170,058 分**。
- **歷史金籌碼限制：** `v080_gold_stake_200M` 僅 **1 / 1,024 勝**，平均 Ante **3.468**。另外發布的 0.9 金籌碼模型與實際評估局數見上方表格。

先前的 **「40×」** 指 0.8 系統在 25M 步達 20.5%，對照 0.6 基準在 1B 步達 19.7%。其間同時更換引擎行為、巨集動作、獎勵與訓練設定，屬於**跨系統比較**，不能當作單一學習演算法提升 40 倍的因果證據；巨集也改變了一個環境步數涵蓋的操作。

**[引擎 0.8.0 發布與重現指南](docs/RELEASE_0.8.0.zh-TW.md)**（[English](docs/RELEASE_0.8.0.md)） · [原始評估](results/2026-12-14_v080_release.json) · [原始無盡模式結果](results/2026-12-14_endless_v080.json)

## 歷史成果：引擎 0.7.0 與 Stage-2/3（19.7% → 69.7%）

以下歷史實驗包含獎勵調整、引擎改動與後續微調。紅牌組／白籌碼的結果描述這些組合設定的表現，無法單獨歸因於某一項改動。每次評估的實際局數以 JSON 為準，0.7 多種子評估實際為每組 1,024 局。

1. **引擎 0.6.0 不改規則 Stage-2 終局微調（19.7% → 37.2%）**：使用 `configs/reward/terminal_focus.json`（移除商店／Reroll／賣牌 shaping 懲罰）、全新開局與 60 輪 critic warmup，再訓練 150M 步後達 **37.2%**（Colab L4 約 9 分鐘）。預設獎勵參考組為 25.0%，但採用 Ante ≥ 5 archive 重啟與 30 輪 warmup，差異不能只歸因於獎勵。見[完整設定紀錄](results/2026-12-13_stage2_v060.json)。
2. **引擎 0.7.0 Boss 合法智慧 `PLAY_BEST` + Amber Acorn 安全 Joker 自動排序（37.2% → 47.9% Zero-Shot）**：完全不重訓，同一組 0.6.0 權重零訓練直接多拿 **+10.7 個百分點**；見 [results/2026-12-13_v070_zeroshot.json](results/2026-12-13_v070_zeroshot.json)。
3. **較長視界的組合設定與 Stage-3 低 LR 精修（47.9% → 63.6% → 69.7%）**：`γ=0.995` 與 `γ=0.99` 設定在 200M 步分別為 61.2% 與 52.3%，相差 **8.9 個百分點**；但 critic warmup 同時為 80／40 輪，entropy 排程依據的總訓練長度也為 400M／200M，不能單獨歸因於 gamma。較長的訓練在 350M 達 **63.6%**，Stage-3 精修（`γ=0.997`、`LR=2e-5`）達 **69.7%**（`mean_ante 7.373`、`Ante≥2 98.2%`、`Ante≥3 96.0%`；**四組評估種子共 4,096 局，勝率 68.19%**，隨機取樣 **65.3%**）。見[訓練與評估紀錄](results/2026-12-13_v070_stage2_stage3.json)。

**69.7% 冠軍 AI 的實戰打法：** Ante 1 Small Blind 陣亡率降至 **0/1,024（0.0%）**；**79.0%** 牌局打進 Ante 8 Boss 且 **88.3%** 成功通關；Violet Vessel 致死率由 87.2% 暴跌至 **36.4%**、Verdant Leaf 由 43.2% 降至 **3.5%**。每局主動刷店 **15.0 次**，懂得先買過渡牌（Ice Cream、Chaos the Clown、Golden Joker）再賣掉換乘算收尾核心（**Ramen**、**Throwback**、**Card Sharp**），搭配 **Mercury（×1,409）** 對子流與 **The Hermit（×1,084）／Temperance（×956）** 經濟循環及 **Director's Cut（×308）** 換 Boss。

**[引擎 0.7.0 發布指南、重現指令、多種子驗證與冠軍行為報告](docs/RELEASE_0.7.0.zh-TW.md)**（[English](docs/RELEASE_0.7.0.md)） · 全部 97 個 Stage-2／0.7.0 檔案均已於 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) 完成 SHA-256 驗證封存。

## 歷史成果：引擎 0.6 發布

原始評估為紅牌組／白籌碼、評估種子 20261211，1,000 局中勝利 197 局；模型的訓練種子為 0。參見 [1B 學習曲線](results/2026-12-13_v060_silu_2x256_1B.json)及 [51 組實驗恢復紀錄](results/2026-12-13_colab_recovery.json)。兩個還原工具均實際驗證通過：續訓檔逐位元組一致，18 個 state-dict 張量完全一致。跨引擎比較僅為描述性比較，非單一變因實驗。

## 亮點

- **單一改動中進步最多的：** 告訴模型哪幾張牌組成最佳牌型（引擎 0.4），1 億步的平均 ante 從 1.73 到 3.98，第一個 Blind 就輸的比例從 34% 降到 2% 以下。
- **依任務選擇固定版本模型：** Hub 的 `latest_policy` 描述 **0.9.0** 白籌碼、金籌碼與無盡模式權重。歷史 **0.8.0** 白籌碼模型在其評估設定下為 **2,854 / 4,096 勝（69.68%）**。Hub 頂層 `weights`／`default_checkpoint` 仍保留舊 0.4 相容資產；載入目前模型請使用明確的版本路徑。

## 歷史行為：0.6 AI 的實際打法

197 場勝局中，對子（29.7%）與兩對（28.9%）占出牌次數的 58.6%（高牌由 0.4.0 的 43% 降至 11.9%），`PLAY_BEST` 占全部動作的 26.8%，勝局平均最終現金為 $161.64。1,000 局中冰淇淋共買入 235 次、售出 160 次；Ante 1 Small Blind 陣亡率降至 0.7%，最大高牆為 Violet Vessel（陣亡率 87.2%）。見[完整 0.6 AI 行為分析與第一場勝利戰報](docs/BEHAVIOR_V060_1B.zh-TW.md)（[English](docs/BEHAVIOR_V060_1B.md)）。

**[引擎 0.6.0 發布與重現指南：下載歷史 0.6 模型、重現其評估／訓練與查看全部 20 組篩選結果](docs/RELEASE_0.6.0.zh-TW.md)**（[English](docs/RELEASE_0.6.0.md)）。

## 歷史行為分析：引擎 0.4.0（10 億步）

1B 模型的 1,000 局（[docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md)，含一局逐 Ante 的勝利戰報；數據在 [results/2026-12-12_behavior_1B.json](results/2026-12-12_behavior_1B.json)）：

- 靠固定加 Mult / Chips 贏，不是靠牌型：贏的局裡 43% 打 High Card、39% 打 Pair。
- 最常買的 Joker：Banner、Abstract Joker、Blue Joker、Green Joker、Misprint、Swashbuckler、Raised Fist、Gros Michel、Ice Cream、Supernova。45 場勝利中有 31 場最後還拿著 Green Joker。
- 很會存錢：贏的局最後平均有 $150（利息上限是 $25）；隨錢變強的 Bootstraps、Bull 在勝局裡很常見。
- 星球牌只升打得最多的牌型（最常用 Mercury = Pair）；最常買的 Voucher 是 Hieroglyph。

## 快速開始

### 評估已發布的引擎 0.9.0 白籌碼策略

請使用新目錄，並準備 Rust、Python 3.10+ 與 PyTorch。以下固定正式發布的程式 commit，以及包含該 checkpoint 的不可變 Hub revision。`eval_compare.py` 使用完整 `.pt`，其中含網路架構與動作設定；不能直接把裸 `.safetensors` 路徑傳給此腳本。

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v090
cd joker-guide-v090
git checkout --detach 0eafbdb2d387eb078a17e4dda8a807b111d63b54
python -m pip install maturin huggingface_hub safetensors
python -m pip install -e ./python-env
cd rust-engine/py
maturin build --release --out ../../dist/wheels
cd ../..
python -m pip install --force-reinstall dist/wheels/joker_core-*.whl

python - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download
checkpoint = hf_hub_download(
    repo_id="Soane/joker-guide-checkpoints",
    filename="v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt",
    revision="b29cf66f246d995dae158726c34365e0677635ab",
    local_dir="checkpoints",
)
assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == "282e7bd5aa291cb74ecf639651a0fa0fffc1393dc264f934afebe8b6f883c09b"
PY

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt \
  --deck red --stake white --episodes 1000 --n-envs 100 \
  --seed 20261211 --deterministic
```

**評估設定：** 此例明確使用 100 個環境、總共 1,000 局。發布資料的一般模式每組實際為 1,000 局，但未保留每次歷史命令的環境數，因此範例明確指定這項選擇。固定 checkpoint 已保存 `smart_tarot` 與停用動作設定，`eval_compare.py` 會讀取並傳給環境。

此命令評估固定 benchmark 種子 `20261211` 的確定性策略，封存結果為 **686/1,000（68.6%）**；移除 `--deterministic` 可另做隨機策略評估（封存結果 **661/1,000**）。五組評估請分別使用 `1000001`、`20260707`、`7777777`、`9999999`、`20261211`，再合計實際勝局與完成局數。一條命令不會重現五組均值。每次新結果請保留引擎、checkpoint、環境數、裝置、種子及策略模式。金籌碼與無盡模式載入方式見 [0.9 發布指南](docs/RELEASE_0.9.0.zh-TW.md)。

### 訓練自訂策略（同行程引擎、PyTorch）

完成上方安裝後，以下是一般訓練範例。已發布 100M 實驗的完整設定請見 [0.8 重現指南](docs/RELEASE_0.8.0.zh-TW.md#6-訓練-100m-從零設定)。CUDA 相關旗標需要 CUDA GPU；使用 CPU 時需移除這些旗標。

```bash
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
mask = info["action_mask"]           # 78 個布林值（引擎 0.8–0.10）：19 種動作、23 個頭的遮罩串接；也可用 env.action_masks()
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
| [docs/RELEASE_0.10.0.zh-TW.md](docs/RELEASE_0.10.0.zh-TW.md) | 引擎 0.10：`--auto-forced`、1.0.1o 大師級合法微操、MSE vs HL-Gauss 消融、Plasma 五階段課程、40 桶無盡 AMS、嚴格 CRN 與架構稽核（[English](docs/RELEASE_0.10.0.md)） |
| [docs/RELEASE_0.9.0.zh-TW.md](docs/RELEASE_0.9.0.zh-TW.md) | 引擎 0.9：五組評估、依 checkpoint 區分的無盡紀錄、金籌碼、載入命令及異變測試限制（[English](docs/RELEASE_0.9.0.md)） |
| [docs/RELEASE_0.8.0.zh-TW.md](docs/RELEASE_0.8.0.zh-TW.md) | 引擎 0.8 發布指南、4,096 局評估 69.68%、從零訓練與無盡模式（[English](docs/RELEASE_0.8.0.md)） |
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
