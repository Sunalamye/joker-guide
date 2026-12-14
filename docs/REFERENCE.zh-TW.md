# 參考資料

[English](REFERENCE.md) · [README](../README.zh-TW.md)

**Engine 0.9.0** 技術參考：架構、觀測／動作介面、獎勵設定、訓練腳本與測試。下方較早版本的成績與速度屬於歷史紀錄。安裝見 [INSTALL.md](../INSTALL.md#繁體中文)，已發布模型設定見 [RELEASE_0.9.0.zh-TW.md](RELEASE_0.9.0.zh-TW.md)。

## 架構

遊戲在 Rust 引擎裡跑，訓練在 Python 端進行。兩邊有兩種接法：

| 路徑 | 引擎／獎勵執行位置 | Python 訓練 |
|---|---|---|
| `pyo3`（高速路徑） | `joker_core` 在同行程執行 Rust 環境與 Rust 獎勵，使用 rayon 並釋放 GIL | `fast_ppo.py`；可選 CUDA Graph、FP16、Inductor、雙緩衝與 zero-copy |
| `pyo3-pyreward` | 同行程 Rust 環境，Python 計算獎勵 | `fast_ppo.py`，供比較與診斷 |
| `grpc`（原始路徑） | 獨立 `joker_env` 伺服器；其回應 reward 為 0，由 Python 包裝器算獎勵 | `train_sb3.py`／`train.sh`，或 `fast_ppo --backend grpc` |

- **Rust 引擎**（`rust-engine/`）：遊戲規則、狀態、動作驗證、action mask。有兩種建置方式：`joker_env` gRPC 伺服器執行檔，以及在同一個行程內執行引擎的 Python 擴充模組 `joker_core`（`rust-engine/py/`，PyO3）。
- **獎勵**：`python-env/src/joker_env/reward.py`（gRPC 路徑使用）與 `rust-engine/src/reward.rs`（`joker_core` 使用）實作同一套獎勵；對拍測試會檢查隨附設定下兩者的輸出。終端獎勵值與各通道縮放來自共用的 JSON 設定（`configs/reward/*.json`）。
- **訓練**：`fast_ppo.py`（自寫的 PyTorch PPO，語義同 MaskablePPO，支援 CUDA Graph / FP16）或 `train_sb3.py`（Stable-Baselines3 MaskablePPO）。

## 各引擎版本的成績

### 目前發布版本：Engine 0.10.0

Engine 0.10.0（`v0100_release/`，零配置 `write_action_mask_bool`、`step_env_info_fast`、`--auto-forced`、1.0.1o 大師級合法微操、40 桶 AMS、PPG 凍結 `--hazard-coef`、鉗位 `--dynamic-loss-scale` + 硬性 `torch.isfinite` 存檔門禁、嚴格逐種子 CRN、核心 `cargo-mutants` 53/53 擊殺、437/437 Rust 與 50/50 Python 測試）記錄以下**嚴格 CRN 模擬器確定性評估**（[0.10 發布結果](../results/2026-12-14_v0100_release.json)、[0.10 Endless 結果](../results/2026-12-14_endless_v0100.json)、[RELEASE_0.10.0.zh-TW.md](RELEASE_0.10.0.zh-TW.md)）：

| `v0100_release/` 下的 checkpoint | 牌組／Stake | 評估組數 | 勝局／實際局數 | 合併勝率 | 合併平均 Ante |
|---|---|---:|---:|---:|---:|
| `v010_white_red_mse_100M/ckpt_100007936.pt` | Red / White | 5 | 3,427 / 5,000 | **68.54%**（`9999999` 單組新高 704/1,000） | 7.2782 |
| `v010_white_red_clean_100M/ckpt_100007936.pt` | Red / White | 5 | 3,248 / 5,000 | **64.96%** | 7.2898 |
| `v010_curr_plasma_s1_black_60M/ckpt_60030976.pt` | Plasma / Black | 1 | 142 / 1,000 | **14.20%** | 5.9850 |
| `v010_curr_plasma_s2_blue_60M/ckpt_60030976.pt` | Plasma / Blue | 1 | 150 / 1,000 | **15.00%** | 5.8220 |
| `v010_curr_plasma_s3_purple_80M_v2/ckpt_80019456.pt` | Plasma / Purple | 1 | 40 / 1,000 | **4.00%** | 5.2820 |
| `v010_curr_plasma_s4_gold_ams_120M/ckpt_120061952.pt` | Plasma / Gold | 1 | 7 / 1,000 | **0.70%** | 4.6040 |
| `v010_curr_plasma_s5_gold_term_100M/ckpt_100007936.pt` | Plasma / Gold | 5 | 35 / 5,000 | **0.70%** | 4.7400 |
| `v010_deepsets512_plasma_blue_30M/ckpt_30015488.pt` | Plasma / Blue | 1 | 47 / 1,000 | **4.70%** | 5.1710 |
| `v010_deepsets512_plasma_gold_60M/ckpt_60030976.pt` | Plasma / Gold | 1 | 0 / 1,000 | **0.00%** | 4.5480 |
| `v010_entity_attn_probe_5M/ckpt_5013504.pt` | Red / White（5M 從零） | 1 | 3 / 1,000 | **0.30%** | 4.7810 |

無盡模式 40 桶 AMS（每組 1,024 局，`seed=1000001`）：Red `v010_endless_red_ams_150M` @150M 達 **6 / 1,024 Ante ≥ 12（0.59%）**、單手最高 **9,378,281**；Plasma `v010_endless_plasma_ams_150M` @50M 達 **95 / 1,024 Ante ≥ 11（9.28%）**、單手最高 **5,499,025**；@100M 達 P95 **592,208**。

### Engine 0.9.0

Engine 0.9.0 已合併到 main，並發布 `v0.9.0`。[0.9 發布結果](../results/2026-12-14_v090_release.json) 記錄以下已選 checkpoint 的**模擬器確定性評估**：

| `v090_release/` 下的 checkpoint | 牌組／Stake | 評估組數 | 勝局／實際局數 | 合併勝率 | 合併平均 Ante |
|---|---|---:|---:|---:|---:|
| `v090_white_smart_tarot_200M/ckpt_150011904.pt` | Red / White | 5 | 3,438 / 5,000 | **68.76%** | 7.2996 |
| `v090_gold_terminal_200M/ckpt_200015872.pt` | Red / Gold | 5 | 41 / 5,000 | **0.82%** | 4.4528 |
| `v090_plasma_gold_terminal_100M/ckpt_100007936.pt` | Plasma / Gold | 5 | 43 / 5,000 | **0.86%** | 4.8396 |
| `v090_red_gold_scratch_200M/ckpt_150011904.pt` | Red / Gold | 4 | 4 / 4,000 | **0.10%** | 4.1450 |

前三列各有五組評估種子，每組 1,000 局：`1000001`、`20260707`、`7777777`、`9999999`、`20261211`；scratch 只有前四組。每列是同一個已訓練 checkpoint 的多組評估，不是五次或四次獨立訓練。Canonical `20261211` 已包含在五組合計中，不可把另外的 canonical 檔再加算一次。各列訓練歷程、種子與設定不同，不能單獨歸因於遷移學習。

**White 150M checkpoint** 的選模評估種子與 canonical 種子結果不同：

| 評估種子 | 確定性動作 | 隨機取樣 |
|---|---:|---:|
| `1000001` | 702 / 1,000 = **70.2%** | 688 / 1,000 = **68.8%** |
| `20261211`（canonical） | 686 / 1,000 = **68.6%** | 661 / 1,000 = **66.1%** |

隨機取樣評估不併入確定性合計；70.2% 不是 canonical 成績。見 [canonical 評估 JSON](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/canonical_20261211_evals.json)。Red Gold 200M 是發布的訓練終點 checkpoint：原始 `1000001` 曲線在 200M 為 4/1,000 勝、150M 為 7/1,000 勝；200M 的 canonical 結果是 8/1,000，五組合計是 41/5,000。因此發布資料的 `best_checkpoint` 標籤不能解讀成原始勝率曲線最高點。

**Endless 各 checkpoint 有不同的評估結果。** 下表每列實際 1,024 局；Ante 指到達，不代表已通過。來源：[0.9 Endless 結果](../results/2026-12-14_endless_v090.json)。

| Run／checkpoint 步數 | 牌組／Stake | Ante 中位數 | 最高 Ante | 到達 Ante ≥ 11 | 到達 Ante ≥ 12 | 最高單手分數 |
|---|---|---:|---:|---:|---:|---:|
| `v090_endless_red_250M` / 100,007,936 | Red / White | 10 | 12 | 152 / 1,024（14.84%） | 2 / 1,024 | **14,889,985** |
| `v090_endless_red_250M` / 250,019,840 | Red / White | 10 | 12 | **209 / 1,024（20.41%）** | 2 / 1,024 | 8,516,123 |
| `v090_endless_plasma_300M` / 250,019,840 | Plasma / White | 9 | 12 | 86 / 1,024（8.40%） | 1 / 1,024 | 2,030,625 |
| `v090_endless_plasma_300M` / 300,023,808 | Plasma / White | 9 | 11 | 92 / 1,024（8.98%） | 0 / 1,024 | 1,876,900 |

Red 100M 記錄最高單手分數，對應 `model_100M_peak_score.safetensors`；Red 250M 的發布 `model.safetensors` 則有該 run 記錄中最高的 Ante ≥ 11 到達率。Plasma 300M 終點沒有到達 Ante 12，250M checkpoint 才有；Plasma 記錄中的最高單手分數 5,026,564 則來自 50M。這些最高值必須分別對應各自 checkpoint。

所有數字來自 Rust 模擬器，尚未完成真實遊戲客戶端驗證。0.9 一般模式每組為 1,000 局；0.7／0.8 發布評估與上述 Endless 每組為 1,024 局。這些 0.9 JSON 未保存歷史執行命令的 `n_envs`；`eval_compare.py` 的程式預設 100 與 `eval_endless.py` 的預設 256，不能當成歷史命令的證明。分母使用回傳的 `episodes`，新評估另明確記錄環境數，詳見[評估規範](EVALUATION.md)。

### 較早版本

- **歷史發布版本 Engine 0.8.0：**`v080_release/v080_boss_arch6_200M/ckpt_200015872.pt` 在 4 組評估種子、每組 1,024 局的確定性評估中，取得 **2,854／4,096 勝（69.68%）**；最高單組為 **718／1,024（70.12%）**。這是同一個 checkpoint 的四組評估，不是四個獨立訓練種子。從零訓練的 `v080_scratch_macro_100M` 約 1 億步達 **47.9%**，該 run 記錄的總耗時為 **747 秒（12.45 分鐘）**。見[原始 0.8.0 結果](../results/2026-12-14_v080_release.json)與[發布指南](RELEASE_0.8.0.zh-TW.md)。
- 跨版本同時改變引擎輔助動作與訓練設定，成績差不能當作單獨 PPO 改進的控制實驗。0.7／0.8 發布紀錄的歷史 `--episodes 1000` 評估實際每組完成 **1,024 局**；這個分母不適用於上方 0.9 的一般模式結果。

- 訓練速度（引擎 0.3.1）：**Colab T4 上端到端每秒約 13 萬環境步**，約為同一台機器上 SB3 + gRPC 基準（每秒 731 步）的 178 倍。引擎 0.2 是 18.9 萬；0.3 變慢，是因為觀測與網路輸入寬了 2.5 倍，規則每步要做的事也更多（細節見下方）。
- **歷史引擎 0.7.0 冠軍模型**：`v070_s3_polish_200M`（SiLU 256×2，搭配 Boss 合法智慧 `PLAY_BEST`＋Amber Acorn 安全 Joker 自動排序、`terminal_focus.json` 與 `γ=0.995 → 0.997` Stage-2/3 精修）：JG-Eval v1 確定性評測達 **平均 ante 7.373、勝率 69.7%（95% CI 66.8–72.5%）、98.2% 到達 Ante 2、96.0% 到達 Ante 3**（4 組評估種子共 4,096 局、2,793 勝，勝率 **68.19%**；這不是 4 次獨立訓練；隨機取樣 **65.3%**；[results/2026-12-13_v070_stage2_stage3.json](../results/2026-12-13_v070_stage2_stage3.json)、[RELEASE_0.7.0.zh-TW.md](RELEASE_0.7.0.zh-TW.md)）。同為**不改規則的引擎 0.6.0** 上，Stage-2 終局微調（`s2_terminal_fresh`，150M 步，Colab L4 約 9 分鐘）亦達 **勝率 37.2%、平均 ante 6.571**（[results/2026-12-13_stage2_v060.json](../results/2026-12-13_stage2_v060.json)）。

  ![引擎 0.6.0 十億步至引擎 0.7.0 冠軍 Boss 陣亡率對比](figures/boss_hazard_v070_champion.png)

- 引擎 0.6.0 1B 基準：`v060_silu_2x256_1B`（SiLU 256×2、2048 環境、batch 4096、1 個 seed，Colab L4 約 62 分鐘、每秒約 27.4 萬步）：**平均 ante 6.069、勝率 19.7%（197/1,000，95% 信賴區間 17.35–22.28%），94.0% 到達 Ante 2、89.6% 到達 Ante 3**（[results/2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json)、[RELEASE_0.6.0.zh-TW.md](RELEASE_0.6.0.zh-TW.md)、[BEHAVIOR_V060_1B.zh-TW.md](BEHAVIOR_V060_1B.zh-TW.md)）。另一組三層 256×3 SiLU 的 1B 模型達到 **勝率 16.3%、平均 ante 5.720**（[results/2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json)）。

  ![引擎 0.6.0 十億步模型在各 Boss 的陣亡率](figures/boss_hazard_v060_1B.png)

- 歷史 1B 基準（引擎 0.4.0，512-512-256 tanh、2048 環境、batch 4096、1 個 seed，Colab L4 約 63 分鐘）：**平均 ante 5.01、勝率 5.8%（95% 信賴區間 4.5–7.4%），90% 的牌局到得了 Ante 2**（[results/2026-12-12_v040_big_1B.json](../results/2026-12-12_v040_big_1B.json)、[0.4.0 Boss 陣亡率圖](figures/boss_hazard_v040_1B.png)）。引擎 0.5 加上 Boss 對牌型的限制（The Eye、The Mouth、The Ox），死在 The Mouth 的比例從 50% 降到 36%（在 0.6.0 1B 進一步降至 25.3%），但 1 億步的平均 ante 沒有變（[results/2026-12-12_v050_boss_100M.json](../results/2026-12-12_v050_boss_100M.json)）。

- 學習效果，引擎 0.4.0（JG-Eval v1，Red Deck / White 難度，1 億步，預設設定，3 個 seed）：**平均 ante 3.96–3.99、勝率 0.9–1.0%，87% 的牌局到得了 Ante 2**（[results/2026-12-12_v040_hand_100M.json](../results/2026-12-12_v040_hand_100M.json)）。和 0.3.1 唯一的差別是每張手牌多 3 個輔助特徵（同點數張數、同花色張數、是否屬於最佳牌型）；死在第一個 Blind 的比例從 34% 降到 2% 以下，現在主要輸在 Ante 4 以後的 Boss Blind。在一張 T4 上訓練約 13 分鐘。
- 學習效果，引擎 0.3.1（同一規範）：平均 ante 1.63–1.81、勝率 0–0.1%；seed 0 有 32% 的牌局到得了 Ante 2、21% 到得了 Ante 3（[results/2026-12-12_v031_red_white_s0.json](../results/2026-12-12_v031_red_white_s0.json)）。34% 的牌局死在第一個 Small Blind：瓶頸是出牌選牌，不是商店。所有速度與消融實驗見 [docs/EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md)。引擎 0.2（稽核之前）的 run 是勝率 0.6–1.9%、平均 ante 1.5–1.85；兩者不可比較（0.3 的規則、觀測與動作都不同）。
- 遊戲引擎做過狀態機審查與規則修正（見[正確性與驗證](#正確性與驗證)）。標準 Red Deck／White Stake 基準見 [docs/EVALUATION.md](EVALUATION.md)；回報時須使用該筆結果的實際局數、動作取樣模式、評估種子與信賴區間。其他 Stake 與 Endless 屬於獨立實驗。每一次訓練的設定與評估都記錄在 [docs/RESEARCH_LOG.md](RESEARCH_LOG.md) 和 [results/index.csv](../results/index.csv)；引用方式見 [CITATION.cff](../CITATION.cff)。這些訓練的 checkpoint 與訓練 log 放在 Hugging Face Hub：[Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints)（附 `SHA256SUMS`）。

## 訓練速度

目前版本各 run 的參數與耗時見 [RELEASE_0.9.0.zh-TW.md](RELEASE_0.9.0.zh-TW.md) 及原始 run 紀錄。以下量測使用較早引擎與網路，只作歷史參考，不能推定每一個 0.9.0 設定都有同樣吞吐量。

### 引擎 0.3.1 與 0.2 比較（同一台機器，2026-12-12）

Colab T4 High-RAM（4 核 8 緒 Xeon 2.0 GHz），使用 [EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md) 記錄的該版高速路徑指令，每次跑 1,200 萬步（1 億步那次的平均是 12.7 萬）。

| 項目 | 引擎 0.2（`30ec4a5`） | 引擎 0.3.1 |
|---|---|---|
| fast_ppo 端到端（環境步/秒） | 181,299 | 128,000–132,000 |
| SB3 MaskablePPO，gRPC，64 環境 × 256 步 | 1,195 | 731 |
| fast_ppo 相對 SB3 | 152 倍 | 178 倍 |
| 只跑 Rust 環境（`scripts/env_throughput.py`，1024 環境、8 執行緒） | 117 萬 | 78 萬 |
| 每輪 16k 樣本：rollout / PPO 更新 | 36 / 54 ms | 42 / 82 ms |
| 網路輸入（encoder 輸出寬度） | 690 | 1,701 |
| 單核單步（`examples/step_profile`）：規則 / 完整觀測 | 0.83 / 1.03 µs | 2.17 / 8.24 µs |

0.3 變慢的原因：PPO 更新受 GPU 限制，時間跟著網路第一層變長，而第一層的輸入寬了 2.5 倍（商店、卡包裡的牌、消耗品現在都在觀測裡）；規則每步做的事變多（照遊戲順序的 f64 計分、每張 Joker 的效果、卡包是一個階段）；緊湊觀測從 232 個值變成 520 個。Rust 環境和 GPU 推論是重疊的，所以它不是瓶頸。試過並保留的：只在牌局結束時才配置最後的觀測（環境 +11%）。試過但沒保留的（端到端各跑 2 次，沒有差別或更慢）：把 policy 與 value MLP 的第一層合成一個 GEMM、`--epoch-graph`、rollout 後才算 value（−5%）。改網路的設定用 3 個 seed、以「達到同樣成績的訓練時間」比較：`--shared-trunk` 加 `--relevant-heads` 每步快 31%，但 1 億步時平均 ante 1.29，基準是 1.73；`--batch-size 4096` 快 14% 但學習沒有變好。所以預設不變（[docs/EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md)）。

### 引擎 0.2（歷史紀錄）

端到端 SPS（含 PPO 更新），Colab T4 專用機，4 核 8 緒 Xeon 2.0 GHz。所有設定的更新比例都與 SB3 基準相同：網路 `512-512-256`（Tanh）、`n_epochs=3`、`batch_size=2048`。

| 設定 | SPS | 相對 SB3 |
|---|---|---|
| SB3 MaskablePPO 基準（gRPC，64 環境） | 1,756 | 1× |
| fast_ppo + PyO3 + Rust 獎勵（1024 環境） | 52,325 | 29.8× |
| + CUDA Graph + FP16 | 88,494 | 50.4× |
| + CPU/GPU 雙緩衝 | 98,532 | 56.1× |
| + 緊湊觀測 + zero-copy（2048 環境 × 128 步） | 128,356 | 73.1× |
| 保留學習效率的設定（1024 環境 × 16 步 = 每輪 16k 樣本，與 SB3 相同）+ Inductor 融合更新 | 148,532 | 84.6× |
| + 更快的最佳牌型判定（剪枝 + 快取；環境 608k → 895k 步/秒） | 164,029 | 93.4× |
| + GAE 錄成 CUDA Graph、loss scale 還原併入梯度裁剪 | 169,332 | 96.4× |
| + Inductor 融合 rollout 推論（`--compile-policy`）+ Rust 直接寫出緊湊觀測（環境 122 萬步/秒） | **189,326** | **107.8×** |

引擎 0.2 的時間分佈（每輪 16k 樣本，約 86 ms）：PPO 更新 53 ms（GPU 運算瓶頸：24 個 minibatch × 約 2.05 ms kernel；GEMM 約 45%、fused Adam 約 10% 已達記憶體頻寬上限），rollout 32 ms（16 步 × 2 個半批次 GPU 推論，與 Rust 環境重疊）。rollout 與更新若要重疊，PPO 就會變成 off-policy，因此不做。

高速路徑做了什麼：Rust 引擎與 Rust 獎勵在同一個行程內執行（rayon、釋放 GIL）→ zero-copy pinned buffer 與無損的緊湊觀測（當時 232 維，引擎 0.3 為 520 維） → `fast_ppo.py`：所有動作頭（當時 17 個，引擎 0.3 為 23 個）融合成一個遮罩分佈、rollout 推論 / GAE / 更新都錄成 CUDA Graph、FP16 矩陣乘法、Inductor 融合 loss 與推論、CPU/GPU 雙緩衝 rollout。

### 學習效率對齊（歷史 Engine 0.2 實驗）

加速不能讓「每個環境步的學習量」比 SB3 設定差。評估：`scripts/eval_compare.py`，固定 seed 1,000 局、每個環境恰好 10 局（舊版取「最先結束的 1,000 局」，會偏向短的輸局；舊數字不再使用）。同一個 seed 重跑也會差到 ±0.5 回報（GPU 訓練不是逐位元決定性的），所以用多個 seed 比較：

| 平均回報（1,000 局） | SB3 幾何：64 環境 × 256 步，FP32 | 高速設定：1024 × 16，FP16 + 全部最佳化¹ | 差距（95% 信賴區間） |
|---|---|---|---|
| 1M 步 | −0.329（6 seeds，sd 0.19） | −0.464（8 seeds，sd 0.13） | −0.135 [−0.31, +0.04]，p = 0.18 |
| 3M 步 | +0.304（9 seeds，sd 0.32） | **+0.378**（8 seeds，sd 0.20） | +0.075 [−0.18, +0.33]，p = 0.57 |

¹ 8 個 seed 中有 2 個沒開兩個 Inductor 旗標（`--compile-update`、`--compile-policy`），兩者只改變浮點捨入。SB3 本身（1 seed，1M 步）：−0.188。SB3 幾何的 fast_ppo 也在動作分佈、encoder 與獎勵正規化層級和 SB3 對拍過（`test_fast_ppo_parity.py`）。rollout 過大（1024 × 128 = 每輪 131k 樣本）每步確實學得較慢，因此該歷史比較維持與 SB3 相同的每輪 16k 樣本；目前已發布模型有各自設定。

## 正確性與驗證

- **與真實遊戲的一致性**（[docs/AUDIT_FULL.md](AUDIT_FULL.md)）：引擎 0.3.0 已對照 Balatro 1.0.1o 的遊戲程式逐項稽核（牌組、難度、Blind、全部 28 個 Boss、牌、牌型、計分、全部 150 張 Joker、消耗品、商店、Voucher、卡包、Tag、機率、狀態機、觀測），共 393 項、沒有未修的（0.3.1 另修了一個檢查 README 時發現的獎勵錯誤：免費的商店 Joker 與卡包被當成買失敗）；計分用遊戲自己的程式（`scripts/oracle`）產生的 golden 結果對拍。舊引擎版本的結果不可比較。
- **狀態機審查**（`docs/STATE_MACHINE_AUDIT.md`）：HSM-9..17 —— Ante 開始即揭示 Boss、可觀測容量上限、死鎖偵測、SELECT 鎖定（不再無限 SELECT）、MAX_STEPS（1,500）視為時間截斷、商店 shaping 改為一次性結算、resume 時保存 VecNormalize / entropy 排程。HSM-18..24（引擎 0.3）—— 消耗品容量一變就同步、回合結束時手牌離手、消耗品格改成單一型別、卡包步驟共用一般的步尾、卡包裡可以重選、遮罩的類型位元與參數頭一致、用掉消耗品改看回傳值。
- **遊戲規則修正**：Five of a Kind / Flush House / Flush Five 原本無法達成；The Serpent 讓手牌超過上限；不合法的 USE_CONSUMABLE 會清除選牌；SELECT/DISCARD 牌型口徑不一致，棄一張爛牌就能拿正獎勵。
- **異變測試**（[docs/MUTATION_TESTING.md](MUTATION_TESTING.md)）：紀錄分別列出各輪測試的檔案／運算子範圍、補上的回歸測試與等價異變分類，包含 0.9 的 `service/v09_tests.rs` 針對性測試。擊殺率只適用於該輪已記錄的範圍，不能推廣成整個引擎的正確性保證；階段轉移與隱藏狀態生命週期檢查見 `state_machine_audit.rs`。
- **驗證**：22 個引擎不變式（I1–I22，涵蓋所有牌組/難度的隨機對局）、Kani 形式證明 K1–K5、歷史 bug 性質測試（Rust B1–B12、Python P1–P10 同時驗證 Python 與 Rust 獎勵）、對拍測試（gRPC↔PyO3、Python↔Rust 獎勵在測試涵蓋設定下的輸出比較、SB3↔fast_ppo 分佈/編碼器/正規化、CUDA Graph↔eager、緊湊↔完整觀測無損）。
- 計分引擎零配置（位元遮罩牌型判定）。歷史紀錄：引擎 0.2 的 Rust 單步從 22.2 µs 降到 1.59 µs（最佳牌型判定 2.9 µs → 0.33 µs）。引擎 0.3.1 在 Colab T4 High-RAM 上單核每步：規則 2.17 µs、完整觀測 8.24 µs，最佳牌型判定 0.58 µs（`examples/step_profile`、`examples/hand_bench`）。

## 環境

### 觀測向量（Engine 0.9.0：完整 4,343 維／緊湊 608 維）

版面只在 `rust-engine/src/game/obs_schema.rs` 定義一次（163 個欄位，每個是 dense 或 id）。Python 讀產生出來的 `python-env/src/joker_env/obs_schema.py`（CI 檢查），由 `joker_env.encoder.SchemaEncoder` 編碼：Joker、消耗品、Voucher 的 id 查共用 embedding，小詞彙展開成 one-hot。

| 組 | 形狀 | 說明 |
|----|------|------|
| 標量 | 34 | 分數進度、Ante、階段、出牌 / 棄牌、錢、牌型等級、Reroll 價、卡包還能選幾張、能否重抽 Boss… |
| 選牌 | 12 | 已選的手牌 |
| 手牌 | 12 × 26 | 點數、花色、強化、封印、版本、面朝下、debuff、forced；引擎 0.4 另加 3 個輔助特徵：同點數張數 / 4、同花色張數 / 5（照同花判定）、是否為看得到的牌中最佳牌型的計分牌（面朝下與 Stone 是 0） |
| 牌型、牌組 | 12、52 | 選中的牌的牌型、剩餘的牌 |
| Boss 牌型限制 | 12、12 | 引擎 0.5：現在打出各牌型會不會被 Boss 擋掉（The Eye：打過的；The Mouth：第一手以外的），以及 The Ox 的目標牌型 |
| 戰力 | 4 | 引擎 0.6：log10(這個或上一個 Blind 的最高單手分數 / 下一關目標) / 3、同樣對這個 Ante 的 Boss 目標（都夾在 ±1）、log10(最高分 + 1) / 10、是否已經出過牌 |
| Joker | 8 × 163 | id（150）＋ 面朝下、debuff、Eternal、Perishable、Rental、Negative、Foil、Holo、Polychrome；引擎 0.6 加上成長型 Joker 目前累積的數值：chips / 100、mult / 20、log2(x_mult) / 2、計數器 / 25（夾在 ±4） |
| 商店 | 4 × 233 | 每格是 Joker、消耗品或撲克牌，含旗標與價格 |
| Boss、牌組、難度、Voucher | 28、15、8、32 | |
| 商店 Voucher | 3 × 33 | Voucher 與價格 |
| 消耗品 | 4 × 54 | id、Negative、售價 |
| Tag、提供的 Tag | 24、2 × 24 | 持有的 Tag、這個 Ante 的 Small / Big Blind 提供的 Tag |
| 商店卡包、打開的卡包 | 2 × 9、9 + 5 × 232 | 卡包種類 / 大小 / 價格，以及正在打開的卡包裡的牌 |

緊湊版（`--compact-obs`，僅快速路徑）把每個 id 欄位存成一個整數（0 = 空）；605 個值補齊至 608 維，可還原相同的完整特徵，並有對拍測試核對此表示法。

### 動作

`MultiDiscrete` 有 **23 個動作頭**（動作類型、12 個選牌位元、Blind、商店格、賣 Joker、Reroll、Skip、用消耗品、Voucher 格、卡包格、卡包裡的牌、賣消耗品）。Engine 0.8.0／0.9.0 有 **19 種動作類型、78 維 action mask**；0.6／0.7 為 18 種類型與 77 維遮罩。目前各頭大小為 `[19] + [2] * 12 + [3, 4, 8, 1, 1, 4, 3, 2, 5, 4]`，由 [`obs_layout.py`](../python-env/src/joker_env/obs_layout.py) 依引擎 schema 推導：

| ID | 動作 | ID | 動作 |
|----|------|----|------|
| 0 | SELECT | 9 | SKIP_BLIND |
| 1 | PLAY | 10 | USE_CONSUMABLE |
| 2 | DISCARD | 11 | BUY_VOUCHER |
| 3 | SELECT_BLIND | 12 | BUY_PACK（買了就打開） |
| 4 | CASH_OUT | 13 | PICK_PACK_CARD |
| 5 | BUY_JOKER（任何商店格） | 14 | SKIP_PACK |
| 6 | NEXT_ROUND | 15 | REROLL_BOSS |
| 7 | REROLL | 16 | SELL_CONSUMABLE |
| 8 | SELL_JOKER | 17 | PLAY_BEST（引擎 0.6：最佳牌型出牌；0.7+：Boss 合法、感知 Joker／牌型等級＋Amber Acorn 安全自動排序） |
| | | 18 | DISCARD_BEST（引擎 0.8：保留 Steel／Gold／藍封／對子／同花聽牌，優先棄紫封與低雜牌） |

PLAY 和 DISCARD 作用在先用 SELECT 選好的牌上；兩個巨集各自一步完成選牌與動作，`EnvInfo.last_action_type` 分別回報為 PLAY／DISCARD。其引擎端啟發式也是被評估系統的一部分。

0.9 新增選用的消耗品自動選牌：`fast_ppo --smart-tarot` 或 `joker_core.BatchEnv(..., smart_tarot=True)`，預設皆關閉。Blind 中沒有手動選牌時，需指定手牌目標的 Tarot／Spectral 可由引擎啟發式選牌；手動選牌優先，自動選牌在使用後清除。它改變動作語義，不新增 action type。實作見 [`play_best.rs`](../rust-engine/src/service/play_best.rs) 的 `prepare_smart_consumable_selection` 與 [`step.rs`](../rust-engine/src/service/step.rs) 的 `use_consumable_inner`。

一般模式完成 Ante 8 後結束；改變 Ante 的 Voucher 會影響進度。0.9 支援 `fast_ppo --backend pyo3 --endless` 或 `joker_core.BatchEnv(..., endless=True)` 訓練 Endless。引擎的 Endless 通關條件是完成 Ante 38 Boss；這是實作的終止邊界，與已發布模型實測最高到達 Ante 12 不同。引擎的步數上限為一般模式 1,500、Endless 6,000，見 [`state.rs`](../rust-engine/src/service/state.rs) 與 [`step.rs`](../rust-engine/src/service/step.rs)。

PyO3 訓練包裝器的 `step_one` 目前仍把步數 ≥1,500 的已結束敗局分類為 truncated，即使 Endless 引擎上限為 6,000；此時會移除終局失敗獎勵，並提供終止觀測供價值 bootstrap。分析長 Endless 局時須核對 [`rust-engine/py/src/lib.rs`](../rust-engine/py/src/lib.rs)，引擎上限與包裝器的截斷分類是不同條件。

### 遊戲內容

Balatro 1.0.1o 的 150 張 Joker、28 個 Boss Blind、15 種牌組、8 種難度、32 張 Voucher、24 種 Tag、全部塔羅 / 星球 / 幻靈牌與卡包。

## 獎勵系統與正規化

同一套獎勵邏輯實作在 [`python-env/src/joker_env/reward.py`](../python-env/src/joker_env/reward.py) 與 [`rust-engine/src/reward.rs`](../rust-engine/src/reward.rs)。修改邏輯需同步兩邊、重建 PyO3，並執行 reward 對拍。只改終局值或通道縮放則可改共用 JSON。`v10.1` 等獎勵設計版本與 Engine `0.9.0` 是不同版本序列。

### 獎勵設定（`configs/reward/`）

| 檔案 | 行為 |
|---|---|
| [`default.json`](../configs/reward/default.json) | `RewardConfig` 預設：勝利 +5、失敗 −2 + 1.5 × ante/8、標準 shaping 通道全開 |
| [`terminal_focus.json`](../configs/reward/terminal_focus.json) | 勝利 +10、失敗 −1；Blind／Ante 通道為 0.1，其他 shaping 關閉；歷史 Stage-2/3、0.8 微調與 0.9 White／Gold terminal 訓練使用 |
| [`endless_climb.json`](../configs/reward/endless_climb.json) | 0.9 Endless 獎勵：勝利 +20、失敗 −1；Blind／Ante 通道縮放 0.3／2.0，其餘 shaping 關閉。遊戲模式須另外啟用。 |
| [`gold_climb.json`](../configs/reward/gold_climb.json) | 0.9 Gold climb 獎勵：勝利 +15、失敗 −1；Blind／Ante 通道縮放 0.4／0.8，其餘 shaping 關閉。牌組與 Stake 須另外指定。 |
| [`pure_win.json`](../configs/reward/pure_win.json) | 勝利 +5，失敗與所有 shaping 為 0；實驗設定 |
| [`e4_cap2.json`](../configs/reward/e4_cap2.json) | 勝利 +2，保留其餘預設 shaping |
| [`minimal.json`](../configs/reward/minimal.json) | 勝利 +2；只保留終局、Blind 過關與 Ante 進度，其他 shaping 關閉 |
| [`shop_fix.json`](../configs/reward/shop_fix.json) | 預設 shaping 加上 0.6 引入的商店修正 |
| [`pbrs.json`](../configs/reward/pbrs.json) | 終局加上位勢差、關閉手寫 shaping；須讓 shaping 折扣與終止／截斷約定符合學習目標，才能援用策略不變性條件 |

支援的欄位是 `win_reward`、`lose_base`、`lose_progress`、`shop_fix`、`potential`、`potential_gamma`，以及 `scale` 底下的 `blind_clear`、`play`、`discard`、`shop`、`skip_blind`、`consumable`、`cash_out`、`ante_progress`、`joker_shortage`、`idle_penalty`、`boss_tiebreak`。未知欄位會報錯。`fast_ppo` 用 `--reward-config`；gRPC／SB3 包裝器讀 `JOKER_REWARD_CONFIG` 指向的檔案。

單步 reward 範圍取決於設定與狀態，請查 `RewardCalculator`，不要把歷史預設 shaping 表套用到 terminal-focus 模型。預設 shaping 涵蓋牌型／棄牌品質、買賣、Reroll、Skip、結算與進度；整局累加的 shaping 可能高於終局獎勵。

### RewardNormalizer 與價值頭

`fast_ppo.py::RewardNormalizer` 預設用 Welford 追蹤**折扣回報**的統計量，再以其標準差縮放單步 reward 並裁切（預設 ±10）；不減去均值，也不保證標準常態。`--reward-norm quantile` 選用另一種尺度估計。`--value-mode` 可選 `mse`、`huber`、`symlog`、`hlgauss`、`popart`；選擇價值頭不會自動關閉 reward normalization。原始 SB3 訓練器使用自己的 `VecNormalize` 路徑。

## 訓練腳本

### `fast_ppo.py`

完整選項見 `python -m joker_env.fast_ppo --help`。下表為 **CLI 程式預設值**，不是已發布冠軍模型的配方；重現時應使用發布結果與 checkpoint 的參數。

| 選項 | 預設 | 說明 |
|------|------|------|
| `--backend` | `auto` | `pyo3`（同行程引擎 + Rust 獎勵）、`pyo3-pyreward`（同行程引擎 + Python 獎勵）、`grpc`；`auto` 在有安裝 `joker_core` 時選 `pyo3` |
| `--n-envs` / `--n-steps` | 128 / 256 | 環境數／rollout 長度；已發布實驗會覆寫 |
| `--batch-size` / `--n-epochs` | 4096 / 3 | Minibatch 大小／PPO 更新 epoch 數 |
| `--net-arch` | 512 512 256 | MLP 隱藏層 |
| `--shared-trunk` | 關 | policy 與 value 共用 MLP；效果依實驗而異 |
| `--gamma` / `--gae-lambda` | 0.99 / 0.95 | |
| `--ent-coef` → `--ent-final` | 0.06 → 0.025 | 依絕對訓練進度計算的 cosine entropy 排程 |
| `--target-kl` / `--clip-range-vf` | 0.02 / 0.2 | |
| `--cuda-graph`、`--amp`、`--compile-update`、`--compile-policy`、`--double-buffer`、`--compact-obs`、`--zero-copy` | 關 | 上方速度表用到的加速選項（緊湊觀測與 zero-copy 需要 `pyo3`） |
| `--epoch-graph`、`--dynamic-loss-scale` | 關 | 選用：整個 epoch（含 optimizer step）錄成一個 CUDA Graph（需 `--cuda-graph`）；FP16 的 GradScaler 式動態 loss scale（0.10.0 鉗位於 `[1.0, 2^24]`） |
| `--auto-forced` / `--hazard-coef` | 關／0.0 | 引擎 0.10.0：自動推進單一合法動作（`CASH_OUT`、不可跳過 Boss 的 `SELECT_BLIND`）；PPG 凍結編碼器之 8-Ante 右設限存活風險輔助頭 |
| `--save-per-ep` / `--compare-to` | — | `eval_compare.py`（0.10.0）：儲存／讀取逐局嚴格對齊種子紀錄，計算 Paired Bootstrap 95% CI 與精確雙尾 McNemar 檢定 |
| `--timing` | 關 | 每輪耗時細項 |
| `--deck` / `--stake` | red / white | 起始牌組與難度名稱（`red`、`blue` 等 / `white` 到 `gold`）；會存進 checkpoint；需要 `pyo3` |
| `--endless` / `--smart-tarot` | 關／關 | 0.9 Endless 模式／消耗品手牌目標自動選牌；使用 `pyo3` 後端 |
| `--reward-config` | 無 | 獎勵設定 JSON |
| `--eval CKPT` | — | 評估模式（`--episodes`，預設 300）；回報應採實際完成局數 |
| `--activation` / `--value-mode` / `--reward-norm` | tanh / mse / welford | 網路活化函數、價值頭／損失、獎勵尺度估計 |
| `--learning-rate` / `--lr-schedule` | 3e-4 / constant | 可選 cosine；`--lr-final` 預設為起始學習率的 10% |
| `--relevant-heads` / `--disable-action-types` | 關／空 | 只計相關動作頭 likelihood；明確限制的動作種類會保存到 checkpoint |
| `--init-weights` / `--critic-warmup-iters` | 無／0 | 只載入權重；分離 value trunk 時可選 critic-only warmup |
| `--start-mode` | fresh | archive／PLR／reuse 起始方式屬實驗設定，須記錄在結果中 |

`--resume` 在版面相容檢查後恢復模型、optimizer、reward normalizer 與步數。`--init-weights` 建立新的最佳化流程；其 0.6／0.7 → 0.8／0.9 分支在其他網路設定匹配時把 action head 由 77 擴為 78。若 `--out` 已有 `ckpt_latest.pt`，會優先接續該檔；新實驗請使用新的輸出目錄。

0.8 與 0.9 版面相同，但載入時仍需匹配網路參數與 checkpoint metadata；版面相容不保證引擎行為或評估成績相同。訓練依當次 CLI 建立環境，恢復權重／optimizer 不會自動還原所有環境旗標。

`make_env` 只在 `pyo3`／`RustBatchEnv` 路徑傳遞 `endless` 與 `smart_tarot`；`pyo3-pyreward`、gRPC，以及 `core_env.BalatroEnv` Gymnasium 建構子不提供相同功能組合。`fast_ppo --eval` 使用 CLI 或 checkpoint 儲存的 Endless／smart tarot 旗標。發布成績的一般模式評估使用 `eval_compare.py`（會還原 smart tarot／action restrictions），Endless 到達率與分數則使用明確開啟 Endless 的 [`eval_endless.py`](../scripts/eval_endless.py)。

### `train.sh`（原始 gRPC + SB3 路徑）

```bash
./train.sh 4 --timesteps 1000000              # 4 個環境
./train.sh 120 --timesteps 10000000           # 120 個環境
./train.sh 4 --timesteps 1000000 --checkpoint 10   # 存 10 個 checkpoint（預設 5 個）
./train.sh 4 --timesteps 1000000 --no-tensorboard --no-checkpoint
```

第一個參數是環境數。腳本會在 port 50051 啟動一個 Rust 引擎（所有環境透過 gRPC session 共用）、在 http://localhost:6006 啟動 TensorBoard，然後執行**一個** `train_sb3` 行程，參數為 `--batch-env --net-arch 512 512 256 --batch-size 512 --n-steps 512 --n-epochs 3`；其他參數會原樣傳入並覆蓋這些值。`--checkpoint N` 設定的是 checkpoint 的*個數*（預設 5，平均分佈並對齊 rollout），不是路徑。記錄與 checkpoint 存在 `python-env/logs/run_YYYYMMDD_HHMMSS/`（`model*`）。Ctrl+C 會停止所有行程。`--profile-every`、`--py-profile-every`、`--grpc-profile-every` 可開啟效能分析。

### `train_sb3.py`（原始路徑，手動）

```bash
cargo run --release --manifest-path rust-engine/Cargo.toml  # 終端 1：伺服器
# 終端 2，從專案根目錄執行：
PYTHONPATH=python-env/src python -m joker_env.train_sb3 --n-envs 8 --batch-env \
  --timesteps 100000 --checkpoint python-env/models/ppo --tensorboard-log python-env/logs/ppo
```

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--timesteps` | 50000 | 總訓練步數 |
| `--checkpoint` | — | 模型儲存路徑 |
| `--resume` | — | 從 checkpoint 接續 |
| `--save-interval` | 25000 | Checkpoint 間隔 |
| `--n-envs` | 1 | 並行環境數 |
| `--batch-env` | 關 | 使用 `JokerBatchVecEnv`（每步一次批次 gRPC 呼叫） |
| `--n-steps` | 512 | 每個環境的 rollout 長度 |
| `--batch-size` | 256 | Minibatch 大小 |
| `--learning-rate` | 3e-4 | 學習率 |
| `--ent-coef` | 0.06 | 熵係數 |
| `--gamma` | 0.95 | 折扣因子 |
| `--gae-lambda` | 0.92 | GAE lambda |
| `--n-epochs` | 3 | 每次 rollout 的 PPO epoch 數 |
| `--clip-range-vf` | 0.2 | 價值函數裁剪範圍 |
| `--target-kl` | 0.02 | KL 提前停止閾值 |
| `--net-arch` | 128 128 | MLP 隱藏層 |
| `--seed` | — | 隨機種子 |

完整列表：`python -m joker_env.train_sb3 --help`。每次存 checkpoint 也會記錄到 `python-env/experiments/checkpoints.jsonl`；`python scripts/checkpoint_report.py --tail 10` 可列出摘要。

## 專案結構

```
joker-guide/
├── rust-engine/
│   ├── src/
│   │   ├── main.rs              # gRPC 伺服器（joker_env 執行檔）
│   │   ├── reward.rs            # reward.py 的 Rust 版（joker_core 使用）
│   │   ├── game/                # 規則：卡牌、牌型、Joker、Blind、商店、卡包、obs_schema.rs 等
│   │   └── service/             # 狀態、step、觀測（完整 + 緊湊）、action mask、info、
│   │                            #   不變式 / 回歸 / 整合測試
│   ├── py/                      # joker_core：PyO3 擴充模組（同行程批次引擎）
│   ├── golden/                  # golden 結果：牌型、計分（由遊戲程式產生）、獎勵
│   └── examples/                # step_profile、hand_bench、rng_cost 微基準；joker_table_dump、shop_pool_audit
├── python-env/
│   ├── src/joker_env/
│   │   ├── fast_ppo.py          # 高速 PPO 訓練器（PyO3 / gRPC 後端、CUDA Graph、FP16）
│   │   ├── reward.py            # 獎勵（v10.1）+ RewardConfig
│   │   ├── core_env.py          # 同行程引擎的 Gymnasium 環境（JokerGuide/Balatro-v0）
│   │   ├── env.py               # Gymnasium 包裝（gRPC）
│   │   ├── obs_schema.py        # 觀測版面，由 Rust 產生（scripts/gen_obs_schema.py）
│   │   ├── obs_layout.py        # 由它推出偏移、Dict 分組、動作頭
│   │   ├── encoder.py           # SchemaEncoder（完整與緊湊觀測）
│   │   ├── batch_vec_env.py     # 給 SB3 用的批次 gRPC VecEnv
│   │   ├── client.py            # gRPC 客戶端
│   │   ├── train_sb3.py         # SB3 MaskablePPO 訓練
│   │   ├── callbacks.py         # SB3 callbacks（指標、entropy 排程）
│   │   └── proto/               # 生成的 gRPC 程式碼
│   └── tests/                   # 獎勵、Rust 獎勵對拍、回歸性質、狀態機、fast_ppo 對拍等
├── configs/reward/              # Rust 與 Python 共用的獎勵設定
├── proto/joker_guide.proto      # gRPC 協定
├── scripts/                     # 安裝、proto 生成、eval_compare、evaluate、基準測試、對拍檢查、效能分析
├── notebooks/                   # Colab notebook（+ 生成腳本）
├── docs/                        # EVALUATION（評估規範）、AUDIT_FULL（對照遊戲 1.0.1o 的規則稽核）、STATE_MACHINE_AUDIT、
│                                #   MUTATION_TESTING、EXPERIMENTS_2026-12（速度與消融實驗）、FIDELITY_AUDIT、history/
├── results/                     # 每個訓練完成的 run 一份小的 JSON 摘要
├── data/                        # 遊戲參考資料（JSON）
└── train.sh                     # gRPC + SB3 訓練啟動腳本
```

## 測試

```bash
# Rust 測試（單元測試、稽核 A-O 區、不變式 I1-I22、性質測試 B1-B12、狀態機轉移表、
# 觀測規格、獎勵 golden、緊湊觀測、牌型判定 oracle）
cargo test --release --lib --manifest-path rust-engine/Cargo.toml
# 3,000 局不變式搜尋（若有反例會印出）
HUNT_GAMES=3000 cargo test --release --lib --manifest-path rust-engine/Cargo.toml invariant_hunt -- --ignored --nocapture
# Kani 證明 K1-K5（需 `cargo install kani-verifier && cargo kani setup`）
(cd rust-engine && cargo kani --lib)

# Python 測試（獎勵、P1-P10 同時驗證 Python 與 Rust 獎勵、對拍測試、Gymnasium 環境、牌組/難度選項）
# 需要已安裝 joker_core；其中 4 個 gRPC<->PyO3 對拍測試另需伺服器執行檔（cargo build --release）
PYTHONPATH=python-env/src pytest python-env/tests/
```

main 的 push 與 PR 會自動跑這兩組測試（`.github/workflows/ci.yml`）；推送 `v*` 版本標籤時會為 Linux、macOS、Windows 建置 `joker_core` wheel（`.github/workflows/wheels.yml`）。

只能在 GPU 上跑的檢查放在 `scripts/`：`gpu_graph_parity.py`（CUDA Graph vs eager）、`epoch_graph_compiled_parity.py`，以及基準測試 `env_throughput.py`、`gpu_microbench.py`、`update_profile.py`。

## 重新生成 Proto

修改 `proto/joker_guide.proto` 後（Rust 與 Python 兩端要一起更新）：

```bash
./scripts/gen_proto.sh
```
