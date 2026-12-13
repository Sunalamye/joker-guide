# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English Version](README.md)

> **非官方粉絲專案。** 與 LocalThunk、Playstack 無關，也未經其認可。Balatro 是他們的遊戲；本 repo 為研究目的重新實作遊戲規則，不含任何遊戲程式碼或素材。請支持正版。

**快速、規則經過稽核的 Balatro 強化學習基座。** 遊戲規則在 Rust 引擎裡執行，PPO 在同一個行程裡對它訓練，Colab L4 上最快每秒約 **28.1 萬步**。引擎 0.6.0、0.7.0 與 0.8.0 全部 checkpoint、單檔 `safetensors` 權重、篩選／消融模型、無盡模式評測與訓練 log 均已上傳並於 Hub 完成 SHA-256 驗證。

![Joker Guide RL v0.8.0：69.65% 四種子新高 · 100M 從零 47.9% · 無盡單手 443 萬分](docs/figures/progress_v080_hero.svg)

[跨引擎進展（0.3.1 → 0.8.0）](docs/figures/progress_all_engines.png) · [40× 從零速成對比](docs/figures/v080_speedrun_vs_1B.png) · [無盡模式（Ante 11 / 443 萬分）](docs/figures/v080_endless_mode.png) · [Boss 致死率劇降](docs/figures/boss_hazard_v070_champion.png)

| 最強 AI | 速度與樣本效率 | 正確性 | 可重現 |
|---|---|---|---|
| 引擎 0.8.0 **四種子 4,000 局均勝率 69.65%**（單組最高 **70.1%**、隨機 **67.0%**）；**無盡模式中位數 Ante 10／最高 Ante 11／單手 443 萬分**（0 無盡訓練！） | **40× 從零速成**：25M 步（2.5 分鐘）達 **20.5%**、100M（10 分鐘）達 **47.9%**；L4 端到端 **272k FPS** | 對照遊戲 1.0.1o 稽核 **393** 項規則；150 張 Joker 全實作；**414/414** Rust 測試 | 固定評估規範（[JG-Eval v1](docs/EVALUATION.md)）、4 種子 4,000 局驗證、[研究紀錄](docs/RESEARCH_LOG.md)、**367** 檔 SHA-256 封存於 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) |

馬上試試：點 **Open in Colab** 徽章會在 Colab GPU 上編譯引擎並開始訓練；[Hugging Face 頁面](https://huggingface.co/Soane/joker-guide-checkpoints)有幾行就能載入最強 AI 的範例。

Balatro 強化學習專案。遊戲在 Rust 引擎裡跑，訓練在 Python 端進行。兩邊可以在同一個行程裡接（PyO3 擴充 `joker_core`，`fast_ppo.py` 用的）或透過 gRPC 接（Stable-Baselines3）；見 [docs/REFERENCE.zh-TW.md](docs/REFERENCE.zh-TW.md#架構)。

規則照遊戲 1.0.1o 的程式重新實作並逐項稽核；每次訓練（包括失敗的）都記錄了指令、commit、硬體、雜湊與固定的評估（JG-Eval v1）。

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
- **哪個引擎：** 目前最強的公開模型使用引擎 0.7.0（**勝率 69.7%**、4 種子均勝率 68.19%；`v070_stage2_stage3/v070_s3_polish_200M/model.safetensors`），承接自引擎 0.6.0 1B 基準（`v060_silu_2x256_1B/`）與 0.6.0 Stage-2 微調（`v060_stage2/`）。全部 checkpoint、單檔 `safetensors` 權重、訓練 log 與診斷均已上傳至 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) 並通過 SHA-256 驗證；Hub 根目錄 `config.json` 仍維持 0.4.0 預設相容性，並以 `latest_policy` 指向 **0.7.0**。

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
mask = info["action_mask"]           # 77 個布林值（引擎 0.6）：23 個動作頭的遮罩串接；也可用 env.action_masks()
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
