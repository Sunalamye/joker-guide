# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English Version](README.md)

> **非官方粉絲專案。** 與 LocalThunk、Playstack 無關，也未經其認可。Balatro 是他們的遊戲；本 repo 為研究目的重新實作遊戲規則，不含任何遊戲程式碼或素材。請支持正版。

**快速、規則經過稽核的 Balatro 強化學習基座。** 遊戲規則在 Rust 引擎裡執行，PPO 在同一個行程裡對它訓練，最快每秒 26.5 萬步。每一次訓練、每個 checkpoint 和 log 都公開。

![各引擎版本隨訓練步數的平均 ante 與勝率](docs/figures/progress_mean_ante_win_rate.png)

| 最強 AI | 速度 | 正確性 | 可重現 |
|---|---|---|---|
| 10 億步後 **勝率 5.8%**、平均 ante **5.01**：在一張 Colab L4 上 63 分鐘 | Colab T4 / L4 上端到端每秒 **12.7–26.5 萬步**；同一張 T4 上是 SB3 + gRPC 的 178 倍 | 對照遊戲 1.0.1o 原始碼逐項檢查了 **393** 項規則、數值與效果；150 張 Joker 全部實作 | 固定評估規範（[JG-Eval v1](docs/EVALUATION.md)）、每次訓練都在[研究紀錄](docs/RESEARCH_LOG.md)、checkpoint 與 log 都在 [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) |

馬上試試：點 **Open in Colab** 徽章會在 Colab GPU 上編譯引擎並開始訓練；[Hugging Face 頁面](https://huggingface.co/Soane/joker-guide-checkpoints)有幾行就能載入最強 AI 的範例。

Balatro 強化學習專案。遊戲在 Rust 引擎裡跑，訓練在 Python 端進行。兩邊可以在同一個行程裡接（PyO3 擴充 `joker_core`，`fast_ppo.py` 用的）或透過 gRPC 接（Stable-Baselines3）；見 [docs/REFERENCE.zh-TW.md](docs/REFERENCE.zh-TW.md#架構)。

規則照遊戲 1.0.1o 的程式重新實作並逐項稽核；每次訓練（包括失敗的）都記錄了指令、commit、硬體、雜湊與固定的評估（JG-Eval v1）。

## 亮點

- **單一改動中進步最多的：** 告訴模型哪幾張牌組成最佳牌型（引擎 0.4），1 億步的平均 ante 從 1.73 到 3.98，第一個 Blind 就輸的比例從 34% 降到 2% 以下。
- **哪個引擎：** 最強的 checkpoint（10 億步）要用引擎 0.4.0（commit `f14c2da`）；main 已經是較新的引擎，請從那個 commit 載入（見 [Hugging Face 頁面](https://huggingface.co/Soane/joker-guide-checkpoints)）。

## 最強的模型實際怎麼打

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
| [docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md) | 最強模型的打法，含一局勝利戰報 |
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
