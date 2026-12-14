# 歷史版本 0.6.0 發布與重現指南

[English](RELEASE_0.6.0.md) · [README](../README.zh-TW.md) · [AI 行為分析報告](BEHAVIOR_V060_1B.zh-TW.md) · [研究日誌](RESEARCH_LOG.md)

**歷史版本文件。** 0.8 的 GitHub 發布說明請見 **[引擎 0.8.0](RELEASE_0.8.0.zh-TW.md)**。本頁保留 0.6 模型、實際 1,000 局的評估與固定版本操作方式；此版 77 個遮罩值不能與 0.8 的 78 個混用。

引擎 0.6.0（[PR #48](https://github.com/Sunalamye/joker-guide/pull/48)）當時合併進 `main`（合併 commit `44afc2db947e86861e979d3d0714a3bf5259768b`）。兩組 10 億步（1B）訓練於 Colab L4 上使用 PR #48 的 `687f4976e334a84903ba15accb86bf2dbcdb8907` 執行，後續合併前的 commit 僅包含文件、結果紀錄與還原腳本，PR head `fe4b1e7fb7ad068b8b33d32888ba63a1e51d08dc` 已通過全部 CI 測試。

---

## 1. 引擎 0.6.0 的核心改動

遊戲規則與 0.5.0 相同，但觀測與動作空間有變動，因此 0.4／0.5 的 checkpoint 無法直接載入至 0.6.0：

- **動作 17 `PLAY_BEST`（巨集動作）：** 自動選取目前可見手牌中分數最高的牌型並一步打出（動作遮罩 `76 → 77`，回報的動作事件仍為 `PLAY`）。
- **觀測 `power`（4 維）：** 本關或上一關打出的最佳單手分數，相對下一關 Blind 與 Boss 目標分數的比例（PR #48 同時修正了打完 Boss 後商店仍比對舊 Boss 的 bug，改為比對下一個 Ante 的 Small Blind）。
- **觀測 `jokerN.value`（每張 Joker 4 維）：** 成長型 Joker 的累積籌碼／倍率／乘倍／計數器數值（如 Green Joker、Ride the Bus、Spare Trousers、Bull、Bootstraps）。
- **觀測維度：** 完整觀測 `4,307 → 4,343` 維；緊湊觀測 `576 → 608` 維（實際使用 `605` 維）。
- **可選獎勵設定（預設關閉，關閉時逐位元與原版相同）：**
  - `configs/reward/shop_fix.json`：修正乘倍型（xMult）Joker 購買加分（接通 `EnvInfo.joker_bought_id` 並修正兩個錯誤 ID）、Ante 3 起取消滿欄賣牌懲罰、取消現金超過 $25 時的 reroll 懲罰。
  - `configs/reward/pbrs.json`：僅保留終局獎勵與位勢獎勵塑形（potential-based reward shaping）。
  - `configs/reward/minimal.json`：純稀疏獎勵（僅終局與過關進度）。
- **訓練器新增選項（`joker_env.fast_ppo`）：** `--activation silu|relu|tanh`、彈性 `--net-arch`（如 `256 256`、`128 128`）、`--deep-sets` 欄位共用編碼器、Go-Explore 高 Ante 快照重開（`--start-mode archive`、`--archive-restart-p`、`--archive-min-ante`、`--archive-by-level`）、Self-Imitation Learning（`--sil-coef`）、CEM、PPG、HL-Gauss、PopArt、Huber／symlog 價值頭，以及 `--disable-action-types`。

---

## 2. 兩組 10 億步（1B）訓練成果

兩組 1B 訓練皆於單張 Colab L4 執行（Red Deck／White Stake、訓練 seed 0、預設獎勵、2,048 環境、batch 4,096），記錄中的評估每次實際為 **1,000 局**。[已發布的 2×256 模型 metadata](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v060_silu_2x256_1B/config.json)明確區分訓練 `seed=0` 與評估 `seed=20261211`；回報的評估使用隨機策略。

| 項目 | `v060_silu_2x256_1B`（0.6 已記錄最佳 1B 實驗） | `v060_silu_1B` |
|---|---|---|
| 引擎版本 | 0.6.0（`687f4976`） | 0.6.0（`687f4976`） |
| 網路架構 | **SiLU，256 × 2**（1,079,001 參數） | SiLU，256 × 3（三層） |
| 訓練量 | 1,000,013,824 步、seed 0、Colab L4 | 1,000,013,824 步、seed 0、Colab L4 |
| 耗時／速度 | 3,706 秒（約 62 分鐘）；274,482 步/秒 | 3,889 秒（約 65 分鐘） |
| **1B 勝率** | **197/1,000（19.7%，95% CI 17.35–22.28%）** | **163/1,000（16.3%，95% CI 14.14–18.72%）** |
| **1B 平均 Ante** | **6.069** | **5.720** |
| 到達 Ante 2／Ante 3 | **94.0%／89.6%** | 91.0%／85.5% |
| 最終 Checkpoint SHA-256 | `79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed` | 見恢復紀錄 JSON（`32080bb12c61...`） |
| 數據檔 | [2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json) | [2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json) |

### 10 億步學習曲線（JG-Eval v1，1,000 局）

| 訓練步數 | `v060_silu_2x256_1B` 平均 Ante | 勝率 | `v060_silu_1B` 平均 Ante | 勝率 |
|---:|---:|---:|---:|---:|
| 1 億 | 4.634 | 3.9% | 4.583 | 3.7% |
| 2 億 | 5.111 | 7.5% | 4.817 | 6.4% |
| 3 億 | 5.335 | 9.9% | 5.160 | 8.8% |
| 4 億 | 5.570 | 14.5% | 5.200 | 9.7% |
| 5 億 | 5.641 | 11.7% | 5.267 | 8.6% |
| 6 億 | 5.832 | 15.2% | 5.510 | 11.4% |
| 7 億 | 6.080 | 19.0% | 5.549 | 13.7% |
| 8 億 | 5.994 | 17.2% | 5.618 | 12.5% |
| 9 億 | 6.072 | 19.8% | 5.671 | 15.9% |
| **10 億** | **6.069** | **19.7%** | **5.720** | **16.3%** |

![引擎 0.6.0 十億步學習曲線](figures/progress_v060_1B.svg)

![跨引擎進展 0.3.1 至 0.6.0](figures/progress_all_engines.png)

*跨引擎曲線為描述性進展紀錄，非單一變因控制實驗（各版本的觀測、動作與網路架構不同）。*

---

## 3. 完整重現指南

### 3.1 建置引擎 0.6.0 與安裝 Python 環境

需要 Python 3.10+、PyTorch 與 Rust 工具鏈（`rustup`）。

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v060
cd joker-guide-v060
git checkout --detach 7aeea12baa3c324697cc5e292ab093638aeed146
# 固定 v0.6.0 發布版本；現行 main 已是較新引擎。
pip install -e ./python-env
pip install maturin huggingface_hub safetensors
(cd rust-engine/py && maturin build --release -o /tmp/jg060-wheels)
pip install /tmp/jg060-wheels/joker_core-*.whl
```

驗證引擎版本：

```bash
python -c "import joker_core; print(joker_core.ENGINE_VERSION)"
# 預期輸出：0.6.0
```

### 3.2 載入歷史 0.6 推論權重（Safetensors）

單一 `safetensors` 推論權重檔（`v060_silu_2x256_1B/model.safetensors`，SHA-256 `7309d8850da3db59fb9e6367c11aa9f6d24fb142013b0261db02430d17b983d2`）已直接上傳至 [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints)，推論過程完全不載入 pickle：

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from joker_env.fast_ppo import ActorCritic

weights = hf_hub_download(
    "Soane/joker-guide-checkpoints", "v060_silu_2x256_1B/model.safetensors",
    revision="5336360fb26573343978084466a6daa59595b00b",
)
model = ActorCritic.from_checkpoint_args(
    {"net_arch": [256, 256], "activation": "silu", "shared_trunk": False},
    compact=True,
)
model.load_state_dict(load_file(weights), strict=True)
model.eval()
# dist, value = model(obs, mask)  # obs: (N, 608) 緊湊觀測, mask: (N, 77) bool
```

*（分片驗證還原腳本 `python scripts/recover_v060_policy.py --output v060.safetensors` 亦保留於 `recovery/v060_silu_2x256_1B/`。）*

*Hub 根目錄權重是保留的 0.4 歷史資產。`latest_policy` 是會隨新版本前進的 metadata 指標，不是固定選取 0.6 的方式。載入本頁歷史模型時，請使用上方明確的 `v060_silu_2x256_1B/` 路徑與固定 revision。*

### 3.3 下載完整 Checkpoint 並重現 JG-Eval v1 評估

若要執行 `eval_compare.py`、`behavior_report.py`、`diagnose_losses.py` 或從 1B 接著續訓（含 optimizer 狀態），可直接從 Hub 下載 `.pt` 檔並對照 `SHA256SUMS` 驗證雜湊後載入：

```bash
JG060_CKPT=$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("Soane/joker-guide-checkpoints", "v060_silu_2x256_1B/ckpt_1000013824.pt", revision="5336360fb26573343978084466a6daa59595b00b"))')
sha256sum "$JG060_CKPT"
# 預期雜湊：79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed

# 重現 JG-Eval v1（1,000 局、紅牌組／白籌碼、seed 20261211）
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast "$JG060_CKPT" --episodes 1000 --n-envs 100 --deck red --stake white --seed 20261211
```

*即使使用相同種子，隨機動作抽樣與浮點運算仍可能隨裝置及軟體版本改變。Wilson 區間描述已記錄評估對勝率估計的不確定性，不是預測區間，也不保證另一個 CPU／GPU 實驗會落在 17.35–22.28% 內。每次結果應記錄裝置、軟體、策略模式與實際局數。*

### 3.4 重現 AI 行為分析與 Boss 陣亡率診斷

```bash
# 行為統計與第一場勝利逐 Ante 戰報
PYTHONPATH=python-env/src python scripts/behavior_report.py \
  "$JG060_CKPT" --episodes 1000 --deck red --stake white --seed 20261211 \
  --out /tmp/behavior_v060.json --story-out /tmp/behavior_win.md

# 逐關與逐 Boss 陣亡率診斷
PYTHONPATH=python-env/src python scripts/diagnose_losses.py \
  "$JG060_CKPT" --episodes 1000 --deck red --stake white --seed 20261211 \
  --out /tmp/hazard_v060.json
```

### 3.5 從頭重現訓練

**0.6 已記錄最佳 10 億步模型（`v060_silu_2x256_1B`，該次 Colab L4 實驗約 62 分鐘）：**

```bash
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 1000000000 --save-interval 100000000
```

**快速 1 億步實驗（L4 約 7 分鐘，T4 約 11–16 分鐘）：**

```bash
# 兩層 256 + SiLU（1 億步即達平均 ante 5.13、勝率 7.9%）
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 100000000 --save-interval 25000000

# 1 億步平均 ante 最高：Deep Sets + SiLU + 兩層 256（5.25、勝率 7.9%）
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --deep-sets --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 100000000 --save-interval 25000000

# 純稀疏獎勵 + Ante ≥ 4 快照重開（2 個 seed：4.58 與 4.64）
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --reward-config configs/reward/minimal.json \
  --start-mode archive --archive-restart-p 0.3 --archive-min-ante 4 \
  --net-arch 256 256 256 \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 100000000 --save-interval 25000000
```

若要從下載的 1B checkpoint 繼續訓練，加上 `--resume "$JG060_CKPT"`。每個新實驗請使用不同且尚未有 checkpoint 的 `--out` 目錄，否則訓練器會自動從既有 `ckpt_latest.pt` 接續。

---

## 4. 全部 20 組引擎 0.6.0 篩選與 1B 紀錄

完整結構化數據見 [results/2026-12-13_v060_100M.json](../results/2026-12-13_v060_100M.json)、[results/2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json)、[results/2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json) 及 [results/2026-12-13_colab_recovery.json](../results/2026-12-13_colab_recovery.json)；失敗與表現較差的組別皆完整保留。

![引擎 0.6.0 一億步篩選結果](figures/v060_100M_mean_ante.png)

### 1 億步篩選實驗（18 組，17 種設定）

| 設定名稱 | GPU | 耗時 | 平均 Ante | 勝率 | Ante ≥ 2 | 主要參數 |
|---|---|---:|---:|---:|---:|---|
| `v060_ds_silu_net2x256` | T4 | 939s | **5.249** | **7.9%** | 90.5% | `--deep-sets --activation silu --net-arch 256 256` |
| `v060_fix_deepsets` | T4 | 1,015s | 5.201 | 6.8% | 90.3% | `shop_fix` + `--deep-sets --net-arch 256 256 256` |
| `v060_deepsets` | T4 | 889s | 5.169 | 7.7% | 90.5% | `--deep-sets --net-arch 256 256 256` |
| `v060_silu_net2x256` | T4 | 674s | 5.130 | **7.9%** | 90.5% | `--activation silu --net-arch 256 256` |
| `v060_silu` | L4 | 469s | 5.000 | 4.7% | 91.4% | `--activation silu --net-arch 256 256 256` |
| `v060_net2x256` | L4 | 430s | 4.911 | 5.0% | 89.7% | `--net-arch 256 256` |
| `v060_net2x128` | L4 | 420s | 4.877 | 4.1% | 88.5% | `--net-arch 128 128` |
| `v060_nomacro` | T4 | 715s | 4.669 | 2.3% | 89.2% | `--disable-action-types 17 --net-arch 256 256 256` |
| `v060_minimal_arch30_s1` | T4 | 666s | 4.644 | 4.5% | 85.8% | `minimal` + 快照重開（`p=0.3`，Ante ≥ 4），seed 1 |
| `v060_minimal_arch30` | T4 | 666s | 4.580 | 2.9% | 85.8% | `minimal` + 快照重開（`p=0.3`，Ante ≥ 4），seed 0 |
| `v060_base` *（基準組）* | L4 | 506s | 4.568 | 3.9% | 86.3% | `--net-arch 256 256 256`（tanh，預設獎勵） |
| `v060_fix` | L4 | 400s | 4.489 | 3.0% | 86.1% | `shop_fix` |
| `v060_fix_levels30` | T4 | 665s | 4.462 | 3.1% | 85.0% | `shop_fix` + `--archive-by-level`（`p=0.3`，Ante ≥ 4） |
| `v060_fix_arch30` | L4 | 413s | 4.324 | 2.1% | 84.5% | `shop_fix` + 快照重開（`p=0.3`，Ante ≥ 4） |
| `v060_fix_sil` | T4 | 706s | 4.195 | 3.6% | 83.1% | `shop_fix` + `--sil-coef 0.1` |
| `v060_fix_arch30_sil` | L4 | 473s | 4.017 | 2.8% | 83.1% | `shop_fix` + 快照重開 + `--sil-coef 0.1` |
| `v060_pbrs_arch30` | T4 | 671s | 3.205 | 0.6% | 73.0% | `pbrs` + 快照重開（`p=0.3`，Ante ≥ 4） |
| `v060_pbrs` | L4 | 382s | 1.380 | 0.0% | 29.5% | 僅 `pbrs` |

### 篩選重點結論

1. **本次篩選中值得追蹤的設定：** 小型網路、SiLU 與 Deep Sets 出現在較好的結果中。100M 步的 `silu_net2x256` 為平均 Ante 5.13／勝率 7.9%，`ds_silu_net2x256` 為 5.25／7.9%。舊版 0.4 的 1B 結果為 5.01／5.8%，但比較時也改變了引擎特徵與動作空間，不能單獨歸因於網路架構或建立普遍的方法排名。
2. **稀疏獎勵搭配快照重開值得進一步驗證：** 舊版 0.4 的 `minimal` 紀錄為平均 Ante 1.05／勝率 0%；0.6 以 `p=0.3` 從 Ante≥4 快照重開，則得到 **4.58／2.9%**（訓練 seed 0）與 **4.64／4.5%**（seed 1）。引擎、觀測、巨集動作與重開分佈均有差異。這兩次實驗支持繼續測試後期局面曝光，但不能證明曝光不足是唯一原因，也不能證明稀疏獎勵普遍足夠。
3. **本次測試的 PBRS 設定表現較差：** `v060_pbrs` 為平均 Ante 1.38／勝率 0%，`v060_pbrs_arch30` 為 3.21／0.6%。這是特定位勢函數與有限訓練預算的結果，不代表位勢獎勵塑形普遍失效。
4. **本次 SIL 設定未帶來改善：** `--sil-coef 0.1` 的比較中，平均 Ante 較低（`4.49 → 4.20`；搭配快照重開為 `4.32 → 4.02`）。這不代表所有資料重用都會傷害 PPO。
5. **來源與不確定性：** L4 使用 `687f4976e334a84903ba15accb86bf2dbcdb8907`；T4 使用 `cc776b91e0d0f9b47dbfcb425337e1660a4a3dcc`。多數設定只有一次訓練。評估信賴區間衡量固定策略的抽樣不確定性，不能估計獨立訓練之間的變異。

---

## 5. 發布狀態與限制

- **歷史 GitHub Release：** [v0.6.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.6.0) 已發布，對應 `7aeea12baa3c324697cc5e292ab093638aeed146`。[v0.8.0 GitHub 發布說明](RELEASE_0.8.0.zh-TW.md)另有對應載入方式；不能將現行 `main` 當作隱含固定的 0.6 版本。
- **歷史 Hugging Face 封存：** 0.6 發布稽核記錄了 [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints) 的 **214 筆校驗碼**；這是當時清單筆數，不是目前整個倉庫的檔案數。封存資產包括：
  - `v060_silu_2x256_1B/`：單檔 `model.safetensors`＋100M–1B 全部 10 個 checkpoint＋`config.json`
  - `v060_silu_1B/`：單檔 `model.safetensors`＋100M–1B 全部 10 個 checkpoint
  - `screening_v060/`：全部 18 組 100M 篩選模型的 checkpoint
  - `logs/`：`v060_silu_2x256_1B_logs.tgz`、`v060_silu_1B_logs.tgz`、`v060_L4_logs.tgz`、`v060_T4_logs.tgz`、`tb_L4.tgz`
  - `behavior/`：`BEHAVIOR_V060_1B.md`、`behavior_v060_1B.json`、`hazard_v060_1B.json`
- **科學限制：** 僅於 Rust 模擬器內評估（未於真實 Balatro 遊戲客戶端驗證）；兩組 1B 皆為單一訓練 seed；跨引擎數據為描述性比較，非嚴格控制變因實驗。
