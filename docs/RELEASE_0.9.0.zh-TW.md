# Joker Guide 引擎 0.9.0 發布說明與重現指南

[English](RELEASE_0.9.0.md) · [README](../README.zh-TW.md) · [固定 Hugging Face 發布快照](https://huggingface.co/Soane/joker-guide-checkpoints/tree/b29cf66f246d995dae158726c34365e0677635ab/v090_release)

**Engine 0.9.0 已合併至 GitHub main，並發布 `v0.9.0`。** 以下重現指令固定 GitHub commit `0eafbdb2d387eb078a17e4dda8a807b111d63b54` 與 Hugging Face revision `b29cf66f246d995dae158726c34365e0677635ab`。原始實驗紀錄的 source commit 為合併前的 `a80d19a`；這次文件勘誤不改變程式、權重或實驗數值。

0.9 White 模型的確定性合併結果為 **3,438／5,000 勝（68.76%）**。Red Gold 與 Plasma Gold 發布 checkpoint 分別為 **41／5,000（0.82%）**、**43／5,000（0.86%）**。Endless 的 **14,889,985** 單手最高分屬於 Red 100M checkpoint；Red 250M 則有 **209／1,024 局（20.41%）** 到達 Ante 11。這些數字都來自模擬器，尚未完成真實遊戲客戶端驗證。

## 1. 引擎與介面改動

0.9 沿用 0.8 的觀測／動作版面：完整觀測 **4,343** 維、緊湊觀測 **608** 維（605 個有效值）、**19** 種動作、**23** 個 MultiDiscrete 頭、**78** 維遮罩。0.8 權重可在版面指紋、網路參數與載入方式相容時使用；版面相容不保證引擎行為或評估成績相同。詳見[技術參考](REFERENCE.zh-TW.md)。

- **消耗品自動選牌：** `--smart-tarot`／`joker_core.BatchEnv(..., smart_tarot=True)` 預設關閉。啟用後，在 Blind 中沒有手動選牌時，需指定手牌目標的 Tarot／Spectral 可使用引擎啟發式選牌；已有手動選牌時保留原目標。這是引擎動作輔助，沒有新增動作種類，也不能視為策略網路已學會逐張選牌。實作見 [`play_best.rs`](../rust-engine/src/service/play_best.rs)、[`action_mask.rs`](../rust-engine/src/service/action_mask.rs) 與 [`step.rs`](../rust-engine/src/service/step.rs)。
- **Endless 訓練：** `fast_ppo --backend pyo3 --endless` 啟用 Ante 8 之後的訓練。引擎在完成 Ante 38 Boss 後判定 Endless 通關；這是實作邊界，已發布模型實測最高只到達 Ante 12。一般模式上限 1,500 步，Endless 上限 6,000 步。PyO3 的 truncation 分類目前仍使用已結束敗局且步數 ≥1,500 的條件，與引擎的 6,000 步上限不同；分析長局 reward／bootstrap 時須核對 [`rust-engine/py/src/lib.rs`](../rust-engine/py/src/lib.rs)。
- **候選出牌評估：** `play_best.rs` 更新 Plasma 計分與部分 Joker／重觸發／留手效果的候選估分。這些啟發式是被評估系統的一部分，不構成對所有局面的最優策略保證。
- **訓練設定：** 新增 [`endless_climb.json`](../configs/reward/endless_climb.json) 與 [`gold_climb.json`](../configs/reward/gold_climb.json)。前者終局勝／敗為 +20／−1，Blind／Ante 通道縮放 0.3／2.0；後者為 +15／−1、0.4／0.8，其餘 shaping 關閉。Reward config 不會自動設定模式、牌組或 Stake。發布實驗另採純巨集限制 `--disable-action-types 0 1 2 --relevant-heads`，其影響與 reward、訓練歷程及 smart tarot 同時存在。

`--endless` 與 `--smart-tarot` 在目前 `make_env` 中只完整傳入 `pyo3`／`RustBatchEnv` 路徑；不要把這個組合直接套用到 gRPC、`pyo3-pyreward` 或沒有相同建構參數的 Gymnasium 包裝器。

## 2. 評估口徑

[一般模式原始結果](../results/2026-12-14_v090_release.json) 的每組實際完成 **1,000 局**；[Endless 結果](../results/2026-12-14_endless_v090.json) 每個 checkpoint 實際完成 **1,024 局**。三個發布策略（White 150M、Red Gold 200M、Plasma Gold 100M）各有五組確定性評估種子：`1000001`、`20260707`、`7777777`、`9999999`、`20261211`；scratch 150M 只有前四組。

這些是同一個已訓練 checkpoint 的不同遊戲評估流，不是五次獨立訓練。原始曲線使用的 `1000001` 也參與 checkpoint 選擇，不應把整個合計描述成完全未見資料的獨立驗證。Canonical `20261211` 的結果已納入五組合計，不能把[獨立保存的 canonical JSON](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/canonical_20261211_evals.json) 再加算一次。隨機取樣結果另列，不混入確定性合計。

0.9 JSON 沒有保存歷史評估命令的 `n_envs`。下方重現範例明確使用一般模式 `1000 / 100`、Endless `1024 / 256`；它們也分別對應評估程式的預設環境數，但不能據此斷言歷史命令使用了相同參數。結果應附引擎／權重 hash、牌組、Stake、模式、種子、環境數、裝置與實際 `episodes`，詳見[評估規範](EVALUATION.md)。

## 3. White Stake：選模種子與 canonical 結果

發布 checkpoint：`v090_white_smart_tarot_200M/ckpt_150011904.pt`，Red Deck／White Stake，訓練種子 905。

| 評估種子 | 確定性勝局／局數 | 確定性勝率 | 另行隨機取樣 |
|---|---:|---:|---:|
| `1000001` | 702 / 1,000 | **70.2%** | 688 / 1,000＝68.8% |
| `20260707` | 678 / 1,000 | 67.8% | — |
| `7777777` | 698 / 1,000 | 69.8% | — |
| `9999999` | 674 / 1,000 | 67.4% | — |
| `20261211`（canonical） | 686 / 1,000 | **68.6%** | 661 / 1,000＝66.1% |
| **五組確定性合計** | **3,438 / 5,000** | **68.76%** | 不併入 |

五組合併平均 Ante 為 **7.2996**。70.2% 是 `1000001` 的選模評估結果，不能標成 canonical 的成績；訓練 200M 終點在同一評估種子為 682／1,000（68.2%），因此發布的是 150M checkpoint。與 0.8 的評估種子集合、每組局數及引擎設定不同，這份紀錄不足以宣稱 canonical 或隨機策略取得受控制比較下的新高。

來源：[0.9 `points` 與 `generalization_audits`](../results/2026-12-14_v090_release.json)。

## 4. Endless：到達率與分數分別對應 checkpoint

下表皆為確定性評估，每列 1,024 局。0.8 基準評估種子為 `20261211`；0.9 個別封存結果記錄為 `1000001`，例如 [Red 250M 原始 JSON](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/eval_endless_red_ckpt_250019840.json)。跨版本比較同時改變引擎、策略、訓練與評估種子，屬於描述性比較。

**Ante 指到達該階段，不代表通過該階段。** 到達 Ante 12 不能寫成通過 Ante 12 Boss，也不是已達引擎的 Ante 38 通關邊界。

| 模型／checkpoint | 到達 Ante ≥ 8 | ≥ 9 | ≥ 10 | ≥ 11 | 最高 Ante | 平均 Ante |
|---|---:|---:|---:|---:|---:|---:|
| 0.8 `v080_boss_arch6_200M` / 200M | **79.49%** | 68.16% | **53.42%** | **8.69%** | 11 | **8.6494** |
| 0.9 `v090_endless_red_250M` / 100M | 73.93% | 63.57% | 51.27% | 14.84% | 12 | 8.5518 |
| 同一 Red run / 150M | 79.88% | 67.58% | 57.13% | 18.36% | 12 | 8.8652 |
| 同一 Red run / 200M | 79.79% | 68.46% | 57.03% | 18.07% | 12 | 8.8682 |
| 同一 Red run / **250M 發布 checkpoint** | 77.54% | 68.46% | 57.42% | **20.41%** | 12 | 8.8135 |
| 0.9 `v090_endless_plasma_300M` / 250M | 77.25% | 59.96% | 37.70% | 8.40% | **12** | 8.5029 |
| 同一 Plasma run / **300M 發布 checkpoint** | 80.86% | 65.23% | 42.19% | 8.98% | **11** | 8.7021 |

| 模型／checkpoint | 最高單手分數 | 各局最佳單手分數的 P95 | 到達 Ante ≥ 12 |
|---|---:|---:|---:|
| 0.8 `v080_boss_arch6_200M` / 200M | 4,427,691 | **437,128.35** | 0 / 1,024 |
| 0.9 Red / **100M** | **14,889,985** | 756,167.25 | 2 / 1,024 |
| 0.9 Red / 150M | 5,001,093 | 907,555.05 | 1 / 1,024 |
| 0.9 Red / 200M | 5,170,995 | 897,087.75 | 1 / 1,024 |
| 0.9 Red / **250M** | **8,516,123** | **962,347.80** | 2 / 1,024 |
| 0.9 Plasma / 250M | 2,030,625 | 527,076.00 | 1 / 1,024 |
| 0.9 Plasma / 300M | 1,876,900 | 551,980.95 | 0 / 1,024 |

- Red **100M** 的 14,889,985 最高單手分數，對應 `ckpt_100007936.pt` 與 `model_100M_peak_score.safetensors`；該局紀錄的累計分數為 130,554,847，兩者是不同指標。
- Red **250M** 的發布 `ckpt_250019840.pt`／`model.safetensors` 有該 run 最高的 Ante ≥ 11 到達率 **209／1,024＝20.41015625%**；100M 為 152／1,024。250M 並非最高單手分數或最高平均 Ante 的 checkpoint。
- Plasma **300M** 發布 checkpoint 的最高 Ante 是 11；到達 Ante 12 的那一局來自 **250M**。Plasma 整段紀錄的最高單手分數 **5,026,564** 則來自 **50M**，不能歸到 300M。

來源：[0.8 Endless 原始結果](../results/2026-12-14_endless_v080.json)、[0.9 Endless 原始結果](../results/2026-12-14_endless_v090.json)。0.8 的精確基準為平均 Ante `8.6494140625`、Ante ≥ 8 `0.794921875`、Ante ≥ 10 `0.5341796875`、Ante ≥ 11 `0.0869140625`。

## 5. Gold Stake：發布終點、曲線最高點與多組評估

| 模型／checkpoint | 牌組／訓練方式 | 評估組數 | 勝局／實際局數 | 勝率 | 平均 Ante | Ante ≥ 2 | 平均步數 |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.8 `v080_gold_stake_200M` / 200M | Red／保留所有動作類型 | 1 | **1 / 1,024** | **0.09765625%** | **3.4677734375** | **92.1875%** | 909.6104 |
| 0.9 `v090_red_gold_scratch_200M` / 150M | Red／從零訓練，PPG=2 | **4** | 4 / 4,000 | **0.10%** | 4.1450 | 92.725% | 86.3618 |
| 0.9 `v090_gold_terminal_200M` / 200M | Red／climb 後 terminal 微調 | **5** | **41 / 5,000** | **0.82%** | **4.4528** | **93.18%** | **111.6546** |
| 0.9 `v090_plasma_gold_terminal_100M` / 100M | Plasma／climb 後 terminal 微調 | **5** | **43 / 5,000** | **0.86%** | **4.8396** | **98.14%** | **126.7184** |

0.9 各評估種子的勝局數如下，每格分母均為 1,000：

| Checkpoint | `1000001` | `20260707` | `7777777` | `9999999` | `20261211` |
|---|---:|---:|---:|---:|---:|
| Red scratch 150M | 1 | 1 | 1 | 1 | 未記錄 |
| Red terminal 200M | 4 | 13 | 9 | 7 | 8 |
| Plasma terminal 100M | 10 | 6 | 7 | 10 | 10 |

Red terminal 的 **200M 是發布及多組評估的終點 checkpoint**，不是原始 `1000001` 勝率曲線最高點：150M 為 7／1,000（0.7%），200M 為 4／1,000（0.4%）。200M 的單組 audit 最高 1.3% 來自 `20260707`，canonical 為 0.8%；不能把其中任何一組當作五組合計 0.82%。Plasma terminal 的 100M 同時是該 run 的終點及原始曲線最高勝率 1.0%。

平均步數與較早 run 不同，但這些比較同時改變引擎、動作限制、獎勵、初始化、訓練種子與訓練歷程；單次訓練的紀錄無法把差異單獨歸因於 smart tarot 或遷移學習，也不能據此宣稱已消除所有卡住的情況。0.8 的 1／1,024 基準尤其不應放進「五組均值」欄位，或用模糊的四捨五入基數宣稱精確倍數提升。

來源：[0.8 `points`](../results/2026-12-14_v080_release.json)、[0.9 `points`／`generalization_audits`](../results/2026-12-14_v090_release.json)。

## 6. 異變測試的範圍與限制

這是針對 `v0.6.0..exp/engine-09` 所選檔案／函式，以 `cargo-mutants 27.1.0` 執行的測試紀錄，不是整個引擎的完整正確性證明。`caught`、逾時與無法編譯應分別列出：

| 測試範圍 | 最終異變數 | 被測試抓到（caught） | 逾時 | 無法編譯（unviable） | 未被抓到／分類 |
|---|---:|---:|---:|---:|---|
| `scoring.rs`、`action_mask.rs`、`info.rs`、`state.rs`、`step.rs` 的選定差異 | 82 | **78** | **2** | **1** | **1**：紀錄分類為既有 `Ankh` 條件的等價異變 |
| `play_best.rs` 的四個選定結構函式 | 97（重構前 99） | **77** | **3** | 0 | **17**：未被抓到；尚未逐項證明都與原程式等價 |

四個結構函式為 `is_xmult_slot`、`optimize_joker_order`、`next_k_subset`、`smart_discard_best_mask`。個別互不重疊位元操作可有等價理由，但保持某個保護門檻、同分選擇或啟發式權重尺度，不足以證明全部可觀察行為相同。因此不把 17 個殘留統稱為已證等價，也不把逾時一律寫成 assertion 抓到。

紀錄另報告新增 `service/v09_tests.rs` 的針對性規格測試，以及當次 **425 個 Rust 測試通過**。這是既有執行紀錄，本次文件勘誤沒有重新跑測試。細節與歷史紀錄見 [MUTATION_TESTING.md](MUTATION_TESTING.md)；舊版「80/80 非等價全擊殺」與「17 個全數等價」的摘要，須依上表區分其實際結果與證據範圍。

## 7. 固定版本的下載、驗證與評估

以下是 POSIX shell 範例，從新的目錄開始。需要 Rust stable、專案支援且與 PyTorch 相容的 Python（專案 metadata 為 ≥3.10）及原生建置工具；依 CPU／CUDA 硬體先選擇[官方 PyTorch 安裝版本](https://pytorch.org/get-started/locally/)。完整環境說明見 [INSTALL.md](../INSTALL.md#繁體中文)。

### 7.1 安裝固定引擎

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v090
cd joker-guide-v090
git checkout --detach 0eafbdb2d387eb078a17e4dda8a807b111d63b54
python3 -m venv python-env/.venv
source python-env/.venv/bin/activate
python -m pip install --upgrade pip
# 若需要特定 CPU/CUDA wheel，先在此環境執行官方 PyTorch 選擇器提供的安裝命令。
python -m pip install -e ./python-env "maturin>=1.5,<2" huggingface_hub safetensors
maturin build --release --manifest-path rust-engine/py/Cargo.toml -o dist/wheels
python -m pip install --force-reinstall --no-deps dist/wheels/joker_core-*.whl
python -c "import joker_core; from joker_env.obs_schema import ENGINE_VERSION; assert joker_core.ENGINE_VERSION == ENGINE_VERSION == '0.9.0'; print(ENGINE_VERSION)"
```

### 7.2 下載五個發布 checkpoint 並核對 SHA-256

此區塊下載的是完整 `.pt`，包含評估器需要的網路與動作設定；單獨 `.safetensors` 不是 `eval_compare.py` 的直接替代輸入。以下 hash 來自固定發布紀錄的 `runs` 欄位：

```bash
python - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

revision = "b29cf66f246d995dae158726c34365e0677635ab"
artifacts = {
    "v090_white_smart_tarot_200M/ckpt_150011904.pt":
        "282e7bd5aa291cb74ecf639651a0fa0fffc1393dc264f934afebe8b6f883c09b",
    "v090_endless_red_250M/ckpt_250019840.pt":
        "5d0fea9b5b86ea91ecdeb81cd8b30d054832be107196a5c3dd0acad9ffced907",
    "v090_endless_plasma_300M/ckpt_300023808.pt":
        "7a8a5dd732bf07f77baed51db89810457884eccd56f0bfd57c1d78f89f2cc455",
    "v090_gold_terminal_200M/ckpt_200015872.pt":
        "0fe54a315ec0909ae925d6acd6e9f0d4a73881ec92fb0b8d84ce32274e4817f4",
    "v090_plasma_gold_terminal_100M/ckpt_100007936.pt":
        "eefb5190960fe8a8af1b2e7b25987c13abf44429dbd4665ce9a868e3ff9def54",
}
for relative_path, expected in artifacts.items():
    checkpoint = hf_hub_download(
        repo_id="Soane/joker-guide-checkpoints",
        filename="v090_release/" + relative_path,
        revision=revision,
        local_dir="checkpoints",
    )
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch: {relative_path}: {actual}")
    print("SHA-256 verified:", relative_path)
PY
```

### 7.3 White canonical 一組評估

```bash
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt \
  --deck red --stake white --episodes 1000 --n-envs 100 \
  --seed 20261211 --deterministic > eval-white-20261211.json
```

封存的同種子確定性結果是 686／1,000（68.6%）；省略 `--deterministic` 會改成另一次隨機取樣評估（封存結果 661／1,000）。`eval_compare.py` 會讀取 `.pt` 中的 `smart_tarot` 與 disabled-action 設定。

要使用五組已發布種子，分別以 `1000001`、`20260707`、`7777777`、`9999999`、`20261211` 執行，保留五份 JSON，再用實際勝局與 `episodes` 合併。一條單組命令不能產生五組合計；重新執行的結果也可能受裝置、軟體環境與數值計算差異影響。

### 7.4 Red／Plasma Endless 發布 checkpoint 評估

```bash
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast checkpoints/v090_release/v090_endless_red_250M/ckpt_250019840.pt \
  --deck red --stake white --episodes 1024 --n-envs 256 \
  --seed 1000001 --deterministic --out eval-endless-red-250M.json

PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast checkpoints/v090_release/v090_endless_plasma_300M/ckpt_300023808.pt \
  --deck plasma --stake white --episodes 1024 --n-envs 256 \
  --seed 1000001 --deterministic --out eval-endless-plasma-300M.json
```

Red 250M 的封存結果為 Ante ≥ 11 的 209／1,024、最高 Ante 12、最高單手 8,516,123。要檢視 14,889,985 的紀錄須使用 Red 100M 的獨立 checkpoint，不能把 250M 結果標成該分數。Plasma 300M 的封存結果則為 Ante ≥ 11 的 92／1,024、最高 Ante 11、最高單手 1,876,900。

### 7.5 Gold 發布 checkpoint 的單組評估

```bash
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_gold_terminal_200M/ckpt_200015872.pt \
  --deck red --stake gold --episodes 1000 --n-envs 100 \
  --seed 20261211 --deterministic > eval-gold-red-20261211.json

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_plasma_gold_terminal_100M/ckpt_100007936.pt \
  --deck plasma --stake gold --episodes 1000 --n-envs 100 \
  --seed 20261211 --deterministic > eval-gold-plasma-20261211.json
```

封存 canonical 結果分別為 8／1,000 與 10／1,000；0.82%／0.86% 是五組合計，不是以上各一條命令的成績。訓練配方與各 run 的來源 checkpoint 見[原始發布 JSON](../results/2026-12-14_v090_release.json) 的 `common`、`configs`、`runs`。新訓練須使用獨立輸出目錄並保留完整參數，不能只根據評估指令重建訓練歷程。

## 8. 封存、驗證範圍與歷史圖表勘誤

權重、訓練 log、JSON 與圖表可從[固定 `v090_release/` 快照](https://huggingface.co/Soane/joker-guide-checkpoints/tree/b29cf66f246d995dae158726c34365e0677635ab/v090_release) 取得；[固定 SHA256SUMS](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/SHA256SUMS) 提供檔案校驗資料。上方程式會驗證實際下載的五個 checkpoint；不能把下載範例當成已對整個 Hub 重新完成逐檔驗證。

[勘誤後的 0.9 總覽圖](figures/progress_v090_hero_corrected.svg)以既有原始紀錄更新文字，分開標示局數、checkpoint 與異變測試結果；沒有重新量測。以下原始圖片保留作為歷史產物連結，不再直接作為本版數據總表：

- [原 0.9 總覽圖](figures/progress_v090_hero.svg)：舊「雙新高」或將單組最高值混同 canonical 的敘述，改以上方種子分表及 3,438／5,000 為準。
- [原 Endless 對比圖](figures/v090_endless_red_vs_plasma.png)：0.8 基準應為平均 Ante 8.649414、Ante ≥ 8 79.4921875%、Ante ≥ 10 53.41796875%、Ante ≥ 11 8.69140625%、P95 437,128.35；最高單手、平均 Ante 與後段到達率各自對應不同 checkpoint。
- [原 Gold 對比圖](figures/v090_gold_stake_comparison.png)：0.8 基準應為 1／1,024 勝、平均 Ante 3.4677734375、Ante ≥ 2 92.1875%，不是 1.41／29%；0.9 Red／Plasma 合併平均 Ante 為 4.4528／4.8396，Ante ≥ 2 為 93.18%／98.14%。Scratch 只有四組評估。

所有表格以連結的原始 JSON 計數為準；圖表、描述中的四捨五入值或歷史檔案總數，不能取代特定 revision 與 checkpoint 的紀錄。
