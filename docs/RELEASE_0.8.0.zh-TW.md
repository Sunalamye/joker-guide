# 引擎 0.8.0：4,096 局評估 69.68%、從零訓練與無盡模式

[English Version](RELEASE_0.8.0.md)

**正式發布版：[v0.8.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.8.0)，程式 commit `fa48095d05613895c806024e1353cf203fb4e7de`。** 引擎 0.9 仍在 `exp/engine-09` 開發，不包含於本頁的已發布成果。發布驗證紀錄為 **414/414 Rust 測試**及 **15/15 Python 測試**通過。

本頁依[原始評估紀錄](../results/2026-12-14_v080_release.json)與[無盡模式紀錄](../results/2026-12-14_endless_v080.json)整理模擬器成績，尚未以原版遊戲重播驗證。JSON 的原始數值保留不動，評估摘要說明已修正；以下表格以實際 `episodes`、`win_rate` 與各 checkpoint 的數值為準。舊 commit 與封存圖片可能仍保留發布時的標示。

## 1. 成果與適用範圍

- **公開白籌碼策略：** `v080_boss_arch6_200M` 在四組確定性評估種子中取得 **2,854 / 4,096 勝（69.677734375%，四捨五入為 69.68%）**。單組最高 **70.1%**，另做的隨機策略評估為 **67.0%**。
- **從隨機權重開始：** `v080_scratch_macro_100M` 在 25M 步達 **20.5%**、50M 達 **41.0%**、100M 達 **47.9%**。記錄的全程 `wall_seconds` 是 **747 秒（12 分 27 秒）**。原文「約 10 分鐘」屬訓練吞吐估計，不是全程實測時間。
- **未經無盡模式專門訓練的評估：** 公開策略在 **1,024 局**中達到中位數 **Ante 10**、最高 **Ante 11**、單手最高 **4,427,691 分**。這不代表已完成更高無盡關卡。
- **訓練吞吐：** `v080_champ_s4_300M` 末端回報 **272,325 步／秒**；`v080_boss_arch6_200M` 為 **262,170 步／秒**，兩者是不同實驗。

先前 **「40×」** 的比較，是 0.8 巨集系統在 25M 步達 20.5%，對照 0.6 基準在 1B 步達 19.7%。引擎行為、動作粒度、獎勵與訓練設定同時改變，屬於跨系統比較，不能當作單一演算法提升 40 倍的控制實驗；兩個系統的一步也不代表相同的底層操作。

[原發布從零訓練圖](figures/v080_speedrun_vs_1B.png) · [原發布無盡模式圖](figures/v080_endless_mode.png)。這些封存圖片保留當時標示，局數與計時請以本頁更正資料為準。

## 2. 引擎改動與各實驗評估

引擎 0.8.0 加入 `smart_play_best_mask` 剪枝、常數時間的 `PLAY_BEST` 合法性檢查，以及 `DISCARD_BEST`（動作編號 **18**；共 **19 種動作、78 個遮罩值、23 個動作頭**）。棄牌啟發法保護特定留手效果與牌型結構，並遵守強制選牌。另加入 Cosine LR、0.6/0.7 → 0.8 動作頭擴展，以及 `BatchEnv(endless=True)` 與 `scripts/eval_endless.py`。

以下記錄的確定性評估每次實際為 **1,024 局**。JG-Eval v1 的預設規範是 100 個環境、1,000 局；[封存的 v0.8 執行腳本](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v080_release/run_v080.sh)則指定 **256 個環境**並請求 1,000 局，收集器向上取整為每個環境四局，實際共 **1,024 局**。重現這些種子序列時應維持此環境數，並回報實際樣本數。金籌碼實驗已另在表格標示。

| 實驗 | 籌碼 | 初始化／主要設定 | 訓練末端吞吐 | 最佳已記錄 checkpoint | 勝局／局數 | 勝率（Wilson 95% CI） | 同一 checkpoint 平均 Ante |
|---|---|---|---:|---|---:|---:|---:|
| `v080_scratch_macro_100M` | 白 | 隨機權重；純巨集、`γ=0.995`、Cosine LR、PPG=2 | 168.9k 步／秒 | `ckpt_100007936.pt` | 491 / 1,024 | **47.9%** [44.9, 51.0] | **6.869** |
| `v080_champ_s4_300M` | 白 | 遷移 0.7 策略；`γ=0.997`、LR `3e-5→5e-6` | 272.3k 步／秒 | `ckpt_250019840.pt` | 707 / 1,024 | **69.0%** [66.1, 71.8] | **7.262** |
| `v080_boss_arch6_200M` | 白 | Ante≥6 Boss 殘局池、重啟 `p=0.3`；`γ=0.997`、LR `1.5e-5→3e-6` | 262.2k 步／秒 | `ckpt_200015872.pt` | 711 / 1,024 | **69.4%** [66.5, 72.2] | **7.314** |
| `v080_gold_stake_200M` | 金 | 遷移白籌碼策略；完整動作頭、`terminal_focus` | 264.1k 步／秒 | `ckpt_200015872.pt` | 1 / 1,024 | **0.098%** [0.017, 0.551] | **3.468** |

每列的評估指標均屬於列出的 checkpoint，吞吐則為該訓練實驗的末端回報。金籌碼最後評估的平均長度為 **909.61 步**，Ante≥2 **92.2%**、Ante≥3 **78.6%**。實驗筆記將終局正回饋稀疏與 SELECT 循環列為可能原因；改用純巨集課程屬後續待驗證方案，並非本版已證明有效的修正。

## 3. 四組評估種子，同一個已訓練 checkpoint

以下均評估 `v080_boss_arch6_200M/ckpt_200015872.pt`，衡量不同牌局種子下的表現，**不是不同訓練種子的變異**。訓練 metadata 記錄 `seed=0`；四組評估不能取代規範對方法比較所要求的至少三次不同種子訓練。

| 評估種子 | 策略模式 | 勝局／局數 | 勝率 | 平均 Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|---:|
| `20261211` | 確定性 | 711 / 1,024 | 69.4336% | 7.314 | 97.2% | 95.0% |
| `42` | 確定性 | 711 / 1,024 | 69.4336% | 7.377 | 97.0% | 95.0% |
| `999999` | 確定性 | 714 / 1,024 | 69.7266% | 7.393 | 98.3% | 96.5% |
| `7777777` | 確定性 | 718 / 1,024 | 70.1172% | 7.307 | 97.0% | 94.5% |
| **確定性合計** | **確定性** | **2,854 / 4,096** | **69.6777% ≈ 69.68%** | **7.348** | **97.4%** | **95.3%** |
| `20261211`，另做評估 | 隨機 | 686 / 1,024 | 66.9922% | 7.382 | 97.5% | 96.2% |

**局數勘誤：** 原文「4,000 局／69.65%」使用名義局數，並對已四捨五入的百分比取平均。原始紀錄實際是 4 × 1,024 局，精確勝局合計為 2,854 / 4,096。隨機策略那一列不包含於合計。多組評估種子能增加觀察證據，但不能證明完全沒有過擬合，也不能證明跨訓練種子的改善。

## 4. 無盡模式評估（每個模型 1,024 局）

兩個模型均使用紅牌組／白籌碼、`seed=20261211`、確定性策略，且未做無盡模式專門訓練。

| 模型 | 平均 Ante | 中位數 Ante | 最高 Ante | Ante 9+ | Ante 10+ | Ante 11+ | 單手最高分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v080_boss_arch6_200M` | 8.649 | 10.0 | 11 | 68.2% | 53.4% | 89 / 1,024（8.7%） | **4,427,691** |
| `v080_scratch_macro_100M` | 7.585 | 8.0 | 11 | 46.9% | 27.6% | 17 / 1,024（1.7%） | **1,170,058** |

公開策略打出最高單手的該局，總分為 **28,304,433**。紀錄中沒有任何一局達到 Ante 12。這些是有限樣本中的觀察結果，不是效能上限保證。

## 5. 載入公開策略與重現評估

檔案位於 [`Soane/joker-guide-checkpoints/v080_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v080_release)。請使用新目錄，並固定以下程式與 Hub revision。`eval_compare.py` 需要包含網路架構與動作設定的完整 `.pt`；`.safetensors` 只保存權重。

| 資產 | Hub 路徑 | SHA-256 |
|---|---|---|
| 公開策略完整 checkpoint | `v080_release/v080_boss_arch6_200M/ckpt_200015872.pt` | `84b33630710c9ebc6ecf7e648e12722dd6bf8d6a9474cafc0e779b52bed8f333` |
| 公開策略權重 | `v080_release/v080_boss_arch6_200M/model.safetensors` | `ad5193b58049409cd6fa4a1515e4bd215e83085e5178a98854f59b039f699799` |
| 從零模型權重 | `v080_release/v080_scratch_macro_100M/model.safetensors` | `a4e0673ca4ce2ca91dd9621983556744640af497894946526161a4895c7fd4bb` |

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v080
cd joker-guide-v080
git checkout --detach fa48095d05613895c806024e1353cf203fb4e7de
python -m pip install maturin huggingface_hub safetensors
python -m pip install -e ./python-env
cd rust-engine/py
maturin build --release --out ../../dist/wheels
cd ../..
python -m pip install --force-reinstall dist/wheels/joker_core-*.whl

python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="Soane/joker-guide-checkpoints",
    filename="v080_release/v080_boss_arch6_200M/ckpt_200015872.pt",
    revision="5336360fb26573343978084466a6daa59595b00b",
    local_dir="checkpoints",
)
PY

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v080_release/v080_boss_arch6_200M/ckpt_200015872.pt \
  --deck red --stake white --episodes 1024 --n-envs 256 \
  --seed 20261211 --deterministic
```

**評估設定：** [封存的執行腳本](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v080_release/run_v080.sh)使用 `--episodes 1000 --n-envs 256`，四組種子評估也相同。收集器為每個環境分配 `ceil(1000 / 256) = 4` 局，因此實際取得 **1,024 局**。上方明確寫成 `--episodes 1024 --n-envs 256`，每個環境同樣分配四局。

將最後一個指令的種子改為 `42`、`999999`、`7777777`，即可使用四個已發布的種子值。移除 `--deterministic` 可另做隨機策略評估，結果應分開列出。每次回報請記錄程式 revision、checkpoint 雜湊、環境數、實際局數、種子與策略模式。

同一個下載檔案的無盡模式評估：

```bash
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast checkpoints/v080_release/v080_boss_arch6_200M/ckpt_200015872.pt \
  --deck red --stake white --episodes 1024 --n-envs 256 \
  --seed 20261211 --deterministic
```

## 6. 訓練 100M 從零設定

完成上方固定版本安裝後，以下在 CUDA GPU 上執行已發布的訓練設定；重新訓練不保證得到完全相同的權重與分數。請使用尚未有 checkpoint 的輸出目錄：若已存在 `ckpt_latest.pt`，訓練器會自動接續。

```bash
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy --seed 0 \
  --disable-action-types 0 1 2 --relevant-heads --reward-config configs/reward/terminal_focus.json \
  --gamma 0.995 --learning-rate 5e-4 --lr-schedule cosine --lr-final 3e-5 --ent-coef 0.04 --ent-final 0.005 \
  --ppg-aux-epochs 2 --timesteps 100000000 --save-interval 25000000 --out runs/v080_scratch_100M
```

原紀錄的實際步數為 100,007,936，末端吞吐 168,881 步／秒，全程 747 秒。硬體、編譯與評估耗時，以及隨機初始化，均會影響新實驗的時間和結果；本版的已發布數值仍以原始量測與 log 為準。
