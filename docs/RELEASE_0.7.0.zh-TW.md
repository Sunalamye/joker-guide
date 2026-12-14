# 歷史版本 0.7.0：發布、評估與策略行為分析

[English Version](RELEASE_0.7.0.md)

**歷史版本文件。** 0.8 的 GitHub 發布說明請見 **[引擎 0.8.0](RELEASE_0.8.0.zh-TW.md)**；本頁保留 0.7 的成果與固定版本載入方式。

引擎 0.7.0 的 `v070_s3_polish_200M/ckpt_100007936.pt` 在評估種子 `20261211` 取得 **714 / 1,024 勝（69.7%）**。同一 checkpoint 在四組確定性評估種子中合計 **2,793 / 4,096 勝（68.1884765625%，約 68.19%）**，另做的隨機策略評估為 **669 / 1,024 勝（65.3%）**。這些是同一個已訓練 checkpoint 的模擬器結果，不是四次獨立訓練。

本版保留 608 維緊湊觀測與 77 個動作遮罩值，發布紀錄為 **413/413 Rust 測試通過**。通過測試可支持已檢查的行為，但不能證明完整規則忠實度或與原版遊戲完全等價。詳見[原始結果](../results/2026-12-13_v070_stage2_stage3.json)。

![跨引擎與 Stage-2/3 勝率演進](figures/progress_all_engines.png)

## 1. 引擎 0.7.0 核心升級（`exp/engine-07`）

1. **Boss 合法且感知牌型等級與 Joker 的智慧 `PLAY_BEST`**（`rust-engine/src/service/play_best.rs` — `smart_play_best_mask`）：
   - 出牌前套用 Boss 規則與相關啟發法：**The Psychic** 自動補滿 5 張（挑最低非 Steel 牌）、**The Mouth** 鎖定首手牌型、**The Eye** 避開已出牌型、**Cerulean Bell** 必帶強制牌、現金 ≥ $15 時軟性避開 **The Ox**。
   - 依升級後的 `hand_levels` 與持有 Joker 預估各候選牌型得分（涵蓋 High Card 至 Straight Flush 及 Stone 牌附加），不再只看原始點數。
2. **具面朝下保護條件的 Joker 自動排序**（`optimize_joker_order`）：
   - 模擬合法玩家免費拖曳排序：`+Chips`/`+Mult` 左 → Polychrome `+Mult` 中 → `×Mult` 右 → `Ceremonial Dagger` 最右，並將 `Blueprint` 緊貼最強可複製 Joker 左側。
   - 若任一張 Joker 面朝下（`face_down == true`，包含 **Amber Acorn**），就停用自動重排。此條件限制這項啟發法使用隱藏 Joker 身分，不代表所有資訊流均已證明安全。
3. **Stage-2 終局微調工具與純終局獎勵**：
   - `fast_ppo.py` 新增 `--init-weights`（僅載入 `.pt`／`.safetensors` 權重，重置 optimizer／reward_norm／step=0）與 `--critic-warmup-iters`（先單獨校準 `vf_net` + `value_head` 再解凍策略）。
   - 新增 `configs/reward/terminal_focus.json`（`win_reward=10.0, lose_base=-1.0, blind_clear=0.1, ante_progress=0.1`，所有 shaping 懲罰歸零）與 `configs/reward/pure_win.json`。
4. **可選 `--entity-attention` 跨實體注意力編碼器**（`python-env/src/joker_env/encoder.py`）：
   - 2 層 Pre-LN SDPA Self-Attention，涵蓋全域 `[CTX]` 與各槽位實體（`joker`、`shop`、`pack`、`consumable`、`hand`），相容 CUDA Graph 並通過 compact/full 一致性單元測試。

## 2. 歷史進展與設定比較

![歷史 Stage-2/3 訓練曲線](figures/progress_v070_curves.png)

| 階段／實驗 | 引擎 | 設定與關鍵改動 | 已記錄勝率（95% CI） | 平均 Ante | Ante≥2 | Ante≥3 |
|---|---|---|---:|---:|---:|---:|
| `v060_silu_2x256_1B`（1B 基準） | `0.6.0` | 預設 shaping、`γ=0.99` | 19.7% | 6.069 | 94.0% | 89.6% |
| `s2_default_arch5`（150M 參考組） | `0.6.0` | 預設 shaping、`LR=1e-4`、存檔重開 | 25.0% | 6.403 | 95.8% | 92.2% |
| `s2_purewin_arch5`（200M） | `0.6.0` | `pure_win.json`、存檔重開 | 28.6% | 5.881 | 88.4% | 82.8% |
| `s2_terminal_arch5`（150M） | `0.6.0` | `terminal_focus.json`、存檔重開 | 32.3% | 6.617 | 95.0% | 92.2% |
| **`s2_terminal_fresh`（150M）** | **`0.6.0`** | **`terminal_focus.json`、全新開局** | **37.2%** | 6.571 | 94.1% | 91.1% |
| 引擎 0.7.0 Zero-Shot（+0M） | `0.7.0` | 直接載入 `s2_terminal_fresh` 權重 | **47.9%** | 7.012 | — | — |
| `v070_s2_g990_200M`（200M 參考組） | `0.7.0` | `terminal_focus`、**`γ=0.99`**、`LR=5e-5` | 52.3% `[49.3, 55.4]` | 7.182 | 97.1% | 95.2% |
| `v070_s2_g995_400M`（350M） | `0.7.0` | `terminal_focus`、**`γ=0.995`**、`LR=5e-5` | **63.6%** `[60.6, 66.5]` | 7.241 | 97.6% | 95.0% |
| **`v070_s3_polish_200M`（100M）** | **`0.7.0`** | **`terminal_focus`、`γ=0.997`、`LR=2e-5`** | **69.7%** `[66.8, 72.5]` | **7.373** | **98.2%** | **96.0%** |

**比較限制：** 0.6 的 1B 基準使用隨機策略評估，後續 Stage-2／0.7 表列結果使用確定性策略。基準與 0.6 Stage-2 的實際局數為 1,000，0.7 零訓練移轉與訓練評估為 1,024。跨引擎還改變了 `PLAY_BEST` 的行為，因此這張表是歷史進展紀錄。

**37.2% vs 25.0%** 並非只改獎勵：`s2_terminal_fresh` 使用全新開局與 **60** 輪 critic warmup；`s2_default_arch5` 使用 Ante≥5 存檔重開與 **30** 輪 warmup。即使比較同樣存檔重開的 **32.3% vs 25.0%**，warmup 長度也不同。見 [Stage-2 設定紀錄](../results/2026-12-13_stage2_v060.json)。

200M 步的 **61.2% vs 52.3%** 是觀察到的 **+8.9 個百分點**，不能單獨歸因於 `γ`。`γ=0.995` 使用 **80** 輪 warmup、規劃 **400M 步**；`γ=0.99` 為 **40** 輪、**200M 步**，Cosine entropy schedule 又取決於總步數。這些結果適合用來設計後續匹配設定的實驗，尚不足以確定單一因果。

## 3. 四組評估種子（實際共 4,096 局）

以下以四個牌局種子序列評估同一個 `v070_s3_polish_200M/ckpt_100007936.pt`。每組確定性評估實際都是 **1,024 局**；隨機策略另列，不包含於合計。多組評估能提供牌局變異的證據，但不能證明完全沒有記憶或過擬合，也不能取代不同訓練種子的重複實驗。

| 評估種子 | 策略模式 | 勝局／局數 | 勝率（Wilson 95% CI） | 平均 Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|---:|
| `20261211` | 確定性 | 714 / 1,024 | 69.7266% [66.8, 72.5] | 7.373 | 98.2% | 96.0% |
| `42` | 確定性 | 698 / 1,024 | 68.1641% [65.2, 70.9] | 7.340 | 97.9% | 95.4% |
| `999999` | 確定性 | 695 / 1,024 | 67.8711% [64.9, 70.7] | 7.402 | 98.2% | 96.6% |
| `7777777` | 確定性 | 686 / 1,024 | 66.9922% [64.1, 69.8] | 7.422 | 98.4% | 96.8% |
| **確定性合計** | **確定性** | **2,793 / 4,096** | **68.1884766% ≈ 68.19%** | **7.384** | **98.2%** | **96.2%** |
| `20261211` | 隨機（另列） | 669 / 1,024 | 65.3320% [62.4, 68.2] | 7.262 | 97.4% | 95.4% |

合計勝率由 **2,793 / 4,096** 計算，不對四捨五入後的各列百分比取平均。實驗數值保留不變；舊 commit 或發布圖仍可能顯示名義上的「4,000 局」。

## 4. 冠軍 AI 行為與 Boss 致死率分析（1,024 局）

![Boss 致死率劇降對比](figures/boss_hazard_v070_champion.png)

![逐關陣亡率曲線](figures/hazard_by_blind_v070_champion.png)

- **觀察到的開局存活與決戰結果**：Ante 1 Small Blind 陣亡率 **0/1,024（0.0%）**；**809/1,024（79.0%）** 挺進 Ante 8 Boss，且 **714/809（88.3%）** 成功通關。
- **觀察到的 Boss 陣亡率（0.6.0 1B → 0.7.0 策略；描述性比較）**：
  - **Violet Vessel**：87.2% → **36.4%**（−50.8 個百分點）
  - **Crimson Heart**：53.7% → **20.2%**（−33.5 個百分點）
  - **Amber Acorn**：44.3% → **12.3%**（−32.0 個百分點）
  - **Verdant Leaf**：43.2% → **3.5%**（−39.7 個百分點）
  - **The Needle**：36.1% → **9.3%** · **The Wall**：27.6% → **5.1%** · **The Mouth**：25.3% → **7.8%** · **The Eye**：19.7% → **4.3%** · **The Ox**：18.2% → **4.2%**
- **主動刷店與乘算收尾陣容**：每局主動刷店 **15.02 次**（佔總動作 `7.59%`）、買入 **7.93 張 Joker**、使用 **7.59 張消耗品**、買入 **2.63 張 Voucher**。懂得賣出過渡牌（**Ice Cream** ×204、**Chaos the Clown** ×179、**Swashbuckler** ×174、**Golden Joker** ×137）轉型乘算／成長收尾陣容：**Green Joker**（290 勝場持有）、**Banner**（263）、**Bull**（195）、**Abstract Joker**（184）、**Ramen**（177）、**Bootstraps**（174）、**Throwback**（171，搭配勝場平均跳關 4.46 次）、**Card Sharp**（155，搭配 45.6% 對子與 **Mercury** ×1,409），經濟面靠 **The Hermit**（×1,084）、**Temperance**（×956）與 **Grabber**（375）／**Overstock**（310）／**Director's Cut**（308）支撐。

## 5. 重現指令與 Hugging Face Hub 封存

0.7 發布當時的封存紀錄包含 311 筆校驗碼。Checkpoint、`.safetensors` 權重、訓練 log、評估、診斷與圖表仍可在 [`Soane/joker-guide-checkpoints`](https://huggingface.co/Soane/joker-guide-checkpoints) 取得；311 是歷史清單筆數，不是目前整個倉庫的檔案數。

- **冠軍單檔權重**：`v070_stage2_stage3/v070_s3_polish_200M/model.safetensors`（`sha256: 2402a9191969cf624ee851866150f12cc8945cd8070f2881e077b25e757a8ae3`）
- **冠軍完整 checkpoint**：`v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt`

此歷史版本請使用新目錄，現行 `main` 的動作遮罩已不同。以下固定 v0.7.0 程式 commit 與包含完整 checkpoint 的不可變 Hub revision。

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v070
cd joker-guide-v070
git checkout --detach d51269e2724679002f55e075445c575963b57c71
python -m pip install -e ./python-env
python -m pip install maturin huggingface_hub safetensors
cd rust-engine/py
maturin build --release --out ../../dist/v070-wheels
cd ../..
python -m pip install --force-reinstall dist/v070-wheels/joker_core-*.whl

python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    "Soane/joker-guide-checkpoints",
    "v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt",
    revision="5336360fb26573343978084466a6daa59595b00b",
    local_dir="checkpoints",
)
PY

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt \
  --episodes 1024 --n-envs 256 --deck red --stake white \
  --seed 20261211 --deterministic
```

[封存的 0.7 執行腳本](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v070_stage2_stage3/run_v070.sh)以 `--episodes 1000 --n-envs 256 --seed 20261211 --deterministic` 評估 checkpoint。收集器向上取整為每個環境四局，共 **1,024 局**；上方明確指定 1,024 局的指令具有相同配額。該腳本沒有後來的四種子迴圈；多種子 JSON 記錄了種子及實際局數，但沒有另存其環境數。因此以此範例執行其他種子值，是一個明確指定的新評估設定，不額外宣稱已找到當時所有指令的來源證據。

移除 `--deterministic` 可另做隨機策略評估，並應分開回報。每次紀錄請保留引擎、checkpoint 雜湊、環境數、種子、裝置與軟體版本。

### 選用：已記錄的 Stage-2 訓練設定

以下執行 `γ=0.995`、400M 步的 Stage-2 設定，不包含後續 Stage-3 精修。請使用尚未有 checkpoint 的輸出目錄，否則訓練器會自動從 `ckpt_latest.pt` 接續；重新訓練可能產生不同權重與成績。

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    "Soane/joker-guide-checkpoints",
    "v060_stage2/s2_terminal_fresh/ckpt_150011904.pt",
    revision="5336360fb26573343978084466a6daa59595b00b",
    local_dir="checkpoints",
)
PY

PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy --seed 0 \
  --init-weights checkpoints/v060_stage2/s2_terminal_fresh/ckpt_150011904.pt \
  --reward-config configs/reward/terminal_focus.json \
  --gamma 0.995 --learning-rate 5e-5 --ent-coef 0.02 --ent-final 0.008 --critic-warmup-iters 80 \
  --timesteps 400000000 --save-interval 50000000 --out runs/v070_s2_g995
```
