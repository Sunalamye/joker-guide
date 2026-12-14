# Joker Guide 引擎 0.3.1：訓練加速與調整實驗紀錄

2026-12-12 · 資料：`results/`

> **歷史紀錄：本頁僅描述引擎 0.3.1 的實驗。** 目前已發布版本為 0.9.0；最新載入方式、各 checkpoint 評估與限制請見 [0.9 發布說明](RELEASE_0.9.0.zh-TW.md)、[研究總紀錄](RESEARCH_LOG.md) 與 [評估協定](EVALUATION.md)。本頁的 76 維遮罩、早期勝率與 T4 速度結論均屬當時版本。

## 摘要

在單張 T4 上，引擎 0.3.1 的 PPO 訓練已經到了硬體上限：六項不改數學的優化沒有一項讓端到端變快；改變網路的設定雖然快了 14–31%，但在同樣的訓練時間內學到的沒有更多。真正限制成績的是「出牌選牌」：1,000 局中有 34% 死在第一個 Small Blind。

- **引擎 0.2 → 0.3.1**：規則對照遊戲原始碼稽核後，端到端從 181k 降到約 128k 步/秒（同一台機器）；主因是網路輸入寬了 2.5 倍。相對 SB3 仍快 178 倍。
- **系統層**：Rust 記憶體配置優化讓純環境快 11%，但環境本來就和 GPU 重疊；合併 GEMM、整個 epoch 錄成 CUDA Graph 都是 0%；value 事後計算反而 −5%。
- **消融（每種 3 個 seed）**：共用骨幹 + 只算相關頭快 31%，但 1 億步時平均 ante 1.29，基準 1.73；按時間只在約 10 分鐘時打平。batch 4096 快 14% 但學習沒有變好。
- **方法教訓**：5,000 萬步時各設定幾乎無法區分，差異在 5,000 萬步後才出現，所以短訓練的比較會誤導。
- **第一個 0.3.1 結果**（1 億步，3 個 seed）：平均 ante 1.63–1.81，勝率 0–0.1%。

## 背景與實驗設定

Joker Guide 是 Balatro 的強化學習專案：遊戲規則寫在 Rust 引擎裡，訓練在 Python 端進行。這份紀錄涵蓋 2026-12-12 在引擎 0.3.1 上做的所有速度與學習實驗。

**系統架構**

- 引擎：Rust，以 PyO3 擴充模組 `joker_core` 在同一個行程內執行（rayon 多執行緒、釋放 GIL），獎勵也在 Rust 端計算。
- 訓練器：`fast_ppo.py`，自寫的 PyTorch PPO（語義同 SB3 MaskablePPO），使用 CUDA Graph、FP16、Inductor 融合、CPU/GPU 雙緩衝。
- 觀測：完整 4,247 維，緊湊版 520 維；編碼器輸出 1,701 維。
- 動作：MultiDiscrete 23 個頭，action mask 76 維。
- 網路：policy 與 value 各一個 MLP `512-512-256`（Tanh）。

**硬體**：Google Colab T4 High-RAM（Tesla T4 16 GB；4 核 8 緒 Xeon 2.0 GHz）。滿載時觀察到 SM 時脈約 1,125 MHz（滿速 1,590 MHz）、功耗 62 W（上限 70 W）、溫度 77°C，也就是說 GPU 受散熱與功耗限制。

**訓練設定（基準）**

| 參數 | 值 |
| --- | --- |
| 牌組 / 難度 | Red Deck / White Stake |
| 環境數 × rollout 長度 | 1024 × 16（每輪 16,384 個樣本） |
| minibatch / epoch | 2,048 / 3（每輪 24 次梯度更新） |
| gamma / GAE lambda | 0.99 / 0.95 |
| 熵係數 | 0.06 → 0.025（線性衰減） |
| 獎勵 | v10.1 預設設定 |

**評估協定（JG-Eval v1）**：Red / White、1,000 局（100 個環境 × 每個恰好 10 局）、固定 seed 20261211、隨機取樣策略。報告勝率（Wilson 95% 信賴區間）、平均 ante、到達 Ante 2 / Ante 3 的比例。評估一律從 Ante 1 開局，訓練不使用這組 seed。

## 引擎 0.2 → 0.3.1：變得更忠實，也變慢約 30%

引擎 0.3 是對照遊戲 1.0.1o 原始碼逐項稽核後的版本：共列 393 項，其中 257 項（錯誤 202、缺少 47、自創 8）已全部修正。0.3.1 另修了一個獎勵錯誤：免費的商店 Joker 與卡包被當成「買失敗」。規則變得正確，但每一步要算的東西也變多了。

同一台 T4 High-RAM 上、同一天重新量兩個版本：

| 項目 | 引擎 0.2（`30ec4a5`） | 引擎 0.3.1 |
| --- | --- | --- |
| fast\_ppo 端到端（環境步/秒） | 181,299 | 125,600–132,000 |
| SB3 MaskablePPO，gRPC，64 環境 × 256 步 | 1,195 | 731 |
| fast\_ppo 相對 SB3 | 152× | 178× |
| 只跑 Rust 環境（1024 環境、8 執行緒） | 117 萬 | 78 萬 |
| 每輪 16k 樣本：rollout / PPO 更新 | 36 / 54 ms | 40–42 / 82–87 ms |
| 編碼器輸出（網路第一層輸入） | 690 | 1,701 |
| 單核單步：規則 / 完整觀測 | 0.83 / 1.03 µs | 2.17 / 8.24 µs |
| 最佳牌型判定 | 471 ns | 582 ns |

變慢的原因有三個：

1. **網路第一層的輸入寬了 2.5 倍。** 商店、卡包裡的牌、消耗品都進了觀測。第一層 `1701→512` 佔 MLP 參數的 68%，PPO 更新又受 GPU 限制，所以更新從 54 ms 變成 82–87 ms。
2. **規則每步做得更多。** 照遊戲順序的 f64 計分、每張 Joker 的真實效果、卡包變成獨立階段，單步規則時間從 0.83 µs 變 2.17 µs。
3. **緊湊觀測從 232 個值變成 520 個。**

Rust 環境（每秒 78 萬步）比端到端快 6 倍，而且和 GPU 推論重疊，所以不是瓶頸。

## 系統層加速（不改數學）：單張 T4 已經到頂

六項不改變演算法的優化都在 T4 上實測過，沒有一項讓端到端速度明顯變快；其中一項反而慢了 5%。每項都用相同指令跑 1,200 萬步，至少 2 次。

| 優化 | 預期 | 實測（端到端） | 處理 |
| --- | --- | --- | --- |
| Rust 只在牌局結束時才配置最後的觀測；快速路徑不寫用不到的 EnvInfo | 減少每步的記憶體配置 | 純環境快 11%（70 萬 → 78 萬步/秒）；端到端不變 | 保留 |
| rollout 時去掉 4 次多餘的 GPU 張量複製 | 少 128 次 kernel 啟動 | 量不出差別 | 保留 |
| policy／value 第一層合成一個 GEMM（參數不變） | 少讀一次輸入 | 129.9k 比 130.0k，沒有差別 | 撤掉 |
| `--epoch-graph`（整個 epoch 錄成一個 CUDA Graph） | 同步從 24 次減為 3 次 | 131.0k，沒有差別 | 不採用 |
| 拆掉動作頭的 padding（23 × 17） | 分佈計算減少約 5 倍 | profiler：分佈只佔更新時間約 4% | 不值得改 |
| rollout 只算 policy，value 事後一次大批計算 | 外部分析估 +8–12% | 121k 比 127k，**慢 5%** | 撤掉 |

**更新時間花在哪裡**（profiler，每個 2,048 筆的 minibatch 約 3.0 ms）：

- GEMM 約 37%
- fused Adam 約 11%（受記憶體頻寬限制）
- embedding 反向傳播約 10%
- 遮罩分佈的 log-softmax 約 4%
- 其餘是逐元素運算

**解讀**：

- 更新是 GPU 算力與頻寬受限，rollout 的 40 ms 也不是 GPU 計算受限（只算 policy 並沒有讓它變短）。
- 系統層已經沒有空間，要再快只能讓網路變小或改變更新方式，而這兩者都會影響學習，必須用多個 seed 驗證。

## 網路與更新方式消融：更快的設定都沒有更早達到同樣成績

三個會改變學習的選項分兩輪測試，每種 3 個 seed。比較的是「花同樣訓練時間能學到多少」，不只是每秒步數。

- `--shared-trunk`：policy 與 value 共用同一個 MLP。
- `--relevant-heads`：只把這個動作用到的動作頭計入 log-prob 與熵。
- `--batch-size 4096`：每輪梯度更新從 24 次減為 12 次。

### 第一輪：5,000 萬步

| 設定 | 每秒步數 | 每輪更新 | 平均 ante（3 個 seed） | 平均 |
| --- | --- | --- | --- | --- |
| 基準 | 121k | 92 ms | 1.158 / 1.160 / 1.253 | 1.190 |
| 共用骨幹 | 156k（+28%） | 65 ms | 1.172 / 1.213 / 1.223 | 1.203 |
| batch 4096 | 138k（+14%） | 77 ms | 1.166 / 1.176 / 1.170 | 1.171 |
| 只算相關頭 | 123k | 93 ms | 1.580 / 1.198 / 1.169 | 1.316 |

這一輪的程式版本把 value 放到 rollout 後計算，比 main 慢約 5%，四種設定都一樣。看起來共用骨幹「一樣好又更快」，只算相關頭有一個 seed 特別早突破。

### 第二輪：1 億步，每 2,500 萬步評估一次

把兩個看起來最有利的選項合起來（共用骨幹 + 只算相關頭），跟基準比到 1 億步：

| 設定 | 步數 | 訓練時間（分鐘） | 平均 ante（seed 平均） | 最低–最高 | seed |
|---|---|---|---|---|---|
| 基準 | 25M | 3.2 | 1.065 | 1.061–1.069 | 1,2 |
| 基準 | 50M | 6.4 | 1.126 | 1.126–1.126 | 1,2 |
| 基準 | 75M | 9.6 | 1.312 | 1.239–1.385 | 1,2 |
| 基準 | 100M | 12.9 | 1.728 | 1.633–1.809 | 0,1,2 |
| 共用骨幹 + 只算相關頭 | 25M | 2.5 | 1.06 | 1.05–1.066 | 0,1,2 |
| 共用骨幹 + 只算相關頭 | 50M | 4.9 | 1.118 | 1.098–1.136 | 0,1,2 |
| 共用骨幹 + 只算相關頭 | 75M | 7.4 | 1.17 | 1.133–1.224 | 0,1,2 |
| 共用骨幹 + 只算相關頭 | 100M | 9.8 | 1.289 | 1.264–1.302 | 0,1,2 |

資料：`results/2026-12-12_ablation_100M.json`。

- **速度**：169k 對 130k 步/秒（+31%），每輪更新 57 ms 對 84 ms。
- **前 5,000 萬步幾乎相同**（1.118 對 1.126），之後基準加速學習，共用版沒有。
- **按時間看**：約 10 分鐘時兩者打平（共用版 9.8 分鐘 1.29；基準 9.6 分鐘 1.31），之後基準領先：12.9 分鐘時 1.73，共用版要再跑多久仍未知。
- **方法教訓**：5,000 萬步的比較會誤導。引擎 0.3.1 的學習曲線在 5,000 萬步後才分開，評估至少要到 1 億步。

共用骨幹與只算相關頭仍保留為選項，預設關閉。兩者各自對學習的影響還沒有分開測過。

## 學習瓶頸：第一個 Small Blind 就死掉 34%

平均 ante 會被長尾拉扯，所以改看每一關的條件陣亡率：死在這一關的局數／活到這一關的局數（`diagnose_losses.py` 的 `hazard_by_ante_blind`）。

| 關卡 | 活到這關 | 死在這關 | 條件陣亡率 |
|---|---|---|---|
| ante 1 small | 1000 | 339 | 34% |
| ante 1 big | 661 | 218 | 33% |
| ante 1 boss | 443 | 102 | 23% |
| ante 2 small | 341 | 27 | 8% |
| ante 2 big | 314 | 28 | 9% |
| ante 2 boss | 286 | 53 | 19% |
| ante 3 small | 233 | 15 | 6% |
| ante 3 big | 218 | 16 | 7% |
| ante 3 boss | 202 | 50 | 25% |
| ante 4 small | 152 | 14 | 9% |
| ante 4 big | 138 | 26 | 19% |
| ante 4 boss | 112 | 46 | 41% |
| ante 5 small | 66 | 7 | 11% |
| ante 5 big | 59 | 25 | 42% |
| ante 5 boss | 34 | 22 | 65% |
| ante 6 small | 12 | 2 | 17% |
| ante 6 big | 10 | 2 | 20% |
| ante 6 boss | 8 | 5 | 63% |
| ante 7 small | 3 | 0 | 0% |
| ante 7 big | 3 | 1 | 33% |
| ante 7 boss | 2 | 2 | 100% |

資料：`scripts/diagnose_losses.py`，1 億步 checkpoint（`results/2026-12-12_v031_red_white_s0.json`），1,000 局。

- **Ante 1 是主要關卡。** 1,000 局中有 659 局死在 Ante 1。這些局平均只拿到目標分數的 68%，出牌次數用光，剩下 0.2 次棄牌，手上平均 0.65 張 Joker。
- **死因是出牌選牌，不是商店。** 第一個 Small Blind 的目標只有 300 分，這時還沒有商店。觀測只給每張牌的點數與花色，以及「已選牌」的牌型，沒有告訴網路哪些牌能組成最好的牌型；12 個選牌頭又是各自取樣。
- **過了 Ante 1，Small 與 Big Blind 的陣亡率降到 6–19%**，但 Boss 在 Ante 4–5 又升到 41–65%。
- 1,000 局都沒有贏。

## 尚未測試的候選方法

下表收錄外部分析提出、但還沒在本專案驗證的方法，依「改動成本低、預期效益高」排序。凡是會改變學習的方法，都必須用至少 3 個 seed、以「達到目標成績的總時間」比較；評估一律維持 JG-Eval v1 從 Ante 1 開局。

| 優先 | 方法 | 類型 | 預期效果 | 主要風險 |
| --- | --- | --- | --- | --- |
| 1 | 每張手牌加上牌型輔助特徵（同點數張數、同花色張數、是否屬於最佳牌型），或一個「選最佳牌型」的巨集動作 | 觀測／動作 | 直接處理 Ante 1 的出牌瓶頸（見陣亡率） | 改變觀測版面，需要新的引擎版本 |
| 2 | 熵係數重調（舊引擎上 0.01 → 0.001 是最好的一次，勝率 1.9%；0.3.1 的預設 0.06 → 0.025 還沒測過） | 超參數 | 只改一個旗標，可能直接改善學習 | 熵太低可能過早收斂 |
| 3 | Deep Sets／EmbeddingBag 編碼商店、卡包、消耗品等集合；縮小 embedding | 表徵 | 網路輸入 1,701 → 約 700，更新時間接近 0.2 | 需多 seed 驗證學習 |
| 4 | Value 損失改 Huber，或分類式 value head（HL-Gauss） | 損失 | 重尾回報下 critic 更穩 | 低 |
| 5 | 獎勵尺度改用分位數縮放或 symlog（取代 Welford） | 正規化 | 不受極端贏局干擾 | 低 |
| 6 | `n_epochs` 2、網路縮窄 256、Tanh 換 ReLU／SiLU | 更新幾何 | 更新時間 −30% 以上 | 可能降低樣本效率 |
| 7 | 菁英軌跡重練（Self-Imitation Learning） | 資料重用 | 罕見好局不被沖掉 | 偏離 on-policy |
| 8 | 從高 Ante 快照重開（Go-Explore／多層分裂，利用 Rust 狀態可複製） | 資料流 | 高 Ante 樣本 5–20 倍 | 訓練分佈偏移；評估必須從 Ante 1 |
| 9 | 依 advantage 固定配額抽半數樣本更新，乘反機率權重 | 抽樣 | 更新時間減半 | 偏差與 CUDA Graph 固定形狀 |
| 10 | 成對環境共用 seed（CRN）、優先重播 seed（PLR）、依階段分層抽樣、Kish ESS 提早停止 | 變異數縮減 | 降低梯度變異 | 研究性質；PLR 有背牌風險 |
| 11 | 非同步 PPO（APPO + V-trace）、QMC、DPP、雙重穩健估計 | 架構／統計 | 單張 T4 上預期 15–20% 或更少 | 實作成本高 |
| — | 換更快的 GPU（L4、A100） | 硬體 | 直到 Rust 環境的 78 萬步/秒上限 | 花費 |

## 結論、限制與下一步

要讓訓練更有效率，接下來應該處理出牌選牌的表徵，而不是繼續追每秒步數。

**結論**

1. 單張 T4 的系統層優化已經用盡；GPU 滿載時還會因散熱與功耗降頻。
2. 只看每秒步數會誤導：快 31% 的設定在 1 億步時反而落後。比較應以「達到目標成績的訓練時間」為準，而且至少訓練到 1 億步。
3. 1 億步的策略有三分之二死在 Ante 1，而且大多是分數不夠；觀測沒有告訴網路哪些牌能組成好牌型。

**限制**

- 所有數字來自模擬器，還沒有在實際遊戲中重播驗證。
- 每種設定 3 個 seed，信賴區間仍寬；基準的 25–75M 點只有 2 個 seed。
- 「共用骨幹」與「只算相關頭」在第二輪是合在一起測的，各自的影響還沒有分開。
- 訓練時間不含 torch.compile 的編譯時間（約 1–2 分鐘）。

**下一步（依優先順序）**

1. 引擎 0.4 加入手牌輔助特徵（每張牌的同點數張數、同花色張數、是否屬於最佳牌型），用 1 億步 × 3 seed 與 0.3.1 比較 Ante 1 陣亡率。
2. 熵係數重調：在 0.3.1 上用 1 億步 × 3 seed 測 0.01 → 0.001（舊引擎上最好的一次），對照預設 0.06 → 0.025。只改一個旗標，成本最低。
3. Deep Sets 編碼商店、卡包、消耗品，把網路輸入降到約 700，同時取回速度。
4. 分開測共用骨幹與只算相關頭，並試 Huber value 損失與分位數獎勵縮放。
5. 在 L4 或 A100 上重量速度，確認換卡的實際收益。

## 重現方式、程式版本與資料檔

程式碼在 [Sunalamye/joker-guide](https://github.com/Sunalamye/joker-guide)。每次訓練的指令、commit、評估 JSON 都另存一份小摘要在 `results/`。

| 實驗 | commit | 摘要檔 |
| --- | --- | --- |
| 第一次 0.3.1 訓練（1 億步，seed 0） | `ecc411e` | `results/2026-12-12_v031_red_white_s0.json` |
| 速度 A/B（引擎 0.2 對 0.3.1） | `30ec4a5` 對 `16b537e` | README「訓練速度」一節 |
| 第一輪消融（5,000 萬步 × 4 種 × 3 seed） | `068a0d1` | `results/2026-12-12_ablation_50M.json` |
| 第二輪消融（1 億步） | `cbc58d3` | `results/2026-12-12_ablation_100M.json` |

**重現一次訓練**（基準；其他設定在後面加 `--shared-trunk`、`--relevant-heads` 或改 `--batch-size 4096`）：

```bash
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white --seed 0 \
  --n-envs 1024 --n-steps 16 --batch-size 2048 --n-epochs 3 --net-arch 512 512 256 \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy \
  --timesteps 100000000 --out runs/x
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast runs/x/ckpt_latest.pt --deck red --stake white
PYTHONPATH=python-env/src python scripts/diagnose_losses.py --fast runs/x/ckpt_latest.pt --episodes 1000
```

**速度量測**：`scripts/env_throughput.py`（純環境）、`examples/step_profile`、`examples/hand_bench`（單核）、`scripts/update_profile.py`（更新的 kernel 分解）。

**資料保存**：checkpoint、訓練紀錄（含 TensorBoard）、評估 JSON 都從 Colab 複製出來並核對過 sha256，才刪掉執行環境。摘要檔內有每個壓縮檔的 sha256。

## 參考文獻

實驗設計與方法

1. Schulman et al. *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
2. Agarwal et al. *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021. [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)（多 seed 比較的方法）
3. Huang et al. *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms.* [arXiv:2006.14171](https://arxiv.org/abs/2006.14171)

候選方法（外部分析引用，尚未在本專案驗證）

4. Zaheer et al. *Deep Sets.* [arXiv:1703.06114](https://arxiv.org/abs/1703.06114)
5. Cobbe et al. *Phasic Policy Gradient.* [arXiv:2009.04416](https://arxiv.org/abs/2009.04416)
6. Petrenko et al. *Sample Factory.* [arXiv:2006.11751](https://arxiv.org/abs/2006.11751)
7. Espeholt et al. *IMPALA (V-trace).* [arXiv:1802.01561](https://arxiv.org/abs/1802.01561)
8. McCandlish et al. *An Empirical Model of Large-Batch Training.* [arXiv:1812.06162](https://arxiv.org/abs/1812.06162)
9. Katharopoulos & Fleuret. *Not All Samples Are Created Equal.* [arXiv:1803.00942](https://arxiv.org/abs/1803.00942)
10. Jiang et al. *Prioritized Level Replay.* [arXiv:2010.03934](https://arxiv.org/abs/2010.03934)
11. van Hasselt et al. *Learning values across many orders of magnitude (PopArt).* [arXiv:1602.07714](https://arxiv.org/abs/1602.07714)
12. Hafner et al. *DreamerV3*（symlog）. [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
13. Ecoffet et al. *Go-Explore.* [arXiv:1901.10995](https://arxiv.org/abs/1901.10995)
14. Oh et al. *Self-Imitation Learning.* [arXiv:1806.05635](https://arxiv.org/abs/1806.05635)
15. Farebrother et al. *Stop Regressing (HL-Gauss).* [arXiv:2403.03950](https://arxiv.org/abs/2403.03950)
16. Suarez. *PufferLib.* [arXiv:2406.12905](https://arxiv.org/abs/2406.12905)
17. NVlabs. [tiny-cuda-nn](https://github.com/nvlabs/tiny-cuda-nn)

本專案文件：[README](https://github.com/Sunalamye/joker-guide/blob/main/README.md)、[AUDIT\_FULL.md](https://github.com/Sunalamye/joker-guide/blob/main/docs/AUDIT_FULL.md)、[EVALUATION.md](https://github.com/Sunalamye/joker-guide/blob/main/docs/EVALUATION.md)、[MUTATION\_TESTING.md](https://github.com/Sunalamye/joker-guide/blob/main/docs/MUTATION_TESTING.md)。
