# Joker Guide — 開發參考（Engine 0.9.0）

目前 main 與已發布標籤 `v0.9.0` 的引擎版本為 **0.9.0**；版本以 [`rust-engine/src/lib.rs`](rust-engine/src/lib.rs) 的 `ENGINE_VERSION` 為準。Python／Cargo 套件的 `0.1.0` metadata 不是遊戲引擎版本。安裝見 [INSTALL.md](INSTALL.md)，模型與重現設定見 [0.9.0 發布說明](docs/RELEASE_0.9.0.zh-TW.md)，完整介面見 [技術參考](docs/REFERENCE.zh-TW.md)。

## Quick Reference

以下指令從專案根目錄執行；先完成安裝並啟用虛擬環境。

```bash
# 檢查 Python 擴充模組與目前原始碼的引擎版本
python -c "import joker_core; from joker_env.obs_schema import ENGINE_VERSION; print(joker_core.ENGINE_VERSION, ENGINE_VERSION)"

# 高速訓練器的完整參數（PyO3 + Rust reward；CUDA 最佳化可依硬體選用）
python -m joker_env.fast_ppo --help

# 舊 gRPC + SB3 路徑的簡短訓練範例
./train.sh 4 --timesteps 100000

# Rust / Python 測試
cargo test --release --lib --manifest-path rust-engine/Cargo.toml
PYTHONPATH=python-env/src pytest python-env/tests/

# 重新生成觀測規格與 proto
python scripts/gen_obs_schema.py --check
PYTHON_BIN=python ./scripts/gen_proto.sh
```

## Architecture Overview

遊戲規則在 Rust，策略與 PPO 更新在 Python。三個後端共用遊戲引擎，但獎勵的執行位置不同：

| 路徑 | 遊戲引擎 | RL 獎勵 | 訓練入口 |
|---|---|---|---|
| `pyo3`（高速路徑） | 同行程 `joker_core.BatchEnv`，rayon 平行環境、釋放 GIL | `rust-engine/src/reward.rs` | `fast_ppo.py`；可選 CUDA Graph、FP16、Inductor、雙緩衝與 zero-copy |
| `pyo3-pyreward` | 同行程 `joker_core` | `python-env/src/joker_env/reward.py` | `fast_ppo.py`，供比較／診斷 |
| `grpc`（原始路徑） | 獨立 `joker_env` 伺服器 | Python `reward.py`；gRPC `StepResponse.reward` 本身為 0 | `train_sb3.py`、`train.sh`，或 `fast_ppo --backend grpc` |

Rust 與 Python 各有一份 `RewardCalculator`，對拍測試檢查兩者一致；共用設定是 [`configs/reward/`](configs/reward/)。不得把 gRPC 的 `reward = 0.0` 推廣為「所有 Rust 路徑都不算獎勵」。

---

## Claude 開發指南

### 代碼風格

- **Rust**: 遵循 `cargo fmt` 格式
- **Python**: 遵循 PEP 8，使用 black formatter
- 中文註釋用於業務邏輯，英文用於 API 文件

### Commit 規範

- `feat`: 新功能
- `fix`: 修復錯誤
- `docs`: 文件更新
- `refactor`: 重構

### 測試要求

- Rust 變更需通過 `cargo test`
- 獎勵函數變更需通過 `pytest tests/`

### 禁止操作

- 不可直接修改 `.proto` 而不更新 Rust/Python 兩端
- 不可移除 EnvInfo 欄位（會破壞訓練兼容性）
- 不可修改 `reward.py` 中的版本號而不更新相應邏輯

---

## 程式來源與責任

| 來源 | 責任 |
|---|---|
| [`rust-engine/src/game/`](rust-engine/src/game/) | 卡牌、牌型、Joker、Blind、牌組、難度、商店、Voucher、消耗品與 Tag 規則 |
| [`rust-engine/src/service/state.rs`](rust-engine/src/service/state.rs) | 遊戲狀態；一般模式與 Endless 模式 |
| [`rust-engine/src/service/step.rs`](rust-engine/src/service/step.rs) | 狀態轉移、動作執行與終止條件 |
| [`rust-engine/src/service/play_best.rs`](rust-engine/src/service/play_best.rs) | `PLAY_BEST` 候選選擇、Joker 排序、`DISCARD_BEST` 與 smart consumable 選牌 |
| [`rust-engine/src/service/observation.rs`](rust-engine/src/service/observation.rs) / [`action_mask.rs`](rust-engine/src/service/action_mask.rs) | 觀測與合法動作遮罩 |
| [`rust-engine/src/service/info.rs`](rust-engine/src/service/info.rs) / [`proto/joker_guide.proto`](proto/joker_guide.proto) | `EnvInfo` 建構與通訊欄位 |
| [`rust-engine/py/src/lib.rs`](rust-engine/py/src/lib.rs) | PyO3 批次環境、Rust reward、快照與 zero-copy 介面 |
| [`python-env/src/joker_env/fast_ppo.py`](python-env/src/joker_env/fast_ppo.py) | PPO、網路、正規化、CUDA 路徑、checkpoint 載入與儲存 |
| [`python-env/src/joker_env/methods.py`](python-env/src/joker_env/methods.py) | 選用的價值頭、抽樣與輔助學習方法 |
| [`python-env/src/joker_env/train_sb3.py`](python-env/src/joker_env/train_sb3.py) | 原始 SB3 MaskablePPO 路徑 |

`EnvInfo` 包含分數／金錢 delta、牌型與 Joker 貢獻、Boss、購買成功種類等獎勵所需資訊。欄位定義以 proto 與 `info.rs` 為準，避免在文件中維護另一份不完整的 proto。

## 獎勵與正規化

### 設定來源

獎勵邏輯以 [`reward.py`](python-env/src/joker_env/reward.py) 與 [`reward.rs`](rust-engine/src/reward.rs) 為準。`v10.1` 等獎勵設計版本與 Engine `0.9.0` 是不同版本序列；各通道範圍會受設定與狀態影響，不能把早期 shaping 表當作所有已發布模型的獎勵。

| 設定 | 內容與用途 |
|---|---|
| [`default.json`](configs/reward/default.json) | `RewardConfig` 預設值與完整 shaping；沒有指定設定時採用此行為 |
| [`terminal_focus.json`](configs/reward/terminal_focus.json) | 勝利 +10、失敗 −1；Blind／Ante 通道縮放為 0.1，其他 shaping 關閉；用於歷史 Stage-2/3、0.8 微調與 0.9 White／Gold terminal 訓練 |
| [`endless_climb.json`](configs/reward/endless_climb.json) | 0.9 Endless 設定：勝利 +20、失敗 −1，Blind／Ante 通道縮放 0.3／2.0，其餘 shaping 關閉；設定本身不會啟用 Endless 模式 |
| [`gold_climb.json`](configs/reward/gold_climb.json) | 0.9 Gold climb 設定：勝利 +15、失敗 −1，Blind／Ante 通道縮放 0.4／0.8，其餘 shaping 關閉；牌組與 Stake 另由環境參數指定 |
| [`pure_win.json`](configs/reward/pure_win.json) | 勝利 +5，失敗與所有 shaping 為 0；實驗設定 |
| [`minimal.json`](configs/reward/minimal.json) | 只保留終局、Blind 過關與 Ante 進度；歷史消融設定 |
| [`e4_cap2.json`](configs/reward/e4_cap2.json) | 改變勝利終局值，保留其餘預設 shaping |
| [`shop_fix.json`](configs/reward/shop_fix.json) | 在預設 shaping 上啟用 0.6 加入的商店修正 |
| [`pbrs.json`](configs/reward/pbrs.json) | 終局獎勵加上位勢差 `γΦ(s′) − Φ(s)`；`potential_gamma` 必須與訓練折扣對齊，終止／截斷處理也需一致，才可援用策略不變性條件 |

`fast_ppo` 用 `--reward-config`；gRPC／SB3 路徑用 `JOKER_REWARD_CONFIG`。`RewardConfig.from_json` 拒絕未知欄位。Tag 價值、BuildTracker、Boss 難度、Joker 協同等預設 shaping 的具體係數應直接查兩份 reward 原始碼；它們不是遊戲規則，也不保證能提升勝率。

### RewardNormalizer

`fast_ppo.py::RewardNormalizer` 預設使用 Welford 追蹤**折扣回報**的變異數，再用該標準差縮放單步 reward，並裁切到預設範圍；它不把 reward 減去均值，也不保證輸出服從標準常態。`--reward-norm quantile` 是另一個選用尺度估計。`--value-mode` 的 `mse`、`huber`、`symlog`、`hlgauss`、`popart` 是價值頭選項，不等於自動關閉 reward normalization。

## 強化學習介面（Engine 0.9.0）

### 觀測：完整 4,343 維／緊湊 608 維

`rust-engine/src/game/obs_schema.rs` 是唯一版面來源，`scripts/gen_obs_schema.py` 產生 Python `obs_schema.py`。`obs_layout.py` 推導偏移與動作頭，`encoder.py::SchemaEncoder` 編碼欄位。Schema 有 163 個欄位定義，緊湊版有 605 個欄位值，補齊至 608 維；0.9 與 0.8 的觀測／動作版面相同。

| 組 | 形狀 | 內容 |
|---|---|---|
| `scalars` | 34 | 分數進度、Ante、階段、出牌 / 棄牌、錢、牌型等級、Reroll 價、卡包還能選幾張、能否重抽 Boss… |
| `selection` | 12 | 已選手牌 |
| `hand` | 12 × 26 | 點數、花色（id）＋ 強化 / 封印 / 版本 / 面朝下 / debuff / forced ＋ 輔助特徵 `aux`（0.4）：同點數張數 / 4、同花色張數 / 5（照同花判定）、是否為整手最佳牌型的計分牌；面朝下與 Stone 是 0 |
| `hand_type`, `deck` | 12, 52 | 選中的牌的牌型、牌組剩餘 |
| `boss_block`, `ox_hand` | 12, 12 | 0.5：現在打出各牌型會不會被 Boss 擋掉（The Eye 打過的、The Mouth 第一手以外的）；The Ox 的目標牌型 |
| `power` | 4 | 0.6：這個 / 上一個有出牌的 Blind 的最高單手分數對下一關目標、對 Boss 目標的 log10 比例 / 3（夾 ±1）、log10(最高分+1)/10、有沒有資料（隱藏狀態 `best_hand_score_blind` / `_prev`） |
| `joker` | 8 × 163 | id（150）＋ 面朝下、debuff、Eternal、Perishable、Rental、Negative、Foil、Holo、Poly ＋ 0.6 的 `value`（ability 的 chips/100、mult/20、log2(x_mult)/2、n/25，夾 ±4） |
| `shop` | 4 × 233 | 每格是 Joker、消耗品或撲克牌其中之一，加 8 個旗標（含價格） |
| `boss`, `deck_type`, `stake`, `vouchers` | 28, 15, 8, 32 | |
| `shop_voucher` | 3 × 33 | 商店的 Voucher 與價格 |
| `consumable` | 4 × 54 | id ＋ Negative、售價 |
| `tags`, `offered_tag` | 24, 2 × 24 | 持有的 Tag、這個 Ante 的 Small / Big Blind 提供的 Tag |
| `shop_pack`, `open_pack`, `pack` | 2 × 9, 9, 5 × 232 | 商店卡包、打開中的卡包與它的牌 |

緊湊觀測：同樣順序，id 欄位只佔一格（id+1，0 = 沒有）。

### 動作：19 種類型、23 個 MultiDiscrete 頭、78 維遮罩

`ACTION_PARAM_SIZES = [19] + [2] * 12 + [3, 4, 8, 1, 1, 4, 3, 2, 5, 4]`。
動作頭順序為類型、12 個選牌位元、Blind、購買商店格、賣 Joker、Reroll、Skip、用消耗品、Voucher、卡包、卡包卡片與賣消耗品。動作**種類數**與 MultiDiscrete **頭數**不可混用。

遮罩偏移由 `obs_layout.MASK_OFFSETS` 與 Rust `action_mask::mask_offsets()` 推導：

| 區塊 | 起點 | 區塊 | 起點 |
|---|---:|---|---:|
| types | 0 | skip | 59 |
| select | 19 | use | 60 |
| blind | 43 | voucher | 64 |
| buy | 46 | pack | 67 |
| sell | 50 | pick | 69 |
| reroll | 58 | sell_c | 74 |

| ID | 動作 | ID | 動作 |
|---|---|---|---|
| 0 | SELECT | 10 | USE_CONSUMABLE |
| 1 | PLAY | 11 | BUY_VOUCHER |
| 2 | DISCARD | 12 | BUY_PACK |
| 3 | SELECT_BLIND | 13 | PICK_PACK_CARD |
| 4 | CASH_OUT | 14 | SKIP_PACK |
| 5 | BUY_JOKER（購買商店格） | 15 | REROLL_BOSS |
| 6 | NEXT_ROUND | 16 | SELL_CONSUMABLE |
| 7 | REROLL | 17 | PLAY_BEST |
| 8 | SELL_JOKER | 18 | DISCARD_BEST |
| 9 | SKIP_BLIND | | |

一般 PLAY／DISCARD 作用在 SELECT 已選好的牌；`PLAY_BEST` 與 0.8 新增的 `DISCARD_BEST` 各自一步完成選牌和執行，`EnvInfo.last_action_type` 分別回報為 PLAY／DISCARD。`PLAY_BEST` 使用 Boss 合法且感知 Joker／牌型等級的候選評估；`DISCARD_BEST` 使用保留牌與棄牌優先規則。模型成績包含這些引擎動作輔助，不能視為純逐張選牌策略的成績。

0.9 的 `--smart-tarot`／`joker_core.BatchEnv(..., smart_tarot=True)` 預設關閉。啟用後，在 Blind 中沒有手動選牌時，`USE_CONSUMABLE` 會為需要手牌目標的 Tarot／Spectral 使用引擎選牌；手動選牌優先，動作結束後清除自動選牌。它改變動作執行語義，不新增 action type，也不是模型學會了逐張選牌。

一般模式以完成 Ante 8 為通關目標；0.9 可用 `fast_ppo --backend pyo3 --endless` 或 `joker_core.BatchEnv(..., endless=True)` 訓練 Endless，評估入口為 [`scripts/eval_endless.py`](scripts/eval_endless.py)。目前 `make_env` 只在 `pyo3` 路徑傳遞 `endless`／`smart_tarot`，不要假定 `pyo3-pyreward`、gRPC 或 `core_env.BalatroEnv` 也有相同參數支援。

`state.rs` 在 Endless 完成 Ante 38 Boss 後回報通關；已發布模型的最高實測到達 Ante 為 12，不能把引擎終止邊界當作實測成績。`step.rs` 的步數上限為一般模式 1,500、Endless 6,000。PyO3 `step_one` 的 truncation 分類目前仍以「已結束的敗局且步數 ≥ `MAX_STEPS`（1,500）」判斷；分析長局的 reward／bootstrap 時須核對此實作，不能只由 6,000 的引擎上限推定截斷語義。

### PPO 的程式預設與實驗設定

下表是 `fast_ppo.py` CLI 的**程式預設**，不是已發布模型的重現配方。0.9 實驗需使用 [results/2026-12-14_v090_release.json](results/2026-12-14_v090_release.json) 與 [發布說明](docs/RELEASE_0.9.0.zh-TW.md) 中的參數，並保留 deck／stake／Endless／smart tarot／action restrictions 的設定。

| 參數 | fast_ppo 預設 |
|---|---|
| `n_envs`／`n_steps` | 128／256 |
| `batch_size`／`n_epochs` | 4096／3 |
| `gamma`／`gae_lambda` | 0.99／0.95 |
| `learning_rate`／`lr_schedule` | 3e-4／constant；可選 cosine 與 `lr_final` |
| `ent_coef`／`ent_final` | 0.06／0.025 |
| `target_kl`／`clip_range_vf` | 0.02／0.2 |
| `net_arch`／`activation` | 512 512 256／tanh |
| `shared_trunk`／`relevant_heads` | 關／關 |
| `value_mode`／`reward_norm` | mse／welford |
| `endless`／`smart_tarot` | 關／關；已發布 0.9 訓練使用 `pyo3` 並明確選用 |

原始 `train_sb3.py` 有獨立的預設與 `VecNormalize`；其 `gamma=0.95`、`gae_lambda=0.92` 不適用於上述 fast_ppo 預設。請查各自 `--help`，不要交叉套用。

`--resume` 接續模型、optimizer、reward normalizer 與步數，並檢查版面相容性；`--init-weights` 只載入權重，建立新的 optimizer／normalizer。0.6／0.7 的 77 維輸出可經 `--init-weights` 的遷移分支擴成 0.8／0.9 的 78 維，但網路設定仍須匹配；它不是 `--resume`。0.8→0.9 的版面相同，但須檢查 checkpoint 指紋與網路設定，版面相容不代表遊戲行為或評估成績不變。若輸出目錄已有 `ckpt_latest.pt`，訓練器會優先接續該檔，因此新實驗應使用新的 `--out` 目錄。訓練環境依當次 CLI 建立；恢復 optimizer 不會自動還原所有環境旗標。

## gRPC 協定

[`proto/joker_guide.proto`](proto/joker_guide.proto) 定義 `Reset`、`Step`、`StepBatch`、`GetSpec` 與雙向 `TrainingStream`。介面保留 session ID；觀測／遮罩形狀應依引擎 schema 與 `GetSpec`，不要依 proto 中的歷史版面註解推定。

## Joker 系統架構（稽核 E/F 之後）

行為依遊戲 1.0.1o 的 calculate_joker 與 evaluate_play 重寫，並用遊戲自己的程式（`scripts/oracle`）算出的 golden 結果驗證。

| 檔案 | 內容 |
|------|------|
| `game/poker.rs` | 牌型判定、計分牌、「包含」的牌型（Jolly / Duo… 用） |
| `game/jokers.rs` | `Ability`：每張 Joker 會變動的數值（mult / x_mult / chips / n，全部 f64） |
| `service/pipeline.rs` | 出牌計分流程（遊戲順序，f64），以及計分時的 Joker 效果（出牌前、單牌、重觸發、手上牌、主效果、Baseball、出牌後、毀牌） |
| `service/joker_events.rs` | 其他時機：設定 Blind、棄牌（含 The Hook）、回合結束（含 Rental / Perishable）、結算的錢、商店事件、消耗品、加牌 / 毀牌、新 Joker 的建立設定 |
| `game/joker_def.rs` | 歷史宣告式效果與中繼資料；修改實際計分／事件時須追蹤 pipeline.rs 與 joker_events.rs 的使用路徑 |

新增 / 修改 Joker 效果時：照遊戲原始碼改 pipeline.rs 或 joker_events.rs，再用 `scripts/oracle` 重新產生 golden 並跑對拍。

## 開發指南

### 修改獎勵函數

1. 只調整設定支援的終局值或通道縮放時，修改對應 JSON 並記錄實驗使用的設定。
2. 修改獎勵邏輯時，同步更新 `python-env/src/joker_env/reward.py` 與 `rust-engine/src/reward.rs`。
3. 重新建置安裝 `joker_core`，更新需要的 reward golden，執行 Python／Rust reward 對拍；gRPC 只重載 Python reward 並不能驗證高速路徑。

### 添加新遊戲狀態

1. 在 `service/state.rs` 及相關規則中定義狀態與生命週期。
2. 如需對外輸出，更新 proto 的 `EnvInfo`、`service/info.rs`、PyO3 的資訊轉換，以及 Python `StepInfo`／Rust `StepInfo` 的使用者。
3. 如改變觀測／動作版面，更新唯一來源與生成檔，核對 checkpoint 相容性。
4. 重新編譯受影響的 gRPC／PyO3 產物，生成 Python proto，執行對應測試。

### 測試與重建

```bash
cargo test --release --lib --manifest-path rust-engine/Cargo.toml
cargo build --release --manifest-path rust-engine/Cargo.toml
maturin develop --release --manifest-path rust-engine/py/Cargo.toml
PYTHONPATH=python-env/src pytest python-env/tests/
python scripts/gen_obs_schema.py --check
python scripts/gen_reward_golden.py --check
```

Python 對拍測試需要 `joker_core`；gRPC↔PyO3 測試另需已建好的伺服器執行檔。CUDA Graph 對拍需 CUDA 環境，入口見 [REFERENCE.zh-TW.md](docs/REFERENCE.zh-TW.md#測試)。

## 常見問題排解

| 問題 | 核對方式 |
|---|---|
| `joker_core` 找不到或版本舊 | 在同一個虛擬環境重新建置安裝 PyO3，檢查 `joker_core.ENGINE_VERSION` |
| checkpoint 的 action head／layout 不合 | 核對模型對應引擎、觀測、網路設定與 77→78 遷移路徑 |
| 缺少 `grpc_tools` | 在目前 Python 環境安裝專案依賴，使用 `scripts/gen_proto.sh` |
| gRPC port 已被使用 | 找出占用該 port 的實際行程，使用正確 port 或由該行程的啟動方式停止；不要一次終止所有 Rust 行程 |
| CUDA 不可用 | 檢查驅動、目前安裝的 PyTorch wheel 與 `torch.cuda.is_available()`；安裝見 INSTALL |
| CUDA 記憶體不足 | 依負載調低環境數、rollout 或 minibatch，並記錄變更後的訓練設定 |

## 為何保留兩份 Reward 實作？

Python 版本方便閱讀、獨立測試與 gRPC 實驗；Rust 版本避免高速批次 rollout 逐環境回到 Python。共用 JSON 讓設定修改不需重編譯；修改邏輯仍必須同步兩份實作並驗證一致。
