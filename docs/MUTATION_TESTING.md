# 異變測試（mutation testing）

本頁記錄各版本已執行的異變測試範圍與歷史結果。異變測試檢查既有測試能否察覺指定程式變化；有限的異變集合、逾時及等價分類不能證明整個引擎完全正確，也不等同原版遊戲驗證。

- Rust 用 [cargo-mutants](https://mutants.rs)。
- Python 用 mutmut 2。

## 歷史執行方式（0.3）

以下記錄當時選取局部差異的方式，並非全引擎覆蓋率宣告。Rust 與 Python 區塊各從 repository 根目錄開始；使用 `--in-place` 前先保存自己的修改。

```bash
# Rust：只測當時分支相對主線的選定差異。build.rs 要讀 ../proto。
cd rust-engine
git diff --relative origin/main...HEAD -- src ':!src/**/*_tests.rs' > /tmp/rel.diff
cargo mutants --in-place --in-diff /tmp/rel.diff \
    --profile release --cargo-test-arg=--lib --timeout 30 -f src/service/step.rs   # 一次一兩個檔案

# 跑完（或中斷）後檢查是否有殘留異變；先辨別自己的修改，勿整批還原。
git status --short
git diff
```

```bash
# Python：另從 repository 根目錄執行
cd python-env
mutmut run --paths-to-mutate "src/joker_env/obs_layout.py,src/joker_env/encoder.py" \
    --runner "env PYTHONPATH=src python -m pytest -x -q tests/test_extractor.py tests/test_fast_ppo_parity.py tests/test_core_env.py" \
    --tests-dir tests
```

每個異變大約要 20 秒 build 加 8 秒測試（release，增量編譯）。整份 0.3 的差異大約有 1,000 個異變，要跑好幾個小時，所以一次只跑一兩個檔案。

## 結果（0.3.0）

| 範圍 | 異變數 | 第一輪沒抓到 | 處理之後還沒抓到 |
|---|---|---|---|
| `action_mask`、`state`、`consumables`、`shop`、`tag_events`、`vouchers`、`info`、`joker_events` | 265 | 40 | 9（等價，見下） |
| `step.rs` | 327 | 15 | 2（等價） |
| `observation.rs`、`obs_schema.rs`、`constants.rs`、`reward.rs` | 219 | 119 | 最後一輪 164 個裡 6 個沒抓到：1 個由加強的獎勵 golden 抓到；其餘 5 個是等價異變（只在 debug 用的游標、不可能的花色值、one-hot 的 `>` 和 `>=`），已重構掉其中 3 個 |
| Python `obs_layout.py`、`encoder.py` | 約 250 | 37 | 9（等價：字串、型別註記、`at==0` 本來就換成 0…） |

每個沒抓到的異變，都用下面其中一種方式處理：

1. **補測試**：
   - 觀測的每個欄位都有規格測試（`observation_spec_tests.rs`）。之前只檢查了版面，標量公式和牌、Joker、商店的編碼都沒有測。
   - Rust 獎勵有 golden 對拍（`reward_golden_tests.rs`，資料由 `scripts/gen_reward_golden.py` 用 Python 獎勵產生）。之前只有 pytest 會檢查 Rust 獎勵。
   - 另外補了價格、Illusion、Gift Card、卡包觀測、商店品質、參數欄位對應遮罩段、`parse_action` 邊界等測試。
2. **重構**（異變存活是因為程式碼本身有問題）：
   - 重複的價格表抽成 `Edition::extra_cost` 和 `consumable_price`。
   - Joker 空位判斷合成 `joker_has_room`。
   - 卡包路徑和一般路徑共用同一段步尾。
   - 拿掉死碼：`BoosterPackType::base_cost`、沒用的觀測常數、只在 debug 有作用的檢查。
   - 消耗品用 `use_consumable_inner` 的回傳值，不再讀閂鎖。
   - Reroll 的參數頭直接用類型的條件。
3. **等價異變**：改了也不改變任何可觀察的行為，例如：
   - 機率門檻 `>` 和 `>=`；
   - 只在商店外才會不同的重新定價；
   - 結構上不可能發生的狀態（卡包不會在 Blind 中打開）。

   這類異變記錄在這裡，不另外處理。

## 結果（0.3.1）

0.3.1 的差異（免費的 Joker / 卡包算買到）：

| 範圍 | 異變數 | 第一輪沒抓到 | 處理之後還沒抓到 |
|---|---|---|---|
| Rust `reward.rs`、`step.rs`、`shop.rs` | 37 | 4 | 0 |
| Python `reward.py`（手動 9 個異變） | 9 | 4 | 2（等價：買商店格的分支不會收到 `shop_item_bought` = 4；沒買到時錢不會變少） |

- 2 個存活是因為舊引擎（沒有 `shop_item_bought`）的判斷裡重複檢查了「Joker 數增加」。拿掉重複的檢查後，這 2 個異變就不存在了。
- 另外 2 個是舊引擎路徑的邊界（`>` 和 `>=`、`<` 和 `<=`）。補了 3 個手寫的 golden 情境：錢沒變但有花費、花費是 0 但錢變少、舊引擎免費拿到 Joker。補完後都抓得到。
- Python 另外 2 個存活的異變 pytest 抓不到，但會改變 golden，所以 CI 的 `gen_reward_golden.py --check` 會失敗。

## 結果（0.4.0）

0.4 的差異是觀測的手牌輔助特徵（`scoring::best_hand_scoring_mask` 與它的輔助函式、`observation::hand_aux`）。只跑 `game::scoring` 與 `service::observation` 的測試（1–3 秒），所以一輪只要半小時左右。

| 輪 | 異變數 | 抓到 | 逾時（算抓到） | 沒抓到 |
|---|---|---|---|---|
| 第一輪 | 118 | 111 | 1 | 5（另 1 個編不過） |
| 重構後 | 78 | 73 | 3 | 2（等價） |

- 第一輪有 2 個存活是「刪掉列舉路徑裡只看點數的 match 分支」：刪掉後改由遊戲的 `evaluate` 算出同樣的計分牌，表示那兩段是多餘的捷徑。重構時拿掉，列舉路徑一律用 `evaluate`（只有整手可能湊出同花 / 順子時才走到）。寫這兩段時也曾被性質測試 `rank_fast_path_matches_enumeration` 抓到一個真錯（把空格當成 A 計數）。
- Gosper 的「下一個子集」原本在兩個地方各寫一次，合併成 `next_k_subset`。
- 剩下 2 個等價異變：`next_k_subset` 與組遮罩時的 `|` 換成 `^`。兩邊的位元不重疊，所以結果相同，已在程式註解說明。
- 3 個逾時是 `next_k_subset` 被換成常數或 `+` 換成 `*`，列舉不會結束。

## 結果（0.6.0）

0.6 的新程式碼分三組跑，各用最窄的測試篩選（`cargo mutants --in-place --re <新加的行或函式>`）：

| 組 | 範圍 | 測試篩選 | 結果 |
|---|---|---|---|
| 獎勵 | `reward.rs`：`shop_fix` / `potential` 設定解析、`is_xmult_joker_06`、xMult 加倍、有錢 Reroll、滿槽賣、`progress_potential`、位勢塑形 | `reward_golden`、`reward_config` | 78 個：77 抓到、1 沒抓到 |
| 觀測 | `joker_value`、`power_features`、`power_ratio`、`power_targets` | `v06`、`service::observation` | 第一輪 55 個漏 6 個；補測試與重構後 54 個全部抓到 |
| 動作 | PLAY_BEST 分支、遮罩位元、`play_best_mask`、`best_hand_score_*` 的更新 | `v06`、`phase_machine` | 25 個：24 抓到、1 沒抓到 |

沒抓到的處理：
- `progress_potential` 的 `blind_target > 0` → `>= 0`：目標 0 時才不同。補 `progress_potential_edges`（目標 0、負數、商店、終局）。
- 第一輪（還沒有位勢塑形時）`RewardConfig::from_json` 的 `shop_fix` 分支整個刪掉、`!= 0.0` → `== 0.0` 沒被抓到：golden 測試直接建構設定，沒走 JSON。改成讀 `configs/reward/shop_fix.json` 並補 `reward_config_parses_the_06_keys`。
- `joker_value` 的 `x_mult > 0.0` → `>= 0.0` 與 `-4.0` 刪掉負號：x_mult ≤ 0 不會發生，前者是等價異變。重構成 `x_mult.max(0.0).log2()`（−∞ 夾成 −4），沒有分支可變。
- `power_features` 的 `&&` → `||`、`>` → `>=`（目標的檢查）：拆成 `power_ratio` 並直接測目標 0、負數、無限大、NaN，以及最佳分數無限大。
- `power_targets` 的兩個 `* deck_mult` → `/`：只有 Plasma Deck 會不同。補 `power_targets_follow_the_plasma_deck`。
- `best_hand_score_blind` 更新的 `>` → `>=`：等價異變（相等時設成同一個值）。重構成 `max`，只留 `is_finite` 的檢查（把它反過來的異變會被抓到）。
- `info.rs` 把 PLAY_BEST 回報成 PLAY 的判斷（`==` → `!=`）手動驗證會被 `v06` 抓到（那一行的檔案還有既有的 `reset_env_info` 欄位刪除異變，與 0.6 無關，沒有跑）。
- 範圍外：`estimate_joker_value` 的 `>` → `>=`（0.3 以前的程式碼，被 `joker_value` 這個正規表示式順帶選到）沒有抓到，記在這裡，沒有處理。

## 結果（0.5.0）

0.5 的差異是觀測的 Boss 牌型限制（`observation::boss_hand_rules`、`obs_hand_index`）。只跑 `service::observation` 的測試：20 個異變全部抓到，沒有等價異變。

## 結果（0.7.0–0.9.0）

原發布紀錄在 Colab 高記憶體 CPU 上，以 `cargo-mutants 27.1.0` 選取 `v0.6.0..exp/engine-09` 的部分 Rust 差異分組執行；設定為 `CARGO_INCREMENTAL=1 CARGO_PROFILE_RELEASE_OPT_LEVEL=1 -j 4`。這是選定範圍的紀錄，並非整個 repository 的異變覆蓋率。

| 組 | 選定範圍 | 異變數 | caught（測試失敗） | timeout（逾時） | unviable（無法建置） | survivors（測試未抓到） |
|---|---|---:|---:|---:|---:|---:|
| 核心引擎 | `scoring.rs`、`action_mask.rs`、`info.rs`、`state.rs`、`step.rs` 的選定差異 | 82 | **78** | **2** | **1** | **1**（原報告判為等價的既有 Ankh 條件） |
| 巨集結構函式 | `play_best.rs` 的 `is_xmult_slot`、`optimize_joker_order`、`next_k_subset`、`smart_discard_best_mask` | 97（重構前 99） | **77** | **3** | **0** | **17**（分類理由見下；尚無完整等價證明） |

原先的「80/80＝100%」先排除 1 個 unviable 與 1 個判為等價的核心異變，再將 **78 caught + 2 timeout** 合併計數。逾時與測試抓到是不同結果，應分開呈現；這個比例不能寫成「整個引擎 100% 正確」或「全部異變都被測試殺死」。

### 原發布紀錄的測試與重構

原紀錄報告新增 [`v09_tests.rs`](../rust-engine/src/service/v09_tests.rs) 的規格情境，以及全套 **425 項 Rust 測試通過**。這是發布當時的結果；本次文件勘誤沒有重新執行整套測試或異變測試。

新增情境包括候選牌型搜尋、`DISCARD_BEST` 遮罩／執行／回報、空手牌與 Aura 邊界、Smart-Tarot 開關與既有手動選牌、Ante 7/8/37/38 轉移、一般／無盡步數上限，以及 Joker 排序與棄牌保護。它們只驗證已覆蓋的情境，不證明啟發式目標全域最優。Smart-Tarot 實作有 15 種 Tarot 與 6 種 Spectral 分支；舊文所稱「全部 18 種」已更正。

`smart_discard_best_mask` 尾端曾有 `if mask == 0 { mask = 1u32 << scored[0].1; }`；在 `n > 0` 且第一次迴圈一定選牌的前提下不會觸發，已在發布程式中移除，因此巨集集合由 99 變為 97 個異變。集合變小是程式重構的結果，不是額外測試抓到兩個異變。

### Survivors：區分既有分類與尚待驗證的結論

核心唯一 survivor 為既有 Ankh 條件 `effective_joker_slot_limit() > 1` → `>= 1`。原報告的理由是前置條件已有 `!jokers.is_empty() && len < limit`，在整數槽位限制下推出 `limit >= 2`。這是針對該條件的局部論證，不應擴張到其他 survivors。

`play_best` 的 17 個 survivors，原報告分為 Joker 排序 4 個、`next_k_subset` 位元運算 1 個、合法花色範圍 1 個，以及棄牌啟發式權重算子 11 個。這些都是原測試未抓到的異變。位元互斥、可達輸入限制與排序不變等理由須逐項成立，不能以「只是權重尺度」直接宣告所有行為等價。

尤其「`+= 350` 改 `*= 350` 仍一定維持 `keep >= 100`」的舊推論忽略了後續 Purple Seal 的 **`k -= 500`**。依目前 [`smart_discard_best_mask`](../rust-engine/src/service/play_best.rs) 的計分式，考慮無對子、無同花加分、未被 debuff 的 Steel 2 紫封牌：

| 計分路徑 | 分數 |
|---|---:|
| 原式 | `2 + 350 - 500 = -148` |
| `+=` 改 `*=` | `2 * 350 - 500 = 200` |

分數跨過 100 門檻，也可能改變排序。由於棄牌迴圈在已選過一張牌後會對 `keep >= 100` 停止，不能據此宣稱算子異變在所有合法局面等價。這裡是**源碼靜態分析**，尚未用完整環境執行該異變案例；未新增 caught 結果，也沒有重新分類歷史測試執行輸出。這 17 個 survivors 的行為驗證與完整分類仍待完成。

## 結果（0.10.0）

0.10.0 的核心引擎差異（`v0.9.0..exp/engine-010`）在 Colab 高記憶體 CPU 環境（`jg-v010-cpu`）上以 `cargo-mutants 27.1.0` 針對三個核心檔案實測：

| 範圍 | 測試篩選 | 異變數 | 第一輪漏網 | 補測試／重構後 |
|---|---|---|---|---|
| `action_mask.rs`（`write_action_mask_bool` 零配置遮罩寫入） | 全套單元＋稽核測試（437 個） | 12 | 1 | **12/12 擊殺（0 漏網）** |
| `info.rs`（`step_env_info_fast` 零權重塑形快路徑） | 全套單元＋稽核測試（437 個） | 11 | 1 | **11/11 擊殺（0 漏網）** |
| `step.rs`（`JokerPhase` 階段複製、`DNA`／`Brainstorm` 流程與守衛精簡） | 全套單元＋稽核測試（437 個） | 30（精簡 7 處重複守衛後） | 7 | **30/30 擊殺（29 抓到 + 1 無窮遞迴逾時，0 漏網）** |
| **0.10.0 核心合計** | **437/437 Rust 測試 + 50/50 Python 測試** | **53** | **9** | **53/53 = 100.0% 擊殺（0 漏網）** |

漏網處置與重構：
- **清除 7 處冗餘重複守衛（`step.rs`）**：第一輪發現 7 個異變存活是因為 `step.rs` 在進入 `play_best`／`JokerPhase` 前重複檢查了函式內部已驗證的條件；精簡重複守衛後異變數縮減並 100% 被現有與新增測試覆蓋。
- **補齊邊界測試（`src/service/v010_tests.rs`，全套 Rust 測試增至 437 個）**：
  - `action_mask.rs:193`（`blind_type == None` 邊界）與 `info.rs:99`（`-1` 索引邊界）補齊專項測試，驗證零配置 `write_action_mask_bool` 與原版遮罩逐位元一致，且 `step_env_info_fast` 在塑形權重為 0 時跳過潛力計算而保留所有必要狀態欄位。
  - 另覆蓋 `Brainstorm` slot-0 + 雙 `Blueprint+Brainstorm` 連鎖、`Photograph+HangingChad`／`Glass`／`Steel` 合法手牌排序、`DNA` 第 1 手單卡複製、`RideTheBus`／`Obelisk`／`TheTooth`／`TheOx` 保護，以及 `Blackboard`（黑桃 0／梅花 3）與 `Bloodstone`（紅心 2）花色索引回歸測試。

## 狀態機

異變測試也讓我們回頭檢查所有狀態機。結果見 [STATE_MACHINE_AUDIT.md](STATE_MACHINE_AUDIT.md) 的 0.3 一節，包括轉移表測試、隱藏狀態生命週期和遮罩自身一致性。
