# 異變測試（mutation testing）

引擎 0.3 的改動做過異變測試。目的是確認測試真的會因為程式碼出錯而失敗，而不只是跑過程式碼。

- Rust 用 [cargo-mutants](https://mutants.rs)。
- Python 用 mutmut 2。

## 怎麼跑

```bash
# Rust：只測 0.3 改到的程式碼。build.rs 要讀 ../proto，所以用 --in-place。
cd rust-engine
git diff --relative origin/main...HEAD -- src ':!src/**/*_tests.rs' > /tmp/rel.diff
PROTOC=$(which protoc) cargo mutants --in-place --in-diff /tmp/rel.diff \
    --profile release --cargo-test-arg=--lib --timeout 30 -f src/service/step.rs   # 一次一兩個檔案

# 跑完（或中斷）後確認原始碼沒有殘留異變，proptest 的回歸檔也還原：
git status --short && git checkout rust-engine/proptest-regressions

# Python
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

0.7.0–0.9.0 的 Rust 差異（`v0.6.0..exp/engine-09`）在 Colab 高記憶體 CPU 環境上以 `cargo-mutants 27.1.0` 分兩組實測（`CARGO_INCREMENTAL=1 CARGO_PROFILE_RELEASE_OPT_LEVEL=1 -j 4`）：

| 組 | 範圍 | 測試篩選 | 異變數 | 第一輪漏網 | 補測試／重構後 |
|---|---|---|---|---|---|
| 核心引擎 | `scoring.rs`、`action_mask.rs`、`info.rs`、`state.rs`、`step.rs`（`classify_feats_pub`、`DISCARD_BEST` 遮罩與執行、`smart_consumable_target` / `Aura`、無盡模式 Ante 38 通關線與 `MAX_STEPS * 4`） | 全套非 proptest 單元＋稽核測試（406 個） | 82 | 21（58 抓到、2 逾時、1 編不過） | **78 抓到、2 逾時、1 編不過、1 漏網（等價：0.3 既有 `Ankh` 行）→ 非等價 80/80 全部擊殺** |
| 巨集結構函式 | `play_best.rs`：`is_xmult_slot`、`optimize_joker_order`、`next_k_subset`、`smart_discard_best_mask` | `v09_`、`play_best`、`v06_tests`、`phase_machine` | 99 → 97 | 38（58 抓到、3 逾時） | **77 抓到、3 逾時（80/97）、17 漏網（見下，皆為等價或啟發權重尺度異變）** |

漏網處置與重構：
- **補齊規格測試（`src/service/v09_tests.rs`，10 組測試，全套 Rust 測試增至 425 個）**：
  - `classify_feats_pub` 改回傳 `HighCard` 未被抓到：補「同時持有 Lv.10 Flush 與 Lv.1 Full House 時必須選 Flush」測試，直接驗證候選搜尋路徑。
  - `DISCARD_BEST` 在 `action_mask.rs`、`step.rs`、`info.rs` 共 12 個漏網：補齊 `discards_left` 為 0/1/2+ 遮罩邊界、`Stage::Shop`／開卡包／空手牌 no-op、與 `EnvInfo.last_action_type` 對 `DISCARD_BEST`（回報 `DISCARD`）與 `PLAY`（不誤覆寫）的驗證。
  - `smart_consumable_target` 在 `action_mask.rs` 與 `step.rs` 的 3 個漏網：補空手牌、`Aura` 全手已有版本時必為 `false`、`smart_consumable_target=false` 時不得自動選牌、以及手動 `selected_mask != 0` 必須被尊重。
  - 無盡模式 `state.rs`（`ante_num() >= 38`）與 `step.rs`（`MAX_STEPS * 4`）共 4 個漏網：補 Ante 7/8/37/38 遞進測試與 `episode_step = MAX_STEPS + 10` 存活／`MAX_STEPS * 4` 截斷測試。
  - `play_best.rs` 結構函式補齊動態 `ab.x_mult > 1.0`、`Brainstorm`、雙 `Blueprint` 排序、4 張同花聽牌 + `Wild`、`Blue Seal`、`Baron` K、`ShootTheMoon` Q、`debuffed` 與 `Cerulean Bell` 強制牌棄牌保護測試，另補齊 18 種 Tarot/Spectral 自動選牌目標、`Baron+Mime+Steel King`、Plasma 平衡公式與 Stone 附加行為測試。
- **重構清除死碼**：
  - `smart_discard_best_mask` 尾端的 `if mask == 0 { mask = 1u32 << scored[0].1; }` 在 `n > 0` 且第一輪 `cnt == 0` 必選一張的前提下永不觸發（被 `<<` → `>>` 異變抓出），已刪除（99 → 97 異變）。
- **殘留等價／啟發尺度異變紀錄**：
  - 核心引擎唯一殘留：`action_mask.rs:49`（0.3 既有 `Ankh` 行）`effective_joker_slot_limit() > 1` → `>= 1`；前方已有 `!jokers.is_empty() && len < limit`，數學上恆推得 `limit >= 2`，屬範圍外既有等價異變。
  - `play_best.rs` 結構函式 17 個殘留：`optimize_joker_order` 4 個（`bp_count > 0` early-exit 優化與同分 tie-break）、`next_k_subset` 1 個（`|` → `^`，與 0.4.0 同為互不重疊位元等價異變）、`smart_discard_best_mask` 1 個合法花色範圍等價（`< 4` → `<= 4`）與 11 個單調啟發權重算子異變（如 `+= 350` → `*= 350` 在正基底分上仍保持 `>= 100` 保護門檻）。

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
