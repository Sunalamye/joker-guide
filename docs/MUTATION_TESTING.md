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

## 狀態機

異變測試也讓我們回頭檢查所有狀態機。結果見 [STATE_MACHINE_AUDIT.md](STATE_MACHINE_AUDIT.md) 的 0.3 一節，包括轉移表測試、隱藏狀態生命週期和遮罩自身一致性。
