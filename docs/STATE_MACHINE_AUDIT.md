# 狀態機 / 隱藏狀態機審查（2026-12-11）

基於 `fix/training-bottlenecks`（HSM-1 ~ HSM-8 已在該分支）。本次新增 HSM-9 ~ HSM-17。
「隱藏狀態機」指：影響轉移或獎勵、但 agent 觀測不到或 mask 表達不了的狀態。

## 全部狀態機清單

| # | 狀態機 | 位置 | 狀態 / 隱藏變數 |
|---|---|---|---|
| A | 遊戲階段 | `step.rs` `execute_step_logic` | PreBlind → Blind → PostBlind → Shop → PreBlind / End；0.3 起 Shop 與 PreBlind 各有「卡包打開」子階段 |
| B | Blind 序列 | `state.rs` `next_blind` / `skip_blind` | `blind_type`：None → Small → Big → Boss；skip 只能 Small/Big |
| C | Ante / Boss | `advance_ante`, `select_random_boss` | `ante`, `boss_blind`, **`upcoming_boss`(新)** |
| D | 選牌兩段式 | `selected_mask` | SELECT → PLAY / DISCARD / USE_CONSUMABLE |
| E | 手牌 / 牌庫守恆 | `deal`, `consume_played_and_draw` | deck / hand / discarded |
| F | 商店 | `refresh_shop`, `reroll_shop` | reroll 成本、Chaos 免費 reroll、items、packs、voucher |
| G | Joker 內部狀態 | `JokerState` | Accumulator / Counter / Selzer / Ice Cream ... |
| H | 單步事件閂鎖 | `clear_step_latches` | last_tag_id / last_consumable_id / last_sold_joker_id（HSM-2 已修）/ last_bought（0.3） |
| I | 回合步數上限 | `MAX_STEPS` | episode_step |
| J | RewardCalculator | `reward.py` | `_prev_info`, `_prev_hand_type`, `_consecutive_discards`, BuildTracker |
| K | VecEnv 自動 reset | `batch_vec_env.py` | session_id、reward calculator reset、terminal_observation |
| L | 訓練迴圈 | `train_sb3.py`, `callbacks.py` | VecNormalize ret_rms、entropy schedule 進度、checkpoint |

## 0.3 的狀態機（2026-12，引擎 0.3.0）

0.3 加了卡包階段、商店卡片格、重抽 Boss、賣消耗品、Negative 消耗品。新的隱藏狀態與它們的生命週期：

| 狀態 | 何時設定 | 何時歸零 / 重擲 | 觀測得到嗎 |
|---|---|---|---|
| `open_pack`（種類、大小、牌、還能選幾張） | 買卡包、跳過 Blind 拿到卡包 Tag | 選完、跳過；PreBlind 時接著開下一個 Tag 卡包 | 是（open_pack、pack0..4、scalar 32） |
| 卡包的手牌（Arcana / Spectral） | 開卡包時發 | 關卡包時收回牌組，翻面 / 強制標記清掉 | 是 |
| `boss_rerolled_this_ante` | Director's Cut 重抽 | 新 Ante（roll_ante_tags） | 間接（scalar 33：能否重抽） |
| `blind_tags` | 新 Ante | 打過 Boss 的結算清掉，NEXT_ROUND 重擲 | 是（offered_tag0/1） |
| `shop.reroll_count`、`d6_this_shop` | Reroll、D6 Tag | 每家新商店 | 間接（Reroll 價格 scalar 31） |
| `ante_voucher`、`ante_voucher_bought`、`shop_vouchers` | 每家商店 | 打過 Boss 換新 Voucher | 是（shop_voucher0..2） |
| 消耗品 Negative 標記、Gift Card 售價 | Perkeo、Gift Card | 用掉 / 賣掉那一張 | 是（consumableN.flags） |
| `last_bought` | 買商店格 | 每步開頭 | EnvInfo.shop_item_bought |
| `juggle_hand_size`、`unused_discards` | Juggle Tag、回合結束 | 回合結束 / Garbage Tag 用掉 | 間接（手牌數） |

**自動檢查**（`rust-engine/src/service/state_machine_audit.rs`，`phase_machine_and_hidden_state_lifecycles`）：
- 1500 局隨機對局，記下每一步的 (階段, 動作) → 下一個階段，跟 `expected_edges()` 的轉移表比對。表外的轉移會失敗；表裡必須出現的轉移沒出現也會失敗。所以任何狀態機的改變都要同時改這張表。
- 每一步之後檢查 `lifecycle_violations()`：
  - 閂鎖只由對應的動作設定。
  - 消耗品容量沒有舊值。
  - 不在 Blind 也沒開卡包時手上沒有牌、沒有選牌。
  - 開著的卡包還有牌可拿，關掉時標記清掉。
  - 進 Blind、進商店、新 Ante 時各自的計數歸零。
  - 選 Blind 的畫面看得到 Tag 與 Boss。

### 0.3 稽核修掉的問題

| ID | 問題 | 影響 | 修法 |
|---|---|---|---|
| HSM-18 | 消耗品容量只在每步**開頭**同步：Magic Deck（開局有 Crystal Ball）reset 時是 2 格（應為 3）；買了 Crystal Ball 的那一步之後也還是舊值 | reset 的觀測（scalar 13）與遮罩錯；舊測試把錯的 2 記成答案 | 建構時與每步結束（`enforce_observable_capacity`）都重算；測試改成 3 |
| HSM-19 | 打過 Blind 後手牌留在手上直到下一個 Blind | 結算畫面與商店的觀測看得到不存在的手牌（遊戲 end_round 會把手牌丟進棄牌堆） | 三條過關路徑（達標、Mr. Bones、賣 Luchador / Verdant Leaf）抽成 `clear_blind()`，最後把手牌放進棄牌堆 |
| HSM-20 | `ConsumableSlots` 的牌、Negative 標記、售價加成是三個公開的平行 Vec；直接 `push` / `truncate` 會對不齊（`truncate` 漏了售價） | Negative / 售價標記可能套到別張牌 | 欄位改私有，只能用維持不變式的方法改（`add`、`add_negative`、`add_from_pack`、`use_item`、`truncate`…） |
| HSM-21 | 卡包階段的步驟沒有做步尾整理（清掉被毀的 Joker、容量上限） | 卡包裡用 Hex / Ankh 等之後，觀測可能還看到已毀的 Joker | 卡包路徑也跑 `purge_destroyed_jokers` 與 `enforce_observable_capacity` |
| HSM-22 | 卡包裡選了不能用的張數後只能跳過（審查意見） | 付了錢的卡包被迫放棄 | 卡包裡隨時可以重選 |
| — | `last_bought_kind` 用 0–3 的整數；卡包取牌用 `unwrap()` | 魔術數字、可能 panic | `BoughtKind` enum；`let … else` |
| HSM-23 | 遮罩的動作類型位元與它的參數段可能不一致（例如商店外 `BUY` 類型位元 vs 參數格）；以前沒有檢查 | MultiDiscrete 取到「類型合法但沒有合法參數」的動作 | `mask_consistency_violations()`：類型位元 = 參數段裡有沒有任何一格，選牌段只標得到真的手牌；Reroll 的參數頭改用類型的條件 |
| HSM-24 | 卡包裡用掉的消耗品靠「閂鎖 last_consumable_id」判斷有沒有用成 | 隱藏狀態被當成回傳值，ID 0（The Fool）會被誤判 | `use_consumable_inner` 回傳 bool；卡包裡的 Black Hole 也走同一條使用流程 |

## 0.6（2026-12，引擎 0.6.0）

0.6 加了一個動作與兩個隱藏狀態：
- 動作 17 `PLAY_BEST`：Blind 裡、還能出牌、有牌可打時合法；執行時先把 `selected_mask` 設成最佳牌型的計分牌（含 Cerulean Bell 強制的牌），再走一般 PLAY。轉移表多一列 `Blind PLAY_BEST → {Blind, PostBlind, End}`（與 PLAY 相同）。測試：`v06_tests::play_best_is_select_best_then_play` 在 400 局隨機對局裡逐步比對「PLAY_BEST」與「手動 SELECT(最佳) + PLAY」的結果完全相同，也檢查遮罩位元與條件一致；不合法時等於一個沒效果的步驟、不改選牌。
- `best_hand_score_blind` / `best_hand_score_prev`（觀測 `power` 用）。新的生命週期檢查：
  - 進 Blind 時 `best_hand_score_blind` 歸零，`best_hand_score_prev` 接上一個有出過牌的 Blind 的值（沒出牌就保留更早的值）；
  - 出牌（PLAY 或 PLAY_BEST）後 `best_hand_score_blind` = max(之前, 這一手的分數)，prev 不變；
  - 其他動作兩個都不變。
- `last_bought_joker_id`（EnvInfo `joker_bought_id`）是單步閂鎖：每步開頭清掉；檢查「有值 ⇔ 這一步買到的是 Joker」。

`phase_machine_and_hidden_state_lifecycles`（1,500 局）與 `invariant_hunt_report`（3,000 局、94,592 步，最高到 Ante 8）都沒有違規。

## 0.5（2026-12，引擎 0.5.0）

0.5 把三個原本只在規則裡用的隱藏狀態放進觀測：`played_hand_types`、`first_hand_type`（The Eye / The Mouth）與 `ox_hand`（The Ox）。只有 Boss 生效時（`active_boss`）才輸出限制，所以 Blind 結束後留著的舊值不會漏出去；The Ox 的目標牌型在選 Blind 畫面就看得到，和遊戲一樣。
- 新的生命週期檢查（`lifecycle_violations`）：
  - 進 Blind 時兩個紀錄都是空的；
  - Blind 裡 `played_hand_types` 的長度等於這個 Blind 打出的手數（被擋掉的也記）；
  - The Mouth 下打過牌就一定有 `first_hand_type`；
  - 沒打過牌時一定沒有。

  被 The Psychic 擋掉的第一手不會設定 `first_hand_type`，所以「打過牌就有」只對 The Mouth 成立。
- `phase_machine_and_hidden_state_lifecycles`（1,500 局）與 `invariant_hunt_report`（3,000 局、93,421 步）都沒有違規。

## 0.4（2026-12，引擎 0.4.0）

0.4 只改觀測：每張手牌多 3 個輔助特徵（`handN.aux`）。這些特徵每一步都由當下的手牌與 Joker 重新算出，不存任何狀態，所以沒有新的隱藏狀態、也沒有新的轉移。
- 轉移表（`expected_edges()`）不用改，`phase_machine_and_hidden_state_lifecycles` 照舊通過。
- `invariant_hunt_report`（3,000 局、93,421 步）沒有違規。
- 隱藏資訊：面朝下的牌三個值都是 0，也不算進別張牌的同點數 / 同花色張數與最佳牌型（`hand_aux_hides_face_down_and_ignores_stone_cards`、性質測試 `scoring_mask_plays_the_best_hand`）。

## 本次修復

| ID | 問題 | 影響 | 修法 |
|---|---|---|---|
| HSM-9 | Boss 要等到選 Boss Blind 那一刻才抽出；之前觀測裡 Boss 欄位全 0（probe：266/266 次 Boss 前 PreBlind 看不到）。跳過 Big 時又會提前啟用 Boss 效果 | 商店無法針對 Boss 準備；PreBlind 中 Boss 效果（例 Manacle 手牌 -1）提前生效 | 新增 `upcoming_boss`，Ante 開始即抽選並顯示在觀測；只有進入 Boss Blind 才啟用 |
| HSM-10 | 手牌可 > 8（Juggler/Troubadour/Certificate）、Joker 可 > 5（Negative/Antimatter）、消耗品可 > 2（Perkeo 直接 `push` 繞過容量） | 超出部分 agent 看不到也選不到/賣不掉；Perkeo 可無限增長，`remaining()` 可能 underflow | 容量硬上限 = 觀測槽位數（8 / 5 / 2）+ 每步 `enforce_observable_capacity()`；Perkeo 改用 `add()` |
| HSM-11 | Blind 中手牌與牌庫皆空時，沒有任何合法 action_type | MaskablePPO 只能送 no-op 直到 MAX_STEPS | 偵測到無合法動作即判定失敗 |
| HSM-12 | 8 個獨立二元選牌頭無法以 mask 表達「最多 5 張」，選 >5 張時 SELECT 靜默 no-op | 隨機策略約 10% SELECT 被浪費（probe：338/3463） | 保留索引最小的 5 張 |
| HSM-13 | `MAX_STEPS=600` 到上限時回報為 **Lose** 並給失敗懲罰 | 長局被當成輸、value 學到錯的終局；完整 8 Ante 含商店探索容易超過 600 步 | 上限提高到 1500；Python 端改為 truncation（不給懲罰、`TimeLimit.truncated` 讓 PPO bootstrap） |
| HSM-14 | 過 Big Blind 時 `record_hand` 被呼叫 3 次（Gemini push 時重複貼上） | BuildTracker 偏向 Big Blind 致勝牌型 | 只記錄一次 |
| HSM-15 | 商店每一步都給「Joker 不足懲罰」與「存錢獎勵」 | 非 potential-based：缺 Joker 時學到「趕快離開商店」而不是 reroll/買 Joker；這是 Ante 3 天花板的可疑主因之一 | 改為離開商店（NEXT_ROUND）時一次性結算（×3），移除每步存錢獎勵 |
| HSM-16 | ① VecNormalize 統計量從未存檔，每次 resume 都從零開始；② entropy schedule 用累積步數 / 本次步數，resume 時 progress 直接 = 1；③ 中斷時不存檔 | **「接續訓練就變差、能力加不上去」的主因**：每次續訓 reward 尺度與 value function 失配、探索直接掉到下限 | checkpoint 一併存 `*_vecnormalize.pkl` 並在 resume 載入；schedule 以本次起點計算；SIGINT 先存檔 |
| HSM-17 | SELECT 永遠合法 → 策略可 SELECT→SELECT 無限打轉 | 確定性評估 64/64 局卡死到步數上限；配合 HSM-13 會變成「拖到截斷以避免失敗懲罰」的 reward hack | 有選牌時 SELECT 被 mask（引擎端同樣拒絕），必須 PLAY/DISCARD/USE 提交；使用消耗品後解除鎖定 |

## 已知但刻意保留

- 觀測只有 5 個 Joker 槽 → Negative 版本不再提供額外槽位（與原遊戲不同，但避免不可見狀態）。
- MultiDiscrete 各動作頭獨立：非當前 action_type 的參數頭仍會被取樣。HSM-17 讓非選牌步的選牌頭變成確定值，降低梯度雜訊。
- `gamma=0.95`（CLI 預設）對 200~500 步的局只看得到約 20 步，終局勝利訊號傳不回商店決策。Colab notebook 預設改用 0.99 / λ=0.95。

## 驗證

- Rust：`cargo test --lib` 216 passed（新增 9 個狀態機回歸測試）
- Python：`pytest python-env/tests` 121 passed（新增 `test_state_machines.py`，在舊 reward.py 上會失敗）
- `scripts/state_machine_probe.py`：修復後 noop_select 0、boss_hidden_preblind 0
- `scripts/evaluate.py`：smoke 模型確定性評估 0 次步數截斷（修 HSM-17 前 64/64）
