# 狀態機 / 隱藏狀態機審查（2026-12-11）

基於 `fix/training-bottlenecks`（HSM-1 ~ HSM-8 已在該分支）。本次新增 HSM-9 ~ HSM-17。
「隱藏狀態機」指：影響轉移或獎勵、但 agent 觀測不到或 mask 表達不了的狀態。

## 全部狀態機清單

| # | 狀態機 | 位置 | 狀態 / 隱藏變數 |
|---|---|---|---|
| A | 遊戲階段 | `step.rs` `execute_step_logic` | PreBlind → Blind → PostBlind → Shop → PreBlind / End |
| B | Blind 序列 | `state.rs` `next_blind` / `skip_blind` | `blind_type`：None → Small → Big → Boss；skip 只能 Small/Big |
| C | Ante / Boss | `advance_ante`, `select_random_boss` | `ante`, `boss_blind`, **`upcoming_boss`(新)** |
| D | 選牌兩段式 | `selected_mask` | SELECT → PLAY / DISCARD / USE_CONSUMABLE |
| E | 手牌 / 牌庫守恆 | `deal`, `consume_played_and_draw` | deck / hand / discarded |
| F | 商店 | `refresh_shop`, `reroll_shop` | reroll 成本、Chaos 免費 reroll、items、packs、voucher |
| G | Joker 內部狀態 | `JokerState` | Accumulator / Counter / Selzer / Ice Cream ... |
| H | 單步事件閂鎖 | `clear_step_latches` | last_tag_id / last_consumable_id / last_sold_joker_id（HSM-2 已修） |
| I | 回合步數上限 | `MAX_STEPS` | episode_step |
| J | RewardCalculator | `reward.py` | `_prev_info`, `_prev_hand_type`, `_consecutive_discards`, BuildTracker |
| K | VecEnv 自動 reset | `batch_vec_env.py` | session_id、reward calculator reset、terminal_observation |
| L | 訓練迴圈 | `train_sb3.py`, `callbacks.py` | VecNormalize ret_rms、entropy schedule 進度、checkpoint |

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
