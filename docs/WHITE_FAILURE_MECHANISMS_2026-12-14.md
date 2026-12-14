# White 失敗機制與針對性訓練重點（2026-12-14）

## 診斷範圍

本次以 **0.9 發布權重在 0.10 引擎**執行 Red Deck／White Stake 的 5,000 局固定種子診斷，得到 3,413 勝、1,587 敗，勝率 **68.26%**。版本與完整設定見[診斷摘要](../results/2026-12-14_white_failure_replay/diagnosis_summary.json)。這是新面板的基準，不應視為原發布環境的重新認證。

下列六種 Boss 合計有 708 次致命失敗，占全部失敗 **44.61%**。百分比的分母是實際遭遇次數；各 Boss 出現的 Ante、到場牌組強度不同，因此表格適合決定調查順序，不能直接當成同條件難度排名。

## 六種優先機制

| Boss | 敗／遭遇；失敗率 | 引擎實際機制 | 相應訓練重點／待驗證假說 |
|---|---|---|---|
| Violet Vessel | 204／534；38.20% | 目標為 Ante 基礎分的 **6 倍**，即一般 Boss 的 **3 倍**；合法停用後降為基礎分的 2 倍。 | 高門檻前的牌組成長、購物取捨，以及消耗品與出牌時機；尚未證明是缺少特定 Joker。 |
| The Needle | 134／1,301；10.30% | 目標為基礎分的 1 倍，進關先降至 1 手；Burglar 隨後仍可加手，停用 Boss 也會還回被扣手數。 | 單手輸出與出牌時機：是否有可行棄牌或消耗品方案，卻過早交出最後一手。 |
| Amber Acorn | 116／912；12.72% | Joker 翻面並隨機重排；效果仍可生效，但身分／數值觀測被隱藏，自動排序停止。 | 構築對順序與複製鏈的依賴，以及翻面後的資源決策；不能假設模型能看穿並重排隱藏 Joker。 |
| Crimson Heart | 86／591；14.55% | 首手即停用一張 Joker，出牌後補牌時再選目標；單純棄牌不會重抽停用目標。 | 降低對單一關鍵 Joker 的依賴，並在可見停用狀態下調整合法行動。 |
| The Mouth | 86／1,321；6.51% | 第一手鎖定牌型；後續不同牌型得 0 分，仍消耗手數。 | 首手前的準備、後續牌型可重複性與輸出；須先區分違規零分和合法但分數不足。 |
| The Wall | 82／1,305；6.28% | 目標為基礎分的 **4 倍**，即一般 Boss 的 **2 倍**；合法停用後降為基礎分的 2 倍。 | 多手累積能力、開打前資源準備，以及出牌／棄牌取捨。 |

倍率依 `BossBlind::score_multiplier()` 與 `EnvState::required_score()`；特殊行為依下方原始碼索引。所有訓練重點都是待驗證假說，不能由遭遇失敗率直接推出。

## 什麼證據才能支持根因

應從相同的出牌前或商店狀態與 RNG 分支，重播原決策及當時確實可執行的替代行動。比較須保留金錢、槽位、消耗品、棄牌成本與資訊限制，並觀察整個 Blind／整局結果；單手分數增加不一定提高通關率。

- **Violet／Wall：**在原門檻下，證明實際可購買的升級或合法行動能挽救失敗。只降低門檻，只能確認 Boss 的壓力，不能證明原決策錯誤。
- **Needle：**先確認實際手數，再比較立即出牌與先棄牌／使用消耗品。死時還有棄牌，不代表抽牌必然能改善結果。
- **Amber：**記錄洗牌前後順序、複製對象及逐手輸出。研究用的「不洗牌」或「恢復資訊」消融可區分機制影響；要稱為可避免失敗，仍須找到合法替代策略。
- **Crimson：**記錄每手被停用的 Joker。改變停用目標可量出機械影響，但模型不能控制隨機抽選；可改善的原因必須落在實際可行的構築或行動上。
- **Mouth：**記錄首手與後續牌型、被擋下次數及補牌。若替代方案需要目前模型無法指定的手動選牌，應記為巨集／動作空間限制。

反事實結果還須跨多個種子檢查，避免把偶然抽牌當成穩定改進。不同原因可能重疊，不能未經驗證便將失敗百分比相加成互斥的根因比例。

## 模型能改變什麼，觀測又少了什麼

本次設定停用 `SELECT`、`PLAY`、`DISCARD`，具體選牌主要由 `PLAY_BEST`／`DISCARD_BEST` 巨集完成。模型可學購物、消耗品及何時出牌／棄牌，無法只靠權重更新直接指定另一組手牌。`PLAY_BEST` 已把 Mouth 不合規牌型評為 0 分，不能預設失敗是「不懂規則」；若問題在巨集候選或選牌準則，需要另行驗證程式變更。

輸局前，`end_blind_boss_state(false)` 會清除 Joker 的翻面與 Boss 停用旗標。因此終局 EnvInfo 中，Amber 的牌已翻回、Crimson 的停用也已解除。分析最後一手須有出牌前完整狀態與 RNG，或可靠的種子／動作重播；終局摘要本身不夠。

同樣地，留錢不一定是錯誤：Bull 會按金錢增加 Chips，Bootstraps 會按金錢增加 Mult。購物反事實必須扣除這些損失與資源機會成本。

失敗種子混合訓練從 Ante 1 開始，能涵蓋上游構築決策；整體勝率改善仍不能獨自證明上述哪項假說成立。訓練方案與實際結果統一記於[失敗重播摘要](WHITE_FAILURE_REPLAY_2026-12-14.md)及[實驗協定](../results/2026-12-14_white_failure_replay/protocol.json)。

## 原始碼索引

| 檔案 | 對應函式／內容 |
|---|---|
| [game/blinds.rs](../rust-engine/src/game/blinds.rs) | `score_multiplier()`、`disabled_score_multiplier()`、`showdown_bosses()`：分數倍率與 Boss 分組。 |
| [service/state.rs](../rust-engine/src/service/state.rs) | `required_score()`、`after_draw()`、`disable_boss()`、`end_blind_boss_state()`：目標、Crimson、停用及清理。 |
| [service/step.rs](../rust-engine/src/service/step.rs) | `execute_select_blind_logic()`、`apply_boss_blind_start_effects()`、`execute_blind_stage_logic()`：Needle／Burglar、Amber、Mouth 及失敗判定。 |
| [service/play_best.rs](../rust-engine/src/service/play_best.rs) | `optimize_joker_order()`、`estimate_play_score()`、`smart_play_best_mask()`：翻面排序限制與巨集選牌。 |
| [service/observation.rs](../rust-engine/src/service/observation.rs) | `boss_hand_rules()`、`write_compact_observation()`：Mouth 規則、Amber 隱藏欄位與 Joker 停用狀態。 |
| [game/joker.rs](../rust-engine/src/game/joker.rs) | `JokerSlot::is_active()`：翻面不等於效果被停用。 |
| [service/pipeline.rs](../rust-engine/src/service/pipeline.rs) | `calc()`、`evaluate_play()`：複製鏈、依序計分、被擋下的出牌及金錢增傷。 |
