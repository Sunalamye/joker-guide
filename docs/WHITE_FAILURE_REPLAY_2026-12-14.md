# White 失敗診斷與針對性訓練

**狀態：5,000 局診斷與 50 局決策反事實檢查完成；已保存前三個訓練終點，並在經授權的暫用 T4 接續其餘工作。** 最終保留集尚未評估，本文件不宣稱訓練提升。

## 診斷對象與成績

本次使用 **0.9 發布的 White 150M 權重，在 Engine 0.10.0 上測試新的固定種子組**：Red Deck／White Stake、確定性選動作，沿用 smart-tarot、停用動作 `[0,1,2]`，auto-forced 關閉。這不是重算歷史發布的同一批遊戲，不能把差異直接當作版本進退步。

實際完成 **5,000 局，3,413 勝、1,587 敗，勝率 68.26%**；Wilson 95% 信賴區間為 **66.96%–69.54%**，平均 Ante 7.2638。所有敗局的可觀察終局條件都是「出牌次數耗盡且分數未達標」，沒有觀察到步數上限結束。這是終局現象，尚未回答哪個先前決策造成失敗。

資料與版本雜湊見 [診斷摘要](../results/2026-12-14_white_failure_replay/diagnosis_summary.json)。[診斷工具](../scripts/diagnose_seeded_failures.py) 逐局保存 seed、動作與資源變化；約 144 MB 的完整逐局紀錄將另提供壓縮檔。

## 失敗集中在哪裡

**Boss Blind 占 1,359／1,587 敗局（85.63%）**；Ante 6–8 共 1,008 敗局（63.52%），其中 Ante 8 Boss 有 460 局。主要 Boss 如下，依敗局數排列：

| Boss | 敗局／實際遭遇 | 遭遇後失敗率 |
|---|---:|---:|
| Violet Vessel | 204／534 | 38.20% |
| The Needle | 134／1,301 | 10.30% |
| Amber Acorn | 116／912 | 12.72% |
| Crimson Heart | 86／591 | 14.55% |
| The Mouth | 86／1,321 | 6.51% |

「遭遇後失敗率」的分母是實際進入該 Boss 的次數，不是全部 5,000 局，也不是敗局總數。跳過的 Blind 不算遭遇，因降 Ante 等機制再次進入的關卡會重新計數。因此需要同時看失敗數與條件失敗率，不能只挑百分比最高的小樣本。

## 哪些訊號值得回放

- **距離通過不遠的敗局很多：**489 局差距不超過目標的 10%；另有 490 局差 10%–25%，合計占敗局 **61.69%**。整體敗局達標比例中位數為 81.52%。這些適合優先檢查替代出牌、消耗品與之前的準備，但不能假定每局都能靠最後一步救回。
- **725 局仍有棄牌次數（45.68%）：**應檢查當時手牌、Boss 限制與替代動作是否合法；有剩餘次數不代表用掉一定比較好。
- **793 局終局持有至少 $25（49.97%）：**需要回看商店是否存在可負擔且有效的升級。存款有利息，也有依存款增傷的 Joker，不能一概把「沒花完錢」判成錯誤。
- **Joker 數量中位數為 5：**只有 172 局少於 3 張。數量本身不足以判斷組合強度或互相配合的效果。

這些類別可重疊，不能相加成原因占比。證明某個決策有害，需要在相同可見資訊與隨機條件下測試合法替代策略；現有終局紀錄不是可直接還原完整 RNG／遊戲狀態的快照。

## 已驗證的決策反事實：最後一手前先棄牌

從診斷集找出 **263 局**「原本失敗、距目標不超過 10%、終局仍有棄牌」的候選，在看到分支結果前固定選取 seed 數值最小的 **50 局**。先從原 seed 重播全部保存動作，再重播至最後一次 `PLAY_BEST` 前：50／50 的原路徑與前綴核對通過，終局及出牌前 EnvInfo、勝負、Ante、步數一致，當時 `DISCARD_BEST` 均合法。

每局只強制第一個替代動作為 `DISCARD_BEST`，其後交還原始確定性策略，追蹤至同一 Blind 過關或死亡。結果 **13／50 救回當前 Blind，37／50 仍失敗**。其中 46 局分支為棄牌後立即出牌，4 局由原策略再選額外棄牌。13 個救回案例未繼續整局，因此後續是否通關未知。

例如 Ante 7 的 Cerulean Bell 案例，原最後一手累積 **67,866／70,000** 分；相同前綴先棄牌後，累積 **72,927／70,000** 分而過關。這證明該狀態存在能挽救當關的合法替代操作。整批分支卻有 28 局終分比原來更低，不能據此採用「最後一手一律先棄牌」的規則。

這項檢查使用已知原敗局來選擇介入時點，屬於事後反事實診斷；不是可直接部署的策略，也不是新增整局勝率。13／50 只描述這 50 個預選案例，不能外推到全部 263 個候選或 1,587 個敗局。它支持下一步學習「何時值得先棄牌」的決策，而非把剩餘棄牌一概當成錯誤。

完整分支紀錄見 [last_hand_discard_probe.json](../results/2026-12-14_white_failure_replay/last_hand_discard_probe.json)，重現方式見 [probe_last_hand_discard.py](../scripts/probe_last_hand_discard.py)。六種 Boss 的實際規則、巨集限制與需要的根因證據另見 [失敗機制分析](WHITE_FAILURE_MECHANISMS_2026-12-14.md)。

## 已登記的訓練與驗證計畫

以這 **1,587 個失敗 seed** 建立練習集。針對性組每次新局有 **25% 機率**抽取練習題、其餘 **75%**使用新 seed，全部從 Ante 1 開始，讓模型有機會改進導致後期失敗的前期選擇。對照組只使用 fresh 起局。這是抽樣機率，不保證每一小批剛好符合比例。

兩組使用相同初始權重、引擎、獎勵、宏與網路；**各跑 3 個訓練 seed，每次 9,994,240 步**，共 59,965,440 步。保留 256×2 SiLU、MSE、γ=0.997、terminal-focus；不在同次實驗切換 Transformer 或新增 hazard 任務。

兩組共用已修正的 double-buffer episode 邊界，因此相對未微調模型的提升不能全歸功於錯題重播。正式判斷使用與診斷集無重疊的 **3,000 局新保留集**，全部正常開局；比較每個訓練 seed 的「重播組減對照組」勝率差及平均，逐局以 seed 配對。所有預先指定的最終 checkpoint 都評估，不用保留集挑最好的一個；不確定或負向結果不取代發布模型。三個 seed 仍屬 pilot。

完整設定與判定規則見 [protocol.json](../results/2026-12-14_white_failure_replay/protocol.json)、[失敗種子清單](../results/2026-12-14_white_failure_replay/failure_seeds.json)；實作見 [trainer](../python-env/src/joker_env/fast_ppo.py) 與 [起局抽樣](../rust-engine/py/src/lib.rs)。

## 技術驗證與待填結果

已通過引擎 **437 項測試＋2 項文件測試**，既有忽略項為 6 項單元與 3 項文件測試；PyO3 起局抽樣 4 項、診斷 8 項、GAE 邊界 2 項也通過。另用相同明確 seed 比對 20 局，診斷與正式評估的每局勝負、Ante、長度完全一致。這些驗證支持程式與評估一致性，不證明訓練必然有效。

| 結果 | 狀態 |
|---|---|
| 對照組與重播組共 6 次訓練 | 已完成 3 次，各 9,994,240 步；合計 29,982,720 步 |
| 已完成的配對 | seed 2026121411 的 fresh 與 replay；seed 2026121421 的 replay |
| 完成終點數值檢查 | 3 個模型的 model／optimizer／reward normalizer 均為有限值 |
| 失敗種子實際重播 | 兩個 replay 終點分別 14,383 與 14,736 次，共 29,119 次 |
| 新保留集的逐訓練 seed 勝率及配對差 | 0／7 個模型已評估，保留集結果尚未讀取 |
| 整體通關率／早期生存是否改善 | 尚無正式結果 |

接續狀態見 [pilot_status.json](../results/2026-12-14_white_failure_replay/pilot_status.json)。第三次訓練完成後，runner 偵測到另一個訓練程序並退出；已完成的三份 checkpoint 與其紀錄均已保存並核對 SHA256。既有 Runtime 的另一條 Phase 3 排程合計要求 290M 步。

使用者已授權暫用 T4 及成果保存後刪除。High-Mem 配置的新建請求被 Colab 拒絕，因此接續使用 Standard T4：GPU 型號、VRAM、driver、Python、Torch、CUDA、NumPy、native／source hashes 及所有訓練／評估參數一致，CPU 配額由 8 變成 2。這項差異已在讀取任何保留集結果前登記為 [protocol_amendment_001.json](../results/2026-12-14_white_failure_replay/protocol_amendment_001.json)，不稱為硬體完全相同。

來源審查確認種子在平行區前按槽位順序產生，結果依固定索引收集，failure replay 抽樣在整批完成後順序執行；訓練使用固定同步批次，排程按 transition 數量而非時間。另以 2／8 workers 各跑 fresh 與 failure-replay 的固定動作探針，每個設定 6,400 個 native transitions，輸出 bytes 的 SHA 完全一致；沒有 optimizer 更新或保留集讀取。見 [cpu_thread_parity.json](../results/2026-12-14_white_failure_replay/cpu_thread_parity.json) 及 [重現程式](../scripts/check_native_thread_parity.py)。這支持 CPU 配額主要影響吞吐，仍不保證跨 Runtime 的完整 CUDA PPO 逐位元重現。

遷移程式預設拒絕 CPU 差異，只有明示 `--acknowledge-cpu-8-to-2` 才接受這個確切變更；保留原 ledger、每個已完成工作的 GPU／命令／時間／hash，並新增修訂紀錄。只執行三個從未開始的 pending 訓練，總預算仍為 59,965,440 步。

完成後使用 [summarize_failure_replay_pilot.py](../scripts/summarize_failure_replay_pilot.py) 檢查全部 13 個工作，再輸出三組 replay−fresh 配對差。共同遊戲 bootstrap 會保持三組模型對相同 3,000 個 seed 的相關性，不把它們當成 9,000 個獨立遊戲；區間只描述這三對固定模型下的遊戲抽樣不確定性。

另觀察到原先獨立的 Plasma Endless 150M 工作在 125,566,976 個已記錄步數後因 dynamic loss scale 數值溢位停止，仍有 50M／100M checkpoint；這不屬於本實驗，也未被列為完成結果。見[原工作狀態紀錄](../results/2026-12-14_white_failure_replay/preexisting_plasma_job_observation.json)。
