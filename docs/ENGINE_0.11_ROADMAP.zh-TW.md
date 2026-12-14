# Joker Guide 0.11 調整路線與驗收規格

版本：Roadmap 1.0  
日期：2026-12-14（台灣時間）  
用途：交給實作者與獨立驗收者的完整工作計畫。本文定義待完成工作，不代表 0.11 已經實作、訓練或通過驗收。文中的新模組、新設定與新測試，除非標明「既有」，都屬擬新增。

## 0. 版本目標與本次決策

0.11 的目標是交付：

1. 回合邊界、終止／截斷、資料對齊正確的 PPO 訓練基礎。
2. 經量測與驗證的 Entity Transformer 執行優化。
3. 能辨識資料問題與表徵退化的低頻診斷。
4. 標籤與梯度路徑正確、可獨立開關的輔助預測實驗。
5. 可下載、可載入、續訓語意明確的模型與發布文件。

**正式程式發布與新冠軍模型分開判定。** 可靠的程式修正可以發布；尚未證明勝過基準的新模型保留為實驗模型。沒有實測支持的「100×」、「100k FPS 保證」、「<2% 成本」、「95% 勝率」不作為成果或發布承諾。

### 0.1 現行證據與基準

本次於 2026-12-14 約 16:04 台灣時間重新讀取 GitHub：

| 項目 | 已確認狀態 |
|---|---|
| 正式 GitHub Release | v0.9.0 |
| main | 8e8bc276b90016c5c5b5ec241a7002e0b0c138a9 |
| exp/engine-010 | 230df2c440ffd5de99f14515a3733ab3b110ff23 |
| 研究分支 | analysis/white-failure-curriculum-20261214，59708fec8db5184a69db55940aea9ec9912eaf9c |
| 可讀的 0.11 候選分支／PR | 本次尚未看到 |
| 先前已核對的 HF 模型卡 | HEAD c99284dc28d565b2eab55370f4d682b707fb8ce0，標示最新發布模型為 0.9.0 |

實作時優先使用對方實際推送的 0.11 候選 SHA，重新核對差分。若還沒有候選版，以上述 0.10 開發 SHA 作為規劃起點。不要把「0.10 發現的問題」直接寫成「0.11 已證實的問題」。

### 0.2 已確認、必須承接的發現

| 發現 | 證據與範圍 | 0.11 處理 |
|---|---|---|
| double-buffer done 寫入過早 | 受控 CPU 回歸案例 20 個旗標中有 6 個不符；一般／pinned 兩分支均失敗；研究分支修正版兩分支均通過 | 先移植最小修正與回歸案例 |
| 現有 hazard／PPG 輔助更新停止 encoder 梯度 | no_grad 包住 encoder，optimizer 也未納入 encoder | 明確區分 critic 輔助與 encoder 輔助 |
| hazard 無 Ante 8 成敗標籤 | final_ante 夾到 8，passed 為 k < final_ante；Ante 8 死亡也沒有 failed 標籤 | 修正標籤契約，或阻止未支援配置啟用 |
| hazard 將較早 Ante 的時間截斷視為死亡 | 標籤只使用合併後 done 與 Ante，缺少結束原因 | 保留 terminated、truncated、win |
| 快速 rollout 不含全部輔助標籤 | 引擎內有 score_delta、blind_cleared；快速訓練 buffer 未保存完整事件 | 擴充批次事件輸出與 buffer |
| Entity Transformer 已有 LayerNorm | 每 block 兩個 Pre-LN，加最後 attn_ln | 不將「補 LN」當成缺件修正 |
| 翻面 Joker 與空槽都可能沒有 ID | 翻面仍有 face_down 旗標 | presence 不可只測 ID 非零 |

hazard_coef 預設為 0，上一輪 failure-replay pilot 也未啟用。hazard 問題不能倒推為所有既有訓練都失效。

### 0.3 本版的功能政策

| 項目 | 建議政策 |
|---|---|
| PPO 邊界、終止／截斷、checkpoint 語意 | 發布必修 |
| 基本計數、資料契約、可重現測量 | 發布必備 |
| Encoder AMP、等價索引改寫、compile | 通過硬體與數值驗收後採用；保留可診斷路徑 |
| 新 padding mask／masked pooling | 當作表示語意變更，獨立版本與驗證 |
| 單手分數頭、當前 Blind 頭 | 初版預設關閉，各自消融；通過才升級推薦配置 |
| Cross-Attention、Pointer | 獨立架構候選，不同時強制替換 |
| K=6 生存頭、事件分流、蒸餾 | 完成前置量測後的進階工單 |
| ReDo、SpectralNorm、歷史記憶、JEPA／SADL | 有對應診斷證據後研究 |
| failure replay curriculum | 不混入架構基準；先前 pilot 沒有證明優於 fresh control |
| is-subsample | 演算法實驗，不能宣稱為已證無偏的純加速 |

## 1. 整體依賴與可平行工作

~~~mermaid
flowchart TD
    B["固定候選與評估協議"] --> C["修正 PPO 與終止語意"]
    C --> P["量測與執行優化"]
    C --> D["事件資料與表徵診斷"]
    P --> A["架構候選對照"]
    D --> X["單頭輔助實驗"]
    P --> K["發布功能正確性與載入驗收"]
    K --> R["程式發布"]
    P --> V["候選效果與新 holdout"]
    A --> V
    X --> V
    V --> M["新模型推薦與能力宣稱"]
    K --> M
~~~

可以平行做：checkpoint 格式設計、事件資料契約、效能 profiling 工具、評估面板設計。  
必須依序做：先修正共同基準，再做效果比較；先確認標籤，再訓練輔助頭；先固定模型，再做最終 holdout。

圖中的架構與輔助實驗是候選工作線，不是程式發布的必要前置。凡納入發布的功能仍須通過相關正確性與載入檢查；是否有效、是否足以取代舊模型，由另一個模型 gate 判定。

## 2. M0：固定候選、共同基準與實驗協議

### 工作

- 固定 source SHA、native wheel、Python／PyTorch／CUDA 版本與模型 SHA。
- 記錄 GPU 型號、CPU 配額／執行緒、n_envs、n_steps、batch_size、epochs。
- 固定 reward、discount、GAE、macro、smart targeting、auto-forced、KL early-stop 與 optimizer 設定。
- 明確區分從零訓練、同架構續訓與跨架構 warm-start。
- 定義三個計數：policy decisions、native transitions、成功完成的 optimizer updates。
- 設定 checkpoint 選擇規則、開發面板、最終新 holdout 與停止預算。
- 原生 64 位遊戲 seed 以十進字串或其他無損格式保存；不經 JavaScript 浮點數解析再寫回，避免種子清單與重疊查核失真。
- 重現原作者報告的 5.6k–6.2k FPS 所對應的完整條件；若無原始命令與 log，保留為使用者提供數字，不能作正式 baseline。

### 基準命名

- L0：已發布舊模型，用於產品行為回歸。
- B0：修正正確性後、保留原架構的 Entity Self-Attention 訓練基準。
- B0-MLP：同引擎、同設定的 MLP 對照。
- B1：B0 加上已通過的執行優化。
- B2：B1 加上 A01 的 presence mask 與 masked pooling；不自動包含 A02 的手牌摘要或 token 縮減。
- 第一輪 auxiliary 與 A01 各自對照 B1；在固定 A01 語意後，Cross 與 Pointer 各自對照 B2。
- 若 Cross 同時需要 A02，直接對照也須包含相同 A02。否則結果只能稱為整組設計的比較，不能歸因於單一 Cross 改動。

L0 與 B0 的差異可能包含引擎、訓練 bug 修正與訓練歷史。L0 是產品參考，不能直接當作單一新架構的因果控制。

### 交付與完成條件

- 擬新增 results/2026-12-14_v011/protocol.json 與 baseline_manifest.json。
- 每份 log 都能對應固定程式、模型、設定與種子。
- 若候選程式更新，舊結果仍綁舊 SHA；不能替換檔名卻沿用舊成績。

## 3. M1：先完成訓練正確性

### C01：移植雙緩衝 done／GAE 修正

既有檔案：python-env/src/joker_env/fast_ppo.py。  
可承接測試：研究分支 python-env/tests/test_rollout_done_boundaries.py。

- 將本時間步的 done-before 資訊，放在前一個完整時間步兩半環境結果都已完成後保存。
- 分別核對 A、B 半邊的 observation、action、reward、done、value 與 GAE。
- 覆蓋真正終止、時間截斷、最後一步、連續 reset、pinned 與一般路徑。
- 驗證單緩衝／雙緩衝排程語意一致，不以 GPU 浮點逐 bit 一致作不合理要求。
- 只移植邊界修正與相關回歸，不整包帶入 failure replay curriculum。

完成條件：既有錯誤案例在未修版會失敗、修正版通過；正常路徑也通過；之後才能建立 B0。

### C02：將訓練終止語意顯式化

必須保留：

- terminated：真正遊戲終止。
- truncated：外部時間／步數上限。
- win／loss 或等價結束原因。
- 終局前的 observation 與事件。
- reset 後的新局 observation。

GAE、value bootstrap、auxiliary 標籤可使用不同的 valid/nonterminal 定義，但都必須從同一份事件事實推導。不要只保存 OR 過的 done 再猜原因。

完成條件：

- 真正終局不跨入新局 bootstrap。
- 合理的時間截斷按既有定義使用 terminal observation bootstrap。
- auxiliary 不將 truncation 直接標成死亡。
- autoreset 不覆寫上一局分數、Blind 與勝負事件。

### C03：修正既有 hazard 與共享 MLP 組合

- 明確定義每個輸出預測「通過」或「失敗」；名稱、target、文件一致。
- Ante 8 成功與失敗都要有正確語意。
- Endless 不得直接全部夾成 Ante 8 後宣稱仍在預測後續生存。
- 未結束 rollout 為未觀察到完整結果。
- shared_trunk=True 時，vf_net 與 pi_net 是同一物件。若保留額外 hazard optimizer，需驗證其對 policy 的改動，否則拒絕未支援組合。
- 如果新 joint auxiliary 流程取代既有 hazard，提供明確遷移或停用訊息，不默默改寫舊旗標的意義。

完成條件：真贏、真死、truncation、未完成、跨局、Ante 8、Endless 支援邊界均有回歸案例。無法支援的模式應阻止啟用，不能讓已知錯誤配置繼續被當成正式功能。

## 4. M2：建立快速事件資料契約

主要檔案：

- rust-engine/py/src/lib.rs。
- python-env/src/joker_env/fast_ppo.py。
- 擬新增 docs/TRAINING_EVENT_CONTRACT.md。
- 擬新增 python-env/src/joker_env/aux_targets.py。

### 4.1 最小事件欄位

以下是擬新增契約，欄位名稱可依實作調整，但語意必須保留。

| 欄位／事件 | 語意 |
|---|---|
| run_namespace＋env_slot＋episode_sequence | 唯一識別一局；seed 重複、訓練重啟都不能混成同一局 |
| blind_instance | 同 Ante 不同 Blind、重開局都不能混在一起 |
| policy_decision_index | 對齊本次出牌前 observation 與 policy action |
| 原始 action type／parameters | 保留策略真正選的動作，不能只剩巨集展開後最後一個動作 |
| score_delta＋score_valid | 真正出牌得分；合法零分仍是有效樣本 |
| blind_cleared | 真正擊敗本 Blind |
| blind_skipped | 與擊敗分開 |
| terminated、truncated、win／loss | 三種結束狀態不得混合 |
| 終局前 Ante／Blind／stage | autoreset 之後仍可正確回填 |
| native_transition_count | 一次巨集／auto-forced 包含多少引擎步 |
| auto-forced 事件摘要 | 若同一 policy decision 跨多個內部動作，不能只取最後一筆冒充全部結果 |

score 的資料型別、symlog 位置、極端值／飽和行為需要寫入契約；不要在無記錄的情況下把溢位、缺標籤或合法零分都變成 0。

### 4.2 效能與資訊邊界

- 用批次固定形狀陣列；避免每環境每步建立 Python dict。
- 未啟用 auxiliary 時，不要求收集所有大型歷史資料。
- 遊戲轉移與 RNG 消耗順序保持不變。
- 同一初始狀態與動作序列，開／關事件收集的遊戲軌跡應相符。
- 訓練標籤與 policy 輸入分開；不能把下一手結果或目前不可見的身分塞進 policy observation。
- 不為了掛輔助頭直接改變 608 維 observation。若確實需要改觀測，另行升級 schema 與模型相容性，並單獨評估。

### 4.3 跨 rollout 標籤

- 現有短 rollout 不能保證整個 Blind 已結束。
- 尚未得到結果的樣本可放入有上限的待定佇列，依 episode／Blind 識別延後結算。
- 保存必要的原始 observation、動作、episode／Blind key、行為策略版本與資料年齡；不保存跨 optimizer 更新的舊 autograd graph。
- 只把舊樣本用於明確定義的 auxiliary 學習，不把它當成新的 on-policy PPO rollout。
- 記錄資料年齡與生成策略；避免無限制混用舊策略下的存活結果。
- 若因上限丟棄樣本，記錄丟棄比例與階段分布；不能把被丟棄者補成負例。
- 未恢復原環境狀態時，即使曾保存待定佇列，所有尚未得到結果的舊局項目也必須終止為未觀察；不能接到新局等待回填。
- 已完成標註的 auxiliary 資料可依年齡與保留政策恢復。重新開局時使用新的 run／episode namespace，記錄清空與保留數量。

## 5. M3：量測並優化現有 Entity Self-Attention

### P01：建立真正對應模型的 profiling

既有 scripts/update_profile.py 需要擴充；目前預設建構的不是 Entity Attention 實際訓練配置。

使用固定、代表性的真實觀測，包含 Blind／Shop／Pack、不同實體數、翻面、debuff、空槽。分別量測：

- encoder forward。
- PPO forward＋backward＋optimizer。
- rollout／CPU 等待／資料傳輸。
- 整體訓練牆鐘時間。
- GPU 記憶體峰值、dtype、SDPA backend、compile／recompile。
- KL early-stop 與 AMP overflow 導致少做的更新。

雙緩衝存在重疊時，不把各段時間直接相加當成整體時間。Profiler 診斷開銷與無 profiler 的正常 throughput 分開報告。

### P02：讓 encoder 的適合運算進入 AMP

- 檢查 rollout、policy-only evaluation、value-only、PPO update、warmup 與 auxiliary 所有呼叫路徑。
- T4 先測 FP16；其他 GPU 依原生能力與實測比較 BF16／FP16。
- 觀測中的 ID、索引、mask 不得整包轉成半精度。
- 對 QKV、SDPA 輸入、positional embedding 加法、residual、LayerNorm、最後輸出記錄實際 dtype。
- logits／log probability／PPO ratio／loss 的敏感數值路徑保留合適精度。
- FP32 baseline 也要記錄 TF32 設定。
- 實際讀取／量測 backend，不用「開 autocast 就一定 FlashAttention」作驗收。
- 將所有新增 head 納入 AMP unscale、finite 檢查、gradient clipping 與 optimizer 更新。
- 不以「沒有 exception」代表真的在更新：記錄 completed／skipped optimizer steps。

完成條件：沒有非法動作、非有限值或持續跳更新；固定輸入上的輸出、loss、梯度與更新差異符合事前宣告的 dtype 容差；端到端結果支持所宣稱的收益。

### P03：消除已量測的資料重排與小 kernel 開銷

優先順序：

1. 合併可以等價處理的索引與切片。
2. 減少不必要的 cat、重複 materialization 與中間陣列。
3. 配合固定形狀 compile update／policy。
4. 對容易被 compile 或 CUDA Graph 特化的輸入設計穩定資料流。

只有數學等價的重排才算語意保留。新增 padding mask、移除 token、改 pooling、改 attention 結構屬另一類實驗。

完成條件：

- 固定輸入的 forward 與梯度對照通過。
- embedding 共用、重複索引的梯度累加仍正確。
- 新輸入／mask 在 graph replay 時真正更新。
- 納入編譯暖機後的完整訓練時間仍有價值。
- 若提升落在量測噪聲內，保留簡單可維護版本。

### P04：何時算「更快」？

三種數字分開報：

1. 穩態 SPS：含正常採樣與 PPO 更新，暖機另列。
2. 完整 run 的 wall time：含初始化、編譯、必要資料處理與存檔；評估時間另列。
3. 達到事前固定能力門檻的時間。

建議先交錯 A/B 執行 5 個短量測窗，報中位數與變異。約 10% 端到端提升可作「值得擴大驗證」的工程篩選點；這不是保證，也不代表小於 10% 的簡單改寫一律無用。

最終採用由總時間、穩定性、能力與維護成本共同決定。

## 6. M4：表徵診斷先行

擬新增 scripts/representation_probe.py；對固定 checkpoint 複本執行，避免影響訓練 RNG、module mode 或 optimizer。

### 量測對象

- 學到的 entity token、CTX、投影輸出。
- policy MLP、value MLP。
- 實體有效部分與空槽分開。
- 原始 dense 欄位與學到的部分分開。

不要只量包含大量直接複製原始特徵的拼接輸出，否則可能掩蓋學習部分的退化。

### 量測項目

- 固定定義的 effective rank；註明使用 activation 奇異值或 covariance 特徵值。
- 相對平均絕對活性與低活性單元比例。
- 特徵尺度、梯度尺度與參數更新比例。
- 固定狀態上的得分／通關預測能力。
- 在 checkpoint 複本上的小型適應能力探針。

固定探針資料按 stage、Ante、Deck／Stake 分層；另看當前 on-policy 分布。SVD／分項梯度等重診斷低頻執行，開銷單獨計算。

### 判斷與介入

- 低 rank 是線索，不是單獨確診。
- LayerNorm 本來已存在；不盲目再加。
- SpectralNorm、ReDo、其他 regularizer 必須有獨立消融。
- 如果問題來自缺少歷史資訊，另測歷史摘要／recurrent policy；同一時刻的 entity attention 不能自動提供時間記憶。
- 沒有診斷支持時，不把防崩潰機制列為新預設。

## 7. M5：輔助預測頭的第一版

### 7.1 梯度整合：推薦 joint loss

新係數初始預設為 0。依標籤取得時間分成兩條資料路徑：

- 更新前已知標籤：重用同一次 PPO minibatch 已計算的 encoder features。得分頭通常可先走此路徑。
- 延後取得標籤：從有上限的 auxiliary 佇列取出原始狀態與必要動作，使用當前 encoder 額外 forward；不能重用舊計算圖或把舊樣本加入新的 on-policy PPO loss。

兩條路徑可合成 joint loss，用同一次 backward 與同一個主 optimizer 更新。延後 auxiliary batch 使用固定形狀、valid mask 與固定資料年齡上限；額外 forward、buffer 與資料傳輸成本必須列入量測。

總 loss 明確寫成：

\[
L=L_{\pi,\mathrm{clip}}+c_vL_V-c_eH(\pi)
+\lambda_sL_{\mathrm{score}}+\lambda_bL_{\mathrm{blind}}
+\lambda_hL_{\mathrm{horizon}}.
\]

若程式中的 L_PPO 已經包含 value／entropy，不可重複加一次。

CUDA Graph 路徑應有固定形狀的 targets／valid masks。全無有效標籤時 loss 與輔助梯度為 0、不得 NaN，也不應靠動態 Python 分支改變圖形。

共同驗收：

- auxiliary 梯度到達被指定的 encoder 參數。
- head 參數進入 optimizer 與 checkpoint。
- 開關關閉時，不應增加環境 RNG 消耗或改遊戲軌跡；原模型應可重現。
- gradient clip／AMP scale 的順序正確。
- 觀察主任務與各輔助任務的加權梯度範數及 cosine。
- 觀察總更新後 policy KL；不要假定 PPO clip 自動約束 auxiliary 造成的所有變化。
- 若保留舊的獨立 critic auxiliary，名稱與「encoder 輔助」分開，避免誤稱改善 encoder 表徵。

### 7.2 H01：單手得分頭

目標：由出牌前的表示與必要動作資訊，預測該次實際出牌得分的 symlog。

- 先用單輸出 Linear＋Huber 作簡單候選。
- 僅對有效出牌事件計算 loss，合法 0 分也有效。
- 支援當前 macro 使用的 PLAY_BEST；手動 PLAY 若支援則明確納入。
- 若一次 policy decision 內有多次出牌，明確選擇第一手、整個決策區間合計，或保留各手前狀態後逐手監督。不能用同一個決策前狀態冒充每個內部出牌前狀態。
- 若不同選牌動作產生不同分數，輸入須包含對應動作／選牌資訊。
- 不用 normalised reward 替代分數。
- 不以 reset 後新局觀測當作出牌前狀態。
- 只有已執行動作的標籤，不宣稱得到所有候選手牌的反事實評分能力。
- HL-Gauss 分桶屬後續消融，另外定義 bins、範圍與溢出處理。

完成條件：事件數量、有效 mask 與原生得分逐筆一致；finite；能在固定開發集上學到有意義的預測；再檢查 policy 成績與時間效益。

### 7.3 H02：當前 Blind 通關頭

目標：從該狀態開始，依記錄中的行為策略繼續執行時，打通同一個 Blind 的結果。延後標籤可能跨過數次策略更新，初版先將其用作表徵學習訊號。

- clear 正例；真正死亡負例。
- rollout 邊界、尚未結束與 time limit 屬未完整觀察結果。
- 相同 episode＋Blind instance 才能回填。
- 戰鬥階段的適用範圍明確，Shop 不硬套成「目前仍在打的 Blind」。
- 經延後標籤取得的舊樣本需記錄年齡；不重用為新 PPO rollout。
- loss 按有效樣本數平均；記錄 censor／丟棄比例與分布。
- 預測機率要看 Brier score／校準，而不只看大多數都會通關時的 accuracy。

只對已完成且未截斷案例訓練，不保證對全部狀態分布無偏；難局、長局可能更容易被截斷或丟棄。若宣稱是「當前政策的校準通關機率」，須另用凍結政策、獨立且結果完整的資料驗證，並分開報告 censor 與策略年齡。

完成條件：成功、失敗、跨 rollout、跨局、truncation、auto-forced 都符合契約；相對 B1 的受控訓練有實際收益才推薦。

### 7.4 H03：K=6 生存頭，後置研究

先選定以下其中一種語意，不能混用：

- 死亡前還能真正擊敗多少個 Blind。
- 未來第 k 個 Blind 是否能存活／完成。

處理 skip、普通模式成功結束、Endless、未達觀測視界與時間截斷。可研究 masked survival likelihood／hazard，利用已知事件並保留未觀察部分。尚未觀察到第三關，不等於只能過兩關。

在 H01／H02 至少一個有明確效益、事件資料完整後再做。它不是修正型 0.11 發布的前提。

### 7.5 權重與成本規則

對固定一組共享 encoder 參數 theta_E，定義總輔助梯度比：

\[
R=\frac{\left\|\nabla_{\theta_E}\sum_i\lambda_i L_i\right\|_2}
{\left\|\nabla_{\theta_E}L_{\mathrm{main}}\right\|_2+\epsilon}.
\]

採 AMP unscale 後、gradient clip 前的梯度量測；逐頭比例另外記錄，不能把 loss 數值比當成 R。重診斷低頻執行，固定抽樣方法並計入成本。

- lambda=(0.10,0.10,0.05) 可以是候選設定，不能寫成已知最佳值。
- 不假定 symlog／BCE／CE 的 loss 都自然落在 0.1–2。
- 每個 loss 先按有效樣本平均，再量測加權梯度。
- R=0.1–0.3 可當待試範圍；不是普遍理論門檻。
- R 大而同向未必壞；R 小而反向仍可能干擾。
- 不先固定「前30%最有效」或「後半段一定衰減到20%」。
- '<2%' 只作待量測成本目標。額外資料流、forward/backward、診斷都必須算入。
- 若略降 SPS 但更快達到同一能力，仍可有價值。

## 8. M6：架構候選的順序

先以 B1 對照 A01，固定其 presence／masked pooling 語意後命名為 B2。Cross／Pointer 分別與 B2 比較；若額外改 token 摘要，直接對照也必須有相同摘要。保持引擎、reward、macro 與資料分布一致。

### A01：presence mask 與 masked pooling

首先建立每種實體的有效性規格：

- 真空槽。
- 正常實體。
- 翻面／身分隱藏但仍存在。
- debuffed／perishable 等仍佔槽的實體。
- Shop／Pack 中 Joker、消耗品、撲克牌的不同類型。

Joker 不可只用 ID 非零判斷存在；hand、shop、pack 各自依觀測生成規則定義。若現有欄位不足以無歧義辨識，應明確升級 schema，而不是猜測。

SDPA 的 bool mask：True 表示可參與 attention。CTX 始終有效；處理無有效實體、無效 query 輸出與 masked mean 的分母。

**這會改變原模型函數**：舊空槽的 bias／position 可能被模型使用。需要新語意版本與評估，不能當作單純修效能；單加 dense mask 也不保證減少計算量。

### A02：減少 token／改 pooling

- 先看 profiler 與各階段實體占用率。
- 保留決策所需的手牌訊息；不能因為使用 PLAY_BEST 就直接刪掉所有手牌資訊。
- 手牌摘要／Deep Sets pooling 是候選。
- 若做 packing，保留 original slot index 及 Joker 順序語意。
- 檢查固定 bucket／padding 對 CUDA Graph 的影響。
- 評估 real stage batch；不只用全零 synthetic input 報速度。

### A03：Cross-Attention

與 B2 的 self-attention 比較，兩邊使用相同 AMP／compile、presence、pooling 與 token 語意。

- 定義 global／inventory context 與 shop／pack queries。
- 保留手牌摘要、Boss、經濟、順序與消耗品資訊。
- 檢查只做單向 cross-attention 是否損失候選之間或持有實體之間的互動。
- 層數與寬度獨立消融。
- 小序列可能主要花在投影／FFN；不能用 attention pair 數下降直接當整體倍率。

### A04：Pointer／Entity 動作頭

先針對買、賣、卡包選擇等與槽位直接對齊的動作。

- 目前是多個 MultiDiscrete 動作頭，78 是串接後的 mask／logits 寬度，不是單一 78 選 1 的 action 分布。先保留並核對現有 head 結構。
- action type 仍有明確分布。
- 每個 entity score 維持與原始 engine slot 的映射。
- 動作合法 mask 與 head relevance 保留。
- packed／reordered tokens 不能改變執行的實體。
- Joker 的順序具遊戲意義，不宣稱無條件置換等變。
- 若改成真正條件式／自回歸 policy，PPO log probability 必須涵蓋完整條件機率乘積，訓練重算與採樣一致。

恢復逐張選牌是另一個研究方向。現行 macro 已代管大量組合搜尋；恢復手動選牌可能提高策略上限，也會增加探索與決策長度。

### A05：事件分流與蒸餾

僅在 P01 證明 rollout inference 是主要成本後排序。

- 事件分流需真的跳過重 encoder，不能先算完再 torch.where。
- 比較 phase grouping、固定 bucket、混合 batch、重新捕捉 graph 的成本。
- actor 與 critic 的路由／表示要明確；不因輕量 actor 就漏算必要 value。
- 延用上一步 features 的 cache 必須有完整失效條件。
- 巨集／auto-forced 改變 policy decision 數，報兩種步數。
- 可另測 teacher→MLP／Deep Sets student 蒸餾；teacher 準備、蒸餾成本與低機率關鍵動作都要納入評估。

## 9. M7：checkpoint、匯出與續訓契約

主要檔案：fast_ppo.py 的 save／from_checkpoint_args／init／resume、scripts/eval_compare.py、scripts/checkpoint_report.py。若找不到既有統一匯出器，再擬新增 scripts/export_policy.py，不要假定它已存在。

### 三種模式

| 模式 | 必須承諾的內容 |
|---|---|
| Inference | 權重、完整架構與動作／環境設定能重建同一政策 |
| Resume | 相同架構與訓練語意；恢復承諾的 optimizer、normalizer、步數／排程及 AMP 狀態 |
| Warm-start | 明確列出載入／新建／丟棄的參數；新 optimizer 與新實驗紀錄 |

新增 metadata 至少包含：

- checkpoint_format_version。
- source_sha、engine_version、native build／wheel hash。
- observation schema、action mapping、token／presence／pooling 語意版本。
- encoder variant、維度、層數、action head。
- auxiliary target schema、啟用設定與權重排程。
- precision／AMP／TF32 設定。
- reward 與 macro／smart targeting／auto-forced。
- completed optimizer updates、AMP skipped updates。
- resume_semantics。

現有 checkpoint 沒有完整保存所有 scaler、額外 optimizer、RNG 或環境狀態。0.11 應補上實際啟用的訓練狀態；若環境重開，清楚記錄並處理待定標籤，不宣稱原軌跡逐 bit 接續。

0.11 初版只承諾完整 PPO 更新邊界的 resume；不承諾 minibatch 中途原位續跑。未恢復原環境時，尚未完成標註的舊局資料終止為未觀察，已完成標註資料按保留政策恢復，並啟用新的 run／episode namespace。若後續支援中途續跑，再另外保存 permutation、cursor、未完成 rollout 等必要狀態。

不要求為了本版硬做全遊戲快照。必須避免任意 strict=False 掩蓋 encoder／pointer 不相容；遷移只允許明確白名單。

### 驗收

- 新程序載入同一 checkpoint，固定觀測的 logits／value／動作符合預定容差與設定。
- .pt 與 safetensors 的 inference policy 相符。
- 無聲的 fallback、遺失新旗標、隨機重建必要 head 都應失敗。
- 對一份保存的 minibatch 核對載入前後 optimizer／scaler 恢復的更新行為；不要拿重新開局的環境軌跡冒充逐 bit resume。
- 受支援 CPU 與 GPU 路徑可跑；未支援的選項組合提供清楚錯誤。

## 10. M8：實驗、能力與統計驗收

### 10.1 評估資料三層

1. 訓練：所有 gradient、curriculum、failure replay 可接觸資料。
2. 開發／回歸：debug、挑 checkpoint、選超參數與看失敗類型。
3. 最終新 holdout：候選及選擇規則凍結後才執行。

先前已反覆分析的 3,000／5,000 局面板，之後定位為開發／回歸資料。不同 base_seed 名字不保證實際遊戲 seeds 不重疊；核對真正的清單。若看過最終結果再修改模型，該面板就轉成開發資料。

### 10.2 分階段預算建議

以下只是可採用的初始實驗規格，實際執行前固定於 protocol；本路線圖沒有啟動訓練。

| 階段 | 建議工作量 | 可以回答 |
|---|---|---|
| 邏輯與固定 batch 檢查 | 覆蓋相關邊界與實際 forward/backward/update | 是否有可重現程式錯誤 |
| 吞吐初篩 | A/B 交錯，5 個穩態量測窗，另記暖機 | 改動是否比量測噪聲更有價值 |
| 單頭／架構初篩 | 至少3個訓練seed；每run 5M–10M步作初始有限預算，固定開發評估 | 淘汰不穩、無訊號或明顯退化方向；不能據此保證最終勝率 |
| 候選確認 | 僅晉級者跑完整預定學習曲線；步數按B1達標曲線設定 | 相同能力所需時間、能力上限 |
| 最終發布評估 | 凍結模型，共同新遊戲面板；5,000局/固定模型可作White的起點 | 固定模型的泛化及不確定性；Gold通常需另作樣本量規劃 |

不同架構不能假裝從同一組完整權重初始化。可採從零對照，或明確定義同等 warm-start／teacher 資料與成本；不得一邊享有額外預訓練卻算成架構樣本效率。

### 10.3 最小消融矩陣

第一輪：

- B0：修正後原始 Entity Transformer。
- B1：B0＋通過驗證的執行優化。
- B1＋Score。
- B1＋Blind。
- 有支持時再做 B1＋Score＋Blind。

架構輪：

- B2 = B1＋A01，對照 B1，量測 presence／masked pooling 本身的效果。
- B2＋Cross-Attention，對照 B2。
- B2＋Pointer，對照 B2。
- 個別有效時再測 B2＋Cross＋Pointer。
- A02 的 token 縮減另行消融；若與 Cross 綁定，增加 B2＋A02 作直接對照。

最終合併 auxiliary 與架構時再確認交互作用；不能假設各自效果可直接相加。

不同輪沿用相同規則與完整紀錄；一次不把 AMP、mask、Cross、Pointer、aux、reward、GPU 全部一起換。

### 10.4 指標

主要：

- White 完整通關率與共同遊戲種子的配對差值。
- 同能力門檻的訓練 wall time。
- 每個訓練 seed 的結果，而不是挑最好一次。

次要／診斷：

- Mean Ante、各 Ante／Boss 的失敗及遭遇分母。
- Gold 與 Endless 各自的專用指標。
- action legality、時間截斷、NaN／Inf、AMP skip、完成更新數。
- auxiliary loss、校準、valid／censor／丟棄樣本比例。
- 固定探針表徵指標。

5,000 局估計的是固定模型的遊戲分布表現，3 個 training seeds 只提供三次訓練重複，不能把所有局數當成演算法獨立重複。配對 bootstrap 與訓練 seed 變異需分開報告。

### 10.5 晉級規則

- 任一未解決跨局標籤／bootstrap、非法 action 或持續非有限更新：不晉級。
- 純執行優化：數值與行為驗收通過，吞吐收益穩定，且模型能力回歸可接受。
- 若容許非劣性差距，須事先寫入 protocol；White 的界線不能直接套到約1%勝率的 Gold。
- 宣稱「更強」需要新 holdout 支持、訓練種子結果完整；只見 Mean Ante 上升不夠。
- 證據不足就標示「未證明」，保留為實驗選項，不挑有利 seed 或事後改目標。
- 同能力門檻未達到的 run 標示未達標，不能刪除或填虛構時間。
- 不要求每個有益 auxiliary 都完全不掉 SPS；比較總時間與成本。

### 10.6 從失敗統計回到針對性訓練

這是 V01 的一部分，先以開發資料做診斷，不用最終 holdout 挑課程。

1. 先分開程式錯誤／非法動作、外部截斷、正常遊戲敗北。不能把執行錯誤全記成模型輸掉遊戲。
2. 以 Ante、Blind／Boss、Deck／Stake、遊戲階段、得分缺口、手數／棄牌數、經濟與持有實體描述失敗；Boss 等分類都附遭遇次數，避免把常出現的項目誤判為最困難。
3. 分開「終局直接原因」與「較早決策的可能原因」。例如手數用盡且分數不足是事件事實；買錯 Joker、過度存錢或成長不足是待驗假說，需要較早狀態的 replay／控制比較。單靠敗局截圖不能證明因果。
4. 只有穩定、具體的弱點才建立課程候選，並以當前政策重新採樣與 fresh control 比較；舊失敗軌跡不能直接當新的 on-policy PPO 資料。若合法重置到失敗前狀態訓練，另記重置分布與狀態來源，評估仍從正常開局。
5. 課程介入後檢查被針對的類別與其他類別是否一起改善，並以未用來設計課程的面板確認泛化。既有 failure-replay pilot 未證明勝出，因此不能在 0.11 先當成已有效的預設。

可交付 failure_report.json 與可重現案例索引；每個結論標示「事件統計」「待驗假說」或「受控比較支持」。這些報告與 aux loss、表徵 rank 是互補診斷，彼此不能直接當成因果證明。

## 11. 100× 的研究路線與正確計算

0.11 先量清楚目前瓶頸；不預先乘上猜測倍率。

固定工作量的簡化上限：

\[
S_{\mathrm{total}}=\frac{1}{(1-f)+f/S_{\mathrm{part}}}.
\]

有效訓練加速：

\[
S_{\mathrm{effective}}
=\frac{\mathrm{SPS}_{new}}{\mathrm{SPS}_{old}}
\frac{N_{old}(\mathrm{target})}{N_{new}(\mathrm{target})}.
\]

兩個比值必須指向同一對 old／new 系統；含暖機與保存等非穩態成本時，直接用實際 time-to-target 比較。

探索順序：

1. 修正工作量與統計。
2. AMP／資料重排／融合。
3. 真正有益的 token／架構調整。
4. 輔助任務帶來的樣本效率。
5. 若 rollout 仍昂貴，再做路由／蒸餾。
6. 更換 GPU 的收益與成本另列。

T4→L4／A100 不算純軟體收益；Transformer 對 MLP 的樣本效率不能乘上新舊 Transformer 的吞吐比。100× 可以保留為長期研究目標，不能作未量測的版本宣稱。

## 12. M9：GH／HF 發布與回復路徑

### 兩種發布 gate

| Gate | 必要條件 |
|---|---|
| 程式發布 | 相關正確性修正、受支援配置回歸、未支援配置明確拒絕、checkpoint／安裝／載入驗證、文件與版本一致。納入的實驗功能也需符合其資料與數值契約。 |
| 新模型推薦／能力宣稱 | 上述條件，加上候選訓練結果、事前固定的比較規則、凍結後新 holdout、HF 權重與評估讀回。更快、更強等不同宣稱須各有對應證據。 |

沒有架構／aux 優勢或沒有新冠軍，不自動阻擋修正型程式發布。可以先發布可靠程式並維持舊模型推薦；未證實候選只標示為實驗模型。

### GitHub

- 固定 release candidate SHA 後完成必要測試。
- 更新 README、README.zh-TW、REFERENCE、EVALUATION。
- 擬新增 RELEASE_0.11.0.md／zh-TW 與原始結果索引。
- 文件列出支援、實驗與停用的配置。
- 安裝指令從乾淨程序實際執行。
- Rust 改動通過相關 cargo test；reward 改動執行對應 Python 驗證；不以文件敘述取代檢查。
- tag 與 release notes 指向實際已驗證 SHA。

### Hugging Face

- 以獨立 0.11 目錄保存新模型、config、manifest、hash、logs、逐局評估。
- 舊模型保留固定 revision。
- model card 說清楚引擎、牌組、Stake、模式、seed分母、選模規則與速度測試硬體。
- latest_policy 只在對應模型與文件讀回驗證後更新。
- 不只核對檔案存在：重新下載、驗 hash、新程序載入、固定狀態推論、短評估。
- 如果只有程式更新，HF 可以維持舊穩定模型為推薦；實驗模型清楚標示。

### 回復

保存上一穩定 source SHA＋HF revision＋模型 config。發現重大問題時，能把推薦指標切回上一穩定版本；不刪除有問題版本的證據與已發布結果。

## 13. 實作工單總表

狀態均為規劃；已發現的問題不等於本表工作已完成。

| ID | 工作 | 優先 | 依賴 | 主要檔案／交付 | 完成條件 |
|---|---|---|---|---|---|
| R00 | 候選與protocol固定 | P0 | 無 | protocol、baseline manifest | 所有結果可回指固定設定 |
| C01 | done／GAE修正 | P0 | R00 | fast_ppo、既有回歸 | 原失敗案例通過 |
| C02 | term/trunc/win契約 | P0 | C01 | fast_ppo、原生事件 | 終局與截斷無混淆 |
| C03 | 現有hazard修正／禁用未支援組合 | P0 | C02 | aux_targets擬新增 | Ante8、Endless邊界明確 |
| D01 | 批次事件輸出 | P0（aux前置） | C01 | rust-engine/py、fast_ppo | 軌跡不變且事件對齊 |
| D02 | 跨rollout標籤 | P0（aux前置） | D01、C02 | aux_targets擬新增 | 未知不填負例、不跨新局 |
| P01 | 真實模型profiling | P1 | C01 | update_profile | 量到真正瓶頸 |
| P02 | Encoder AMP | P1 | P01 | encoder、fast_ppo | 數值／更新／速度驗證 |
| P03 | 等價資料重排與compile | P1 | P01 | encoder、fast_ppo | forward/backward與效能通過 |
| O01 | 固定表徵探針 | P1 | R00 | representation_probe擬新增 | 不污染訓練且可比較 |
| H00 | joint aux梯度與圖形整合 | P1 | D01、C02、P02適用部分 | fast_ppo | 到encoder、正確scale/clip |
| H01 | 得分頭 | P1實驗 | H00 | score target/head | 單獨對照 |
| H02 | Blind頭 | P1實驗 | H00、D02 | blind target/head | censor、資料年齡與校準正確 |
| A01 | presence／pooling | P1實驗 | P02、P03 | encoder、觀測規格 | 隱藏／空槽／順序正確 |
| A02 | token縮減 | P2實驗 | A01、P01 | encoder | 訊息與索引映射保留 |
| A03 | Cross-Attention | P2實驗 | A01 | encoder | 對B2公平對照；同樣token語意 |
| A04 | Pointer動作頭 | P2實驗 | A01 | ActorCritic、action mapping | 對B2比較；採樣／log_prob／slot一致 |
| H03 | K=6生存 | P2研究 | H01/H02證據、D02 | target/head | 完整終止語意 |
| A05 | 事件路由／蒸餾 | P2研究 | P01、候選模型 | 路由或student | time-to-target與成本支持 |
| K01 | checkpoint／匯出 | P0發布 | 功能設定固定 | fast_ppo、report/export | 載入／resume／warm-start清楚 |
| V01 | 固定條件對照 | P0模型推薦 | 對應候選通過 | eval_compare等 | 原始資料與不確定性 |
| V02 | 新holdout驗收 | P0模型宣稱 | 候選凍結 | protocol、逐局結果 | 不調參污染 |
| L01 | GH／HF發布讀回 | P0發布 | 程式：K01與相關正確性；模型推薦：另加V01/V02 | docs、model card、manifest | 兩種gate各自通過；下載能使用 |

P0／P1／P2 表示工程優先順序，不代表所有 P2 都必須等到 0.12；已通過驗收者可納入 0.11，未證實者保持實驗狀態。

## 14. 停損與交接格式

每張工單回報：

- 固定來源 SHA 與變更摘要。
- 執行命令、硬體／套件、訓練與評估種子。
- 預期結果、實際結果、可重現案例。
- 是否改變模型函數、演算法或只有執行方式。
- 尚未覆蓋範圍。
- 合併／維持實驗／退回的理由。
- 下一個可執行工單。

已完成 gate 就前進；僅在有具體剩餘風險時增加測試，不為了形式反覆跑相同檢查。受阻時留下原因與可復現資料，切到無相依的可執行工單。

### 可直接交給實作者的摘要

以實際 0.11 候選 commit 為起點，先核對並移植雙緩衝 done／GAE 修正；建立終止／截斷與原生事件契約；建立正確性修正後的 B0。同步量測真正的 Entity Transformer，逐項驗證 Encoder AMP、資料重排與 compile，形成 B1。得分頭在即時事件與共同梯度整合完成後即可單獨測；Blind 頭另完成延後標籤、當前 encoder 重算與資料年齡限制；長視界頭後置。A01 相對 B1 單獨評估，其固定語意命名 B2，Cross 與 Pointer 各自對照 B2。程式在相關正確性、checkpoint／export／resume、安裝載入與文件驗收後即可發布；新模型推薦及能力宣稱另等訓練對照、凍結後新 holdout 與 HF 下載讀回完成。每項結果保留原始資料，未證實的倍率與勝率不寫成成果。

## 15. 主要來源

### 專案原始碼與既有證據

- [GitHub releases](https://github.com/Sunalamye/joker-guide/releases)
- [0.10 fast_ppo.py，固定 SHA](https://github.com/Sunalamye/joker-guide/blob/230df2c440ffd5de99f14515a3733ab3b110ff23/python-env/src/joker_env/fast_ppo.py)
- [0.10 encoder.py](https://github.com/Sunalamye/joker-guide/blob/230df2c440ffd5de99f14515a3733ab3b110ff23/python-env/src/joker_env/encoder.py)
- [0.10 observation.rs](https://github.com/Sunalamye/joker-guide/blob/230df2c440ffd5de99f14515a3733ab3b110ff23/rust-engine/src/service/observation.rs)
- [0.10 native PyO3 interface](https://github.com/Sunalamye/joker-guide/blob/230df2c440ffd5de99f14515a3733ab3b110ff23/rust-engine/py/src/lib.rs)
- [0.10 methods.py，importance subsampling](https://github.com/Sunalamye/joker-guide/blob/230df2c440ffd5de99f14515a3733ab3b110ff23/python-env/src/joker_env/methods.py)
- [done／GAE 回歸測試](https://github.com/Sunalamye/joker-guide/blob/59708fec8db5184a69db55940aea9ec9912eaf9c/python-env/tests/test_rollout_done_boundaries.py)
- [既有 failure-replay protocol](https://github.com/Sunalamye/joker-guide/blob/59708fec8db5184a69db55940aea9ec9912eaf9c/results/2026-12-14_white_failure_replay/protocol.json)
- [既有 pilot 結果](https://github.com/Sunalamye/joker-guide/blob/59708fec8db5184a69db55940aea9ec9912eaf9c/results/2026-12-14_white_failure_replay/pilot_summary.json)
- [HF 模型卡固定版本](https://huggingface.co/Soane/joker-guide-checkpoints/blob/c99284dc28d565b2eab55370f4d682b707fb8ce0/README.md)

### 官方技術文件與原始研究

- [PyTorch SDPA：mask、backend 與數值限制](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch AMP examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)
- [PyTorch CUDA semantics／CUDA Graph](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html)
- [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264)
- [UNREAL：Reinforcement Learning with Unsupervised Auxiliary Tasks](https://arxiv.org/abs/1611.05397)
- [The Dormant Neuron Phenomenon in Deep Reinforcement Learning](https://proceedings.mlr.press/v202/sokar23a.html)
- [Understanding Plasticity in Neural Networks](https://proceedings.mlr.press/v202/lyle23b.html)
- [Adapting Auxiliary Losses Using Gradient Similarity](https://arxiv.org/abs/1812.02224)
- [SADL 原始論文](https://arxiv.org/abs/2611.21596)

研究文獻支持診斷與實驗方向，不構成本專案預期倍率、勝率或最佳超參數的證明。

