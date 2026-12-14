# Engine 0.11：實作狀態、驗證範圍與實驗入口

更新日期：2026-12-14（台灣時間）

候選分支：[feat/engine-011](https://github.com/Sunalamye/joker-guide/tree/feat/engine-011)

實作起點：`8be24a0fded4cabc5fb14d367fa44860bb7ec9f6`

規格：[0.11 調整路線與驗收規格](ENGINE_0.11_ROADMAP.zh-TW.md)

本輪實測：[工程驗收報告](ENGINE_0.11_VALIDATION.md)、[完整原始結果](../results/2026-12-14_v011/validation_summary.json)。

**目前正式發布版仍為 0.10.0。0.11 已提供正確性修正、可選的執行／架構／輔助任務與驗證工具；新模型的訓練效益和正式推薦仍有獨立門檻。** 本頁不取代既有模型推薦，也不將短測試、模型可載入或 Mean Ante 上升寫成通關率改善。

新增的 encoder AMP、presence mask、手牌 pooling、Cross-Attention、Pointer 與兩個輔助任務均需明確啟用。終止／截斷與 done 邊界等正確性修正則直接生效。舊 `--hazard-coef` 訓練路徑已明確停用；既有含 hazard head 的 checkpoint 仍可用相容設定載入推論。

## 1. 如何讀取狀態

| 標記 | 本頁的意思 |
|---|---|
| 已實作 | 已有可執行程式、參數與對應測試，不等於全部驗收門檻完成 |
| CPU 已驗證 | 已執行對應 CPU／原生測試或工程 smoke；無法替代 CUDA、吞吐或策略能力證據 |
| 工程驗收通過 | 本輪完整 CPU／Rust suite、所列真 T4 CUDA gates 與異變已通過，來源及原始證據綁定於驗收報告；不等於所有硬體、超參數組合或未來改動均已驗證 |
| 待訓練門檻 | 必須完成受控多 training-seed 對照、預先定義的能力／時間指標，必要時再經新 holdout |
| 明確後置 | 本版尚未實作該研究方向，不影響已界定的正確性修正交付 |

結果與來源必須配對閱讀。各 JSON 內的 source／native／checkpoint hash 對應該次執行，不會因分支後續更新自動成為最新版證據。[baseline manifest](../results/2026-12-14_v011/baseline_manifest.json) 記錄共同起點與原始 done 邊界故障；[驗證目錄](../results/2026-12-14_v011/) 保存執行紀錄。完整測試總數由最終驗收紀錄統一整理，本頁不維護另一套合計。

## 2. Roadmap 23 項逐項對照

下表中的「待完成」包含原路線圖較廣的研究驗收，不把已交付的工程工具誤認為策略效益已證實。

| ID／工作 | 目前狀態 | 實作、命令或證據 | 尚需通過的範圍 |
|---|---|---|---|
| **R00** 候選與 protocol 固定 | 工程 gates 通過；已在 T4 產生 schema 2 dry-run 並核對來源／面板 | [training_contract.py](../python-env/src/joker_env/training_contract.py)、[最終計畫](../results/2026-12-14_v011/experiment_plan_final.json)、[dry-run 狀態](../results/2026-12-14_v011/experiment_plan_final.status.json)、[runner 異變](../results/2026-12-14_v011/runner_mutation_report.json) | 完整矩陣沒有執行；未來實際訓練 runtime／native build／輸出位置改變時，須重新產生及審閱計畫 |
| **C01** done／GAE 邊界 | 已實作；CPU 回歸與真 CUDA 訓練整合通過 | [fast_ppo.py](../python-env/src/joker_env/fast_ppo.py) 的雙緩衝 rollout；[test_rollout_done_boundaries.py](../python-env/tests/test_rollout_done_boundaries.py)，含一般／pinned 排程 | fixture 的錯誤旗標數不是遊戲敗率；策略效益仍需對照 |
| **C02** terminated／truncated／win | 核心契約、PBRS 修正及最終原生 build 驗證通過 | [step.rs](../rust-engine/src/service/step.rs)、[training_events.rs](../rust-engine/py/src/training_events.rs)、[原生 event tests](../rust-engine/py/src/event_tests.rs)、[Python 事件／PBRS 對拍](../python-env/tests/test_training_events.py)、[事件契約](TRAINING_EVENT_CONTRACT.md) | `auto_forced` 的多原生步 reward／decision 折扣限制見 §3，不宣稱非零 PBRS 的策略不變性 |
| **C03** 舊 hazard 語意／未支援組合 | 已採明確停用方案；CPU 已驗證 | `fast_ppo.validate_training_options` 拒絕非零 `--hazard-coef`；[joint 測試](../python-env/tests/test_joint_aux_training.py)、[checkpoint 測試](../python-env/tests/test_checkpoint_contract.py) | 沒有把舊 8-Ante hazard 改名為新 survival head；若要重啟，必須另定義 target／censor 契約 |
| **D01** 批次事件輸出 | 已實作；原生／CPU 已驗證 | `BatchEnv.step_fast`／`step_fast_into(..., events_out=...)`、`EVENT_FIELDS`；[test_training_events.py](../python-env/tests/test_training_events.py)、[原生異變測試](NATIVE_MUTATION_TESTS.md) | 事件收集、傳輸與處理的完整 GPU 訓練成本仍須量測；事件只作標籤／紀錄，不加入 observation |
| **D02** 跨 rollout 標籤 | 已實作；CPU／真實事件串流已驗證 | [aux_targets.py](../python-env/src/joker_env/aux_targets.py) 的 `BlindOutcomeBuffer`；[test_aux_targets.py](../python-env/tests/test_aux_targets.py)、[aux 異變報告](../results/2026-12-14_v011/aux_mutation_report.json) | 真正訓練時仍需審閱年齡、censor、容量丟棄與關卡分布；延後資料不回流 PPO objective |
| **P01** 真實模型 profiling | 已實作；CPU 與真 T4 固定 minibatch 比較完成 | [update_profile.py](../scripts/update_profile.py)、[使用說明](UPDATE_PROFILING.md)、[CPU 驗證](../results/2026-12-14_v011/profile_validation.json)、[七種 T4 比較與原始證據](../results/2026-12-14_v011/profile_gpu_comparison.md) | 已量實際 dtype／kernel、暖機、steady windows、成功更新與 VRAM；完整訓練 SPS／time-to-target 仍待量測 |
| **P02** Encoder AMP | 已實作；最終 CPU／T4 數值、動作、更新與 overflow gates 通過 | `--amp --encoder-amp --amp-dtype fp16`；`ActorCritic.encode`、encoder positional dtype；[CUDA 測試](../python-env/tests/test_cuda_training.py)、[GPU 異變](../results/2026-12-14_v011/cuda_mutation_report.json) | 完整訓練的速度與能力回歸；本輪只驗證 T4 原生 FP16，沒有 A100／L4 BF16 證據 |
| **P03** 資料重排／compile | 已實作；CPU 等價／梯度、最終 compiled graph gate 通過 | `--entity-direct`；encoder 的 compact/full 直接組裝；[encoder 測試](../python-env/tests/test_entity_encoder.py)、[encoder 異變報告](../results/2026-12-14_v011/encoder_mutation_report.json)；profiler 的 compiled／graph 模式 | 真實 GPU 端到端成本；compile/capture 時間單列，不由 gather 次數直接推算加速倍率 |
| **O01** 固定表徵探針 | activation／梯度 probe 已實作；CPU oracle 已驗證；較廣診斷部分待補 | [representation_probe.py](../scripts/representation_probe.py)、[gradient_diagnostics.py](../python-env/src/joker_env/gradient_diagnostics.py)、[probe 測試](../python-env/tests/test_representation_probe.py)、[梯度 oracle 測試](../python-env/tests/test_gradient_diagnostics.py)、[工程 smoke](../results/2026-12-14_v011/representation_smoke.json) | checkpoint 複本上的適應能力、參數更新比例，以及正式訓練曲線上的比較；梯度診斷需實測校準，低 rank 本身不能確診可塑性喪失 |
| **H00** joint auxiliary 整合 | CPU 與最終 T4 梯度／短訓練／resume／finite gates 通過 | [aux_training.py](../python-env/src/joker_env/aux_training.py)、[joint 測試](../python-env/tests/test_joint_aux_training.py)、[optimizer 安全回歸](../python-env/tests/test_optimizer_safety.py)、[CUDA 測試](../python-env/tests/test_cuda_training.py)；`--aux-diagnostics-interval` 量測 unscaled weighted gradient ratio／cosine | 正式訓練中的權重校準、joint 更新後政策變化與診斷／總成本；新功能的有限數值通過不等同策略改善 |
| **H01** 實際單手得分頭 | 已實作；標籤／梯度 CPU 已驗證；待訓練門檻 | `--aux-score-coef`；`score_targets`、`score_prediction`、masked Huber；[aux 測試](../python-env/tests/test_aux_targets.py) | `score` 對 `B1` 的多 seed 訓練；固定開發資料預測誤差、能力與時間效益。沒有全候選手牌的反事實標籤 |
| **H02** 當前 Blind 通關頭 | 已實作；標籤／queue CPU 已驗證；待訓練門檻 | `--aux-blind-coef`；`BlindOutcomeBuffer`、當前 encoder 重算、masked BCE | `blind` 對 `B1` 的多 seed 訓練；凍結政策完整結果資料上的 Brier／校準與 censor 分析，才可宣稱當前策略的校準通關機率 |
| **A01** presence／masked pooling | 已實作；CPU 已驗證；待訓練門檻 | `--entity-mask`；隱藏但存在、debuff、Shop／Pack 各型實體、空 query、masked mean 的回歸；[encoder 測試](../python-env/tests/test_entity_encoder.py) | `B2` 對 `B1`。此選項改變模型函數；dense mask 不保證減少算量 |
| **A02** token 縮減 | 手牌 pooling 候選已實作；CPU 已驗證；待獨立消融 | `--entity-hand-pool`；保留原手牌 slot 表示並回填共享 context 更新；[encoder 測試](../python-env/tests/test_entity_encoder.py) | 不在預設 B2／Cross 矩陣中自動啟用；需同硬體、同語意的獨立控制組。尚未做通用 dynamic packing |
| **A03** Cross-Attention | 已實作；CPU 已驗證；待訓練門檻 | `--entity-cross`；固定 inventory/context key-value 集、原 slot query 對應；[encoder 測試](../python-env/tests/test_entity_encoder.py) | `cross` 對 `B2`，兩者都不啟用手牌 pooling；評估互動表達能力與總時間，不用注意力 pair 數代替結果 |
| **A04** Pointer 動作頭 | 已實作；CPU 與含 Pointer 的 T4 組合 gates 通過；待訓練門檻 | `--pointer-head`；[test_pointer_contract.py](../python-env/tests/test_pointer_contract.py)、[Pointer 異變報告](../results/2026-12-14_v011/pointer_mutation_report.json) | `pointer` 對 `B2`；保留 23 個 MultiDiscrete heads、合法 mask、head relevance 與原始 slot 次序，不宣稱 Joker 任意換位等價 |
| **H03** K=6 survival | **明確後置** | 路線圖 §7.4 | 先有 H01／H02 效益，再定義 skip、普通模式成功、Endless 與未觀察視界；本版沒有此新 head／旗標 |
| **A05** 事件路由／蒸餾 | **明確後置** | 路線圖 §8 A05 | 需 profiler、teacher／student 訓練與 time-to-target 證據；現有 `--auto-forced` 不是此項研究的完成證明 |
| **K01** checkpoint／匯出 | 已實作；CPU 獨立程序匯出、T4 固定 minibatch optimizer／scaler 恢復與三路徑 CLI resume 通過 | [training_contract.py](../python-env/src/joker_env/training_contract.py)、[export_policy.py](../scripts/export_policy.py)、[匯出說明](POLICY_EXPORT.md)、[checkpoint 測試](../python-env/tests/test_checkpoint_contract.py)、[匯出異變報告](../results/2026-12-14_v011/export_mutation_report.json) | 推論匯出不可 `--resume`；runtime／aux queues 不還原，不保證遊戲軌跡逐 bit 接續 |
| **V01** 固定條件對照 | runner／精確 CRN／評估 gates、完整 CPU suite 與實際異變通過 | [run_v011_experiments.py](../scripts/run_v011_experiments.py)、[eval_compare.py](../scripts/eval_compare.py)、[protocol 測試](../python-env/tests/test_v011_experiments.py)、[CRN 測試](../python-env/tests/test_eval_protocol.py)、[runner 異變報告](../results/2026-12-14_v011/runner_mutation_report.json) | 完整矩陣仍未執行；仍須各 training seed 的完整 endpoint、配對不確定性、失敗類型與成本 |
| **V02** 新 holdout | **未執行；候選凍結後進行** | 本頁 §7；runner 的 `development_panel.role` | 事前固定候選、選擇／非劣性規則、真正不重疊的遊戲 seed 清單；開發面板不冒充 final holdout |
| **L01** GH／HF 發布讀回 | 候選來源、原始證據與驗收文件交付；正式版本／新模型發布未執行 | 本頁、[工程驗收](ENGINE_0.11_VALIDATION.md)、[匯出說明](POLICY_EXPORT.md)、各來源與產物 manifest | 正式 GH 發布、HF 上傳後下載核 hash、乾淨程序載入；推薦模型另需 V01/V02。既有 0.10 發布與模型推薦保留 |

## 3. 新旗標與資料語意

完整入口為 `PYTHONPATH=python-env/src python -m joker_env.fast_ppo --help`。0.11 的訓練入口要求 `--backend pyo3`，或可解析至該後端的 `auto`。舊 `pyo3-pyreward`／gRPC 缺少所需的時間截斷狀態，會拒絕用於這個訓練器；差分／相容性工具仍保留。原生事件不會因為 Python 套件更新就出現在舊 wheel 中，必須重新建置對應的 `joker_core`。

| 旗標 | 預設 | 實際作用與限制 |
|---|---:|---|
| `--record-events` | 關 | 保存 decision event 與三種工作計數。啟用任一新 auxiliary 時會自動收集事件 |
| `--encoder-amp` | 關 | 讓 encoder 的適用運算進入 autocast；必須同時 `--amp`。CPU 保持 FP32 |
| `--amp-dtype fp16`／`bf16` | `fp16` | T4 使用 FP16；BF16 在訓練器要求支援的 CUDA 架構，不會默默視為 T4 原生 BF16 |
| `--entity-direct` | 關 | 直接組裝 entity 輸入，保留既有 slot／輸出語意；須有 `--entity-attention` |
| `--entity-mask` | 關 | presence mask、空槽歸零與 masked pooling；須有 `--entity-attention`。翻面或 debuff 不等於空槽 |
| `--entity-hand-pool` | 關 | attention 內將手牌摘要為一個 token，再還原原 slot 對應；須有 `--entity-mask` |
| `--entity-cross` | 關 | 限定 attention memory 為 context／inventory；須有 `--entity-mask`。不自動開啟手牌 pooling |
| `--pointer-head` | 關 | 替換與實體對齊的買／賣／選卡／使用頭，保留其餘動作結構；須有 Entity Attention 與 presence mask |
| `--aux-score-coef` | `0` | 正值建立得分 head；由出牌前表示與相關動作預測實際單手 `symlog(score_delta)`，以 masked Huber 訓練 |
| `--aux-blind-coef` | `0` | 正值建立 Blind head；保存原始觀測，等結果確定後由當前 encoder 重算，以 masked BCE 訓練 |
| `--aux-batch-size` | `256` | 延後 Blind batch 固定大小，缺額使用 invalid padding |
| `--aux-max-pending`／`--aux-max-ready` | 各 `32768` | 未解決／已解決資料的容量上限；丟棄有紀錄 |
| `--aux-max-age` | `8` | 以原始樣本的 rollout 更新序號計算年齡，超過上限不再使用；不是遊戲步數，也不是單一 minibatch optimizer 次數 |
| `--aux-diagnostics-interval` | `0` | 每 N 個 eager update attempts 量測主／輔助的 encoder 梯度範數、加權比值與 cosine；0 關閉。需有啟用的 auxiliary，不支援 `--cuda-graph` |

### 有效標籤與邊界

Score 只接受原始 `PLAY`／`PLAY_BEST`、實際打出一手、未標為飽和的 native score 事件。**合法 0 分仍有效**；沒有出牌、未知、飽和或多手聚合不冒充精確單手標籤。先用 float64 計算 symlog，再轉成訓練 target；不使用正規化後 reward 代替遊戲得分。

Blind queue 的 key 包含 run namespace、環境槽位、episode sequence 與 **Blind instance**。Ante／Blind type 只作描述，因為 Hieroglyph／Petroglyph 可能讓同局重複同一顯示 Ante。真正 clear 標為正例，真正敗北標為負例；rollout 截斷、時間上限、未知後續與資料丟棄均為 censor。clear 與 time limit 同時出現時，先結算該 Blind 的正例，再丟棄其餘未完成資料。

延後舊樣本只加入 auxiliary loss。它不帶回舊 PPO advantage／old log-probability，不與新 on-policy rollout 混用。標籤 queue／原生事件細節見 [事件契約](TRAINING_EVENT_CONTRACT.md)。

### `auto_forced`、decision 折扣與 PBRS 的限制

時間截斷的 PBRS 修正已通過回歸：reward 計算使用截斷前的真實 post-action snapshot，並保持 `game_end=0`，避免把被外部上限覆寫成 End 的階段當作自然終局。真正終局與 time-limit bootstrap 仍分別處理。

`--auto-forced` 會把一次政策決策中的多個原生轉移 reward 直接累加；PPO／GAE 的 `gamma` 仍按 **policy decision** 使用一次，並非按原生轉移次數套用 `gamma^k` 的 duration-aware 折扣。當 reward 的 `potential != 0` 時，即使把 `potential_gamma` 設得與 PPO `gamma` 一樣，也不能據此宣稱聚合後仍具有 PBRS policy invariance。截斷修正解決了錯讀 reward state 的問題，沒有改變這個折扣／聚合語意。

常用的 [terminal_focus.json](../configs/reward/terminal_focus.json) 繼承 `potential=0`，因此不涉及上述**非零位勢項**的理論限制。不過 `auto_forced` 仍改變政策決策數與有效折扣時間尺度；受控比較必須固定此選項，或將它列為獨立消融，不能把所有影響都歸給 encoder。

### 會明確拒絕的組合

- `--encoder-amp` 缺少 `--amp`。
- `--deep-sets` 與 `--entity-attention` 同時啟用；或 Entity 選項缺少其所需的 attention／mask。
- 非零 `--hazard-coef`。它不會自動轉成新 Blind 任務。
- 新 score／blind auxiliary 搭配 SIL、CEM、PPG、critic warmup、importance subsampling，或 `--start-mode` 不是 `fresh`。初版把這些學習介入分開驗證。
- Blind auxiliary 搭配 `--epoch-graph`。延後 Blind batch 目前使用逐 minibatch 的 CUDA Graph；score 有獨立 epoch graph gate。
- 非零 `--aux-diagnostics-interval` 搭配 `--cuda-graph`，或沒有啟用任何新 auxiliary；負 interval 亦會拒絕。
- `--ppg-aux-epochs` 搭配 `--shared-trunk`。
- `--resume` 與 `--init-weights` 同時使用；或 warm-start 指向已有 `ckpt_latest.pt` 的輸出目錄。

實驗 runner 另要求 `--compile-update` 同時使用 `--cuda-graph`，且 GPU graph 必須選 `--device cuda`。是否採用 compile／graph，以該環境的驗證結果決定；沒有通過的路徑不因為能解析旗標就視為可發布。

## 4. B0、B1、B2、score／blind 與控制組

| variant | 直接控制組 | 相對控制組只新增 |
|---|---|---|
| `B0` | 正確性修正後的 Entity Self-Attention 基準 | auxiliary、mask、pooling、Cross、Pointer 均關閉 |
| `B1` | `B0` | **執行組合**：`--amp --encoder-amp --entity-direct`；不能把三項總效果稱為純 AMP 效果 |
| `score` | `B1` | `--aux-score-coef 0.1` |
| `blind` | `B1` | `--aux-blind-coef 0.1` |
| `B2` | `B1` | `--entity-mask`，包含 masked pooling；手牌 token 縮減仍關閉 |
| `cross` | `B2` | `--entity-cross` |
| `pointer` | `B2` | `--pointer-head` |

**score／blind 的無 auxiliary control 就是 B1**；兩個係數均為 0。`0.1` 是要被驗證的候選值，不是已找到的最佳值。`B0-MLP`、手牌 pooling、Score＋Blind、Cross＋Pointer 以及最終合併組合沒有偷偷加入這一輪 runner；擴充時需另凍結 protocol 與直接控制組。

### 先產生完整計畫

從已安裝當前原始碼與 native wheel 的 repo 根目錄執行：

```bash
PYTHONPATH=python-env/src python scripts/run_v011_experiments.py \
  --out runs/v011-screen --device cuda \
  --variants B0 B1 score blind B2 cross pointer
```

此命令**只寫出 `protocol_plan.json`**。預設 3 個 training seeds 為 `2026121451`、`2026121461`、`2026121471`；每組要求 5M 步，按 `128 × 128` rollout 對齊為 5,013,504 步。完整 21 組合計 105,283,584 步，低於 120M cap；整個執行另有 6 小時牆鐘上限。這些是預算，沒有承諾能在上限內跑完。

要檢查已知舊面板的實際種子重疊，可追加 `--exclude-seeds /path/to/prior_per_episode.json`，可重複指定多個檔案。未提供檔案時，計畫會如實記錄尚未核對已知面板；新 base seed 的名字本身不是無重疊證明。[已保存的歷史 dry-run](../results/2026-12-14_v011/experiment_plan.json) 綁定舊來源與 schema，已明確標記 [stale](../results/2026-12-14_v011/experiment_plan.status.json)。

本輪另在 T4、已提交的最終 production source 上產生 [schema 2 計畫](../results/2026-12-14_v011/experiment_plan_final.json)，逐 byte 讀回核 hash。它規劃 21 組，512 個 development 遊戲 seed 與 [已觀察的 3,000 局面板](../results/2026-12-14_v011/known_development_seeds.json) 零重疊；[receipt](../results/2026-12-14_v011/experiment_plan_final.receipt.json) 確認沒有建立任何 job／protocol／ledger，沒有開始訓練。這份計畫綁定記錄的 source／native／hardware／輸出路徑，未來正式訓練時須在實際 runtime 重新產生並審閱，不能把它直接視為新硬體的凍結計畫。

### 經檢視後明確執行

提交 production source，並在目標 GPU 重新產生／確認計畫後，使用完全相同設定加上 `--execute`：

```bash
PYTHONPATH=python-env/src python scripts/run_v011_experiments.py \
  --out runs/v011-screen --device cuda \
  --variants B0 B1 score blind B2 cross pointer --execute
```

如果 dry-run 使用過其他參數，執行時也要保留。runner 拒絕未提交的 production 變更、來源／native／reward 漂移、缺少 CUDA、既有訓練目錄、超過 cap，以及與先前審閱不一致的計畫。每個 job 從零訓練；不會自動接續舊 checkpoint 取得額外預算。步數未完整、設定不符、沒有成功 PPO 更新或參數非有限的 endpoint 不會送去評估。

只規劃第一輪 auxiliary 或架構對照時，可使用較小矩陣；每個 variant 仍必須帶上其直接控制組：

```bash
# B1 是 score / blind 的 control；預設仍為 3 個 training seeds。
PYTHONPATH=python-env/src python scripts/run_v011_experiments.py \
  --out runs/v011-aux-screen --variants B0 B1 score blind

# Cross 與 Pointer 各自對 B2；B2 對 B1。
PYTHONPATH=python-env/src python scripts/run_v011_experiments.py \
  --out runs/v011-architecture-screen --variants B0 B1 B2 cross pointer
```

上述命令同樣都只是 dry-run。單 seed／CPU 功能檢查必須標記 `--purpose smoke`；它不會被當成多 seed screening。一般訓練器可用各旗標自行組合，但那不會自動成為已凍結、具有直接控制組的實驗。

## 5. 正確性、效能與表徵如何檢查

### 本地與原生驗證入口

```bash
# 確認 Python schema 與實際 extension 都是本分支的引擎。
python -c "import joker_core; from joker_env.obs_schema import ENGINE_VERSION; print(joker_core.ENGINE_VERSION, ENGINE_VERSION, joker_core.EVENT_SCHEMA_VERSION)"

cargo test --manifest-path rust-engine/Cargo.toml
cargo test --manifest-path rust-engine/py/Cargo.toml --no-default-features
PYTHONPATH=python-env/src python -m pytest python-env/tests/ -q

# 必須在真 CUDA 裝置執行；CPU 上的 skip 不計為 GPU 通過。
PYTHONPATH=python-env/src python -m pytest \
  python-env/tests/test_cuda_training.py \
  python-env/tests/test_gradient_diagnostics.py -q
```

重新建置方式見 [INSTALL](../INSTALL.md)。PyO3 的原生 unit tests 需 `--no-default-features` 才能連結測試程式；正式 wheel 保留 extension-module 建置。GPU gate 包含 encoder AMP dtype／動作合法性、eager 與 graph 更新對照、joint graph／compiled graph、非有限更新跳過與 epoch score 路徑。

最終候選在 Tesla T4、PyTorch `2.14.1+cu130` **27 項通過、0 skip**：10 項 CUDA 訓練 gates，加上 17 項梯度診斷測試。這包含完整 CPU suite 的全部 11 個 CUDA skips；另外 16 個診斷測試為跨裝置重驗，不能當作額外的獨特案例。套件耗時 **233.47 秒**，不是穩態更新時間或訓練吞吐。原始 stdout／JUnit、來源 SHA 與讀回 hash 保存在 [gpu_validation.json](../results/2026-12-14_v011/gpu_validation.json)、[cuda_suite.xml](../results/2026-12-14_v011/cuda_suite.xml)。

異變測試會修改隔離副本的實際 production source。pristine baseline 必須先通過，指定測試必須真的執行且以 assertion 抓到故障；編譯／import 失敗、0 tests 或 timeout 不冒充 kill。本輪 **110 個獨特異變全部被抓到**，含 4 個真正 CUDA 異變；歷史嘗試未重複計數。完整來源／catalog／log 稽核見 [mutation_summary.json](../results/2026-12-14_v011/mutation_summary.json)，重現入口見 [NATIVE_MUTATION_TESTS](NATIVE_MUTATION_TESTS.md) 與 [PPO_MUTATION_TESTS](PPO_MUTATION_TESTS.md)。這些結果證明列出的故障可被偵測，不代表所有錯誤都已排除。

### 真實觀測 profiling

```bash
PYTHONPATH=python-env/src python scripts/update_profile.py \
  --device cpu --threads 1 --entity-attention --entity-mask \
  --net-arch 32 32 --n-envs 4 --n-steps 16 --batch-size 32 \
  --save-bank rollout_bank.npz --output profile_cpu.json

PYTHONPATH=python-env/src python scripts/update_profile.py \
  --device cuda --checkpoint runs/example/ckpt_latest.pt \
  --observations rollout_bank.npz --batch-size 32 \
  --amp --encoder-amp --output profile_gpu.json
```

第二個命令需使用與該 bank 及待測架構相容的 checkpoint；bank 不會自動恢復模型。公平比較固定 checkpoint、bank、minibatch、硬體與其他設定，只改正在測試的因素。`--mode eager|compiled|graph|compiled-graph` 可比較對應更新路徑，使用細節見 [UPDATE_PROFILING](UPDATE_PROFILING.md)。

此工具確實執行主 PPO loss、backward、clip 與 optimizer step，但**不包含 auxiliary 更新或完整訓練 pipeline**。它記錄實際 SDPA operators／CUDA kernels、暖機／編譯／capture、各 steady windows 與成功／跳過更新。不能把固定 minibatch 毫秒數換個名稱就報成整體訓練 SPS。完整訓練的 `metrics.jsonl` 另記 policy decisions、native transitions、completed／nonfinite-skipped optimizer updates、rollout／aux prepare／update 耗時與 queue 統計。

[T4 實測比較](../results/2026-12-14_v011/profile_gpu_comparison.md) 已完成七種設定，綁定 commit `3c38b08694291c253837adb52b9ffa833a541a74`、同一份原生 4,096 列 bank、同一 batch 順序與 `512,512,256` MLP 寬度。B1 的 PPO update 中位時間為 **57.134 ms**，FP32 Entity 基準為 **111.703 ms**，約 1.96 倍固定 batch 運算速度；所有 steady updates 都確實完成，沒有 nonfinite／KL skip。原始 JSON、stderr 與遠端 hash 已逐份讀回核對。此比較沒有訓練能力或端到端加速的結論；MLP 只作運算參考。

這次也確認 **FP32 在此 T4／PyTorch 組合已走融合的 CUTLASS memory-efficient SDPA**，不能把「FP32 必然退回未融合 math attention」當成已證實原因。B2 的 boolean mask 仍保留 34 個 dense token，本次 update 比 B1 慢約 7.6%；Graph 對 B1 僅差約 0.7%，需要完整訓練與重複量測才能判定收益。報告中的 P95 是五個 window 平均時間的百分位，不是個別呼叫延遲的 P95。

### 固定表徵 probe

```bash
PYTHONPATH=python-env/src python scripts/representation_probe.py \
  --checkpoint runs/example/ckpt_latest.pt \
  --observations rollout_bank.npz --device cpu \
  --batch-size 128 --max-samples 2048 --output representation.json
```

Probe 在模型複本上執行，保存固定 bank／checkpoint hash 與選樣索引，不改原模型參數、梯度、train/eval mode 或 RNG。它將 learned entity／CTX／投影／policy／value 特徵與 raw keep／padding 分開；有效實體與空槽也分開。effective rank 定義為**中心化 activation 奇異值的正規化 entropy 指數**，不是 covariance 特徵值的另一種定義；dormancy 使用相對平均絕對活性。

[目前工程 smoke](../results/2026-12-14_v011/representation_smoke.json) 使用 128-step debug checkpoint 與 1,024 個固定原生狀態，僅驗證工具可執行。尚未完成正式學習曲線的表徵比較與適應能力 probe。現有 PPO minibatch approximate KL 也不直接等同額外 auxiliary 更新造成的完整政策位移。

### 主／輔助梯度診斷

[gradient_diagnostics.py](../python-env/src/joker_env/gradient_diagnostics.py) 提供可在固定 batch 使用的 `diagnose_gradients`。呼叫端先以真實 actions、targets、valid masks 計算未經 AMP scaling 的 losses，再在真正 backward／gradient clip 前量測：

```python
from joker_env.gradient_diagnostics import diagnose_gradients

report = diagnose_gradients(
    model,
    primary_loss,  # 已包含這次的 policy、value、entropy，各一次。
    {"score": (score_loss, score_weight), "blind": (blind_loss, blind_weight)},
)
```

這個 API 不執行 forward、不創造標籤。離線使用時，先在 checkpoint 複本和固定、標籤完整的 batch 上建立上述 losses；只有 observation 的 bank 不足以推定得分／通關 target。預設 scope 僅含可訓練的 `encoder.*` 參數，回傳確切名稱與元素數；若要改量共享 MLP，需明確傳入 `parameter_prefixes`，不能把不同 scope 的比值混在一起比較。

量測回傳主 loss 的 L2 梯度範數、每個 auxiliary 的原始／加權範數、加權 auxiliary/main 比值、cosine 與負 cosine 標記；總 auxiliary 先把**加權梯度向量相加再取 norm**，保留彼此抵消的效果。使用 `autograd.grad(retain_graph=True, allow_unused=True)`，不累積到既有 `.grad`，也不改參數、module mode 或 Python／NumPy／Torch RNG；後續真正 backward 仍使用同一圖形。

零 norm 有明確 status。主 norm 為零時比值不定義，任一 norm 為零時 cosine 不定義；這些值以 `null` 保存。非有限 loss／gradient／norm／ratio 也以 `null` 加原因回報，避免 NaN／Infinity 污染 JSON。CPU 使用解析梯度 oracle、向量抵消、side-effect 與 sparse embedding 回歸；實際異變證據見 [gradient_mutation_report.json](../results/2026-12-14_v011/gradient_mutation_report.json)。CUDA RNG 保持另有真正 CUDA 裝置才能執行的 gate。

訓練器可設定 `--aux-diagnostics-interval 100` 做低頻抽樣，結果存於 `metrics.jsonl` 的 `auxiliary.gradient_diagnostics_last`。目前僅支援 eager 更新；此診斷會傳輸梯度至 CPU float64 並同步裝置，成本應併入量測。**工具已可用，但權重校準仍待實際訓練證據**；不把某個比值區間或 cosine 符號當作通用的安全／效益保證，也不自動更改 loss 權重或退火排程。

## 6. checkpoint、resume、warm-start 與純推論匯出

| 操作 | 恢復內容 | 明確不承諾的內容 |
|---|---|---|
| 完整訓練 `.pt` 載入推論 | 模型、架構旗標、observation/action 版面、環境／動作設定 | 推論成功不表示策略變強 |
| 同實驗 `--resume` | model、主 optimizer、reward normalizer、步數／既定 schedule end、迭代與更新計數、已保存 RNG、AMP／graph scale、實際啟用的額外 optimizer | 不還原遊戲 runtime、半個 rollout 或 minibatch 游標，不保證遊戲軌跡逐 bit 接續 |
| `--init-weights` | 明確參數重用；只允許 whitelist 中的 auxiliary／value head 等新建或重設，會回報 missing／dropped | 新 optimizer、normalizer、step 0；不是 resume，也不容許默默隨機補出缺失 encoder／Pointer 權重 |
| `export_policy.py` 產物 | 純推論 `.pt`／`.safetensors`、重建 config、hash 與獨立程序 parity 證據 | **沒有訓練 optimizer／normalizer／RNG／rollout 狀態；`inference_only` 不能 `--resume`** |

0.11 訓練 checkpoint 使用 `checkpoint_format_version=2`。其 resume 語意為：

```text
full_ppo_update_boundary_env_restarted_queues_discarded
```

只在完整 PPO 更新邊界保存並接續。重新啟動環境後，建立新的 run／episode namespace；**pending 與 ready auxiliary queue 都不恢復**，已保存的是診斷統計，不是原環境的待接續軌跡。這是本版採用的明確策略，不將舊 unfinished labels 接到新局。

Resume 會核對架構、auxiliary 係數、關鍵訓練／環境語意與 reward JSON 內容；不能只因 state-dict 形狀相同就切換 presence、Cross、Pointer 或新 reward。`--timesteps` 控制本次追加工作量；原 checkpoint 的 schedule end 保留，不自動把訓練排程延長成另一個實驗。一般訓練器看到輸出目錄已有 `ckpt_latest.pt` 會嘗試 resume，因此新實驗必須用新目錄；受控 runner 則直接拒絕既有 job 目錄。

匯出與重新驗證：

```bash
PYTHONPATH=python-env/src python scripts/export_policy.py \
  --checkpoint runs/example/ckpt_latest.pt \
  --bank rollout_bank.npz --out exports/example

PYTHONPATH=python-env/src python scripts/export_policy.py \
  --verify-export exports/example
```

匯出預設 CPU FP32、關閉 AMP／TF32；新程序分別載入兩種格式，比較 logits、原尺度 value、合法動作 log-probability 與 deterministic actions。來源、固定 bank、參考輸出與所有產物 hash 都保留。格式詳見 [POLICY_EXPORT](POLICY_EXPORT.md)。這個 inference parity gate 與完整訓練的 optimizer／scaler resume gate 分開驗收。

## 7. development、holdout 與發布門檻

Runner 的評估是 **development only**。預設每個完整 endpoint 評估 512 個固定遊戲 seed，所有 variants／training seeds 使用同一清單。實際 64 位 seed 保存為十進位字串；`eval_compare.py` 對重複 seed、缺少 seed、不同面板集合明確報錯，不靜默取交集。

schema 2 runner 已加入 protocol 完整性、development-seed 範圍、完整 ordered panel 與 panel hash、已驗證 endpoint 的 checkpoint hash、結果欄位的嚴格 bool／finite、stdout 摘要對逐局資料，以及最後一次評估後的 source drift 檢查；共享評估 protocol 也記錄 source／native build／device／seed。評估 stdout 的 JSON 與 stderr 警告分開保存，避免無害警告破壞已完成的結果解析。這些追加 gate 的 CPU 回歸與 [17 個實際異變](../results/2026-12-14_v011/runner_mutation_report.json) 已通過，來源已納入本輪工程驗收；測試中的訓練／評估採 mock，不能當成完整訓練矩陣已執行。

先前反覆分析的 3,000／5,000 局都定位為開發／回歸資料。它們可用來查錯或設計課程，不能再充作未看過的最終 holdout。失敗分析需區分自然敗北、外部截斷、非法動作／程式錯誤；Boss 等類別同時報遭遇分母。單憑終局分數不足，不能證明原因是較早買錯 Joker 或存錢過多。舊軌跡也不能直接當成新 PPO rollout。

正式推薦新模型前，至少要完成：

1. 對應的正確性、有限數值、動作合法性、安裝載入與 CPU／CUDA gate。
2. 固定設定、等預算與直接控制組的多 training-seed 對照。報每個 seed，完整紀錄失敗／未達標 run；不只挑最好 checkpoint 或最好遊戲 seed。
3. 候選、checkpoint 選擇規則、能力門檻與可接受退化界線先凍結，再評估真正新且無重疊的 holdout。看過結果後又調參，該面板即轉為 development。
4. 分開報固定模型的遊戲不確定性、training-seed 變異、穩態 SPS、完整 run wall time 與 time-to-target。不同架構／硬體／reward 的倍率不能直接相乘成未實測的「100×」。
5. 若發布 HF 產物，須從已發布位置重新下載、核對 hash，再由乾淨程序重建、推論；完整訓練 checkpoint 與純推論格式標示清楚。

程式發布可依相應工程門檻決定；新模型推薦另等 V01／V02 與下載讀回。`0.11` 的分支、CLI、通過的單元測試、debug checkpoint 或 dry-run 計畫都不代表這些模型門檻已完成。
