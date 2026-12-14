# Engine 0.11 候選：實作與工程驗收

日期：2026-12-14（台灣時間）

分支：[feat/engine-011](https://github.com/Sunalamye/joker-guide/tree/feat/engine-011)

共同起點：`8be24a0fded4cabc5fb14d367fa44860bb7ec9f6`

**本輪已實作 0.11 的核心正確性修正、可選的 Entity／輔助任務功能，以及可重現的測試、異變、效能與評估工具。完整 Python／Rust suites、所列真 T4 CUDA gates 與 110 個異變案例均通過。** 新模型的多 training-seed 訓練效益、新 holdout 通關率與 HF 推薦仍未驗證，因此這是可審閱的程式候選，不是新冠軍模型發布。

機器可讀結果：[validation_summary.json](../results/2026-12-14_v011/validation_summary.json)。23 個 roadmap 項目的精確範圍、旗標與後置工作見 [ENGINE_0.11_STATUS](ENGINE_0.11_STATUS.md)。

## 1. 修正了哪些實際問題

### Rollout／GAE 的 episode 邊界

雙緩衝排程原先可能把 `done-before` 清掉，使回報計算跨越不同 episode。一般與 pinned 排程都有可重現的受控 fixture；未修正來源各有 6／20 個邊界旗標錯誤，修正後與手算邊界一致。這是程式旗標錯誤數，不能解讀成遊戲敗率。

本輪加入回歸與 production mutation，並讓真正 native rollout、action、事件與 auxiliary labels 在同一環境槽位及時間點對齊。參見 [基線紀錄](../results/2026-12-14_v011/baseline_manifest.json)、[rollout 測試](../python-env/tests/test_rollout_done_boundaries.py) 與 [PPO 異變](PPO_MUTATION_TESTS.md)。

### 自然終局、時間截斷與 PBRS reward

原生事件分別輸出 `terminated`、`truncated`、`win`，並保留時間上限前的真實 post-action snapshot 供 value bootstrap 與 reward 計算。它不再讓時間上限寫入的 End 階段冒充自然死亡。

實際回歸：seed 7 的同一手 `PLAY_BEST` 得分為 108，正常第 1,499 步的 reward 是 `0.35640001297`；在第 1,500 步觸及上限時，舊程式錯算為 `0.0`。修正後兩者 reward 一致，同時外部仍正確看到 truncated／End。原生 Rust 與 Python reward 對拍通過。證據：[native_validation.json](../results/2026-12-14_v011/native_validation.json)、[修正前](../results/2026-12-14_v011/pbrs_regression_before.txt)、[修正後](../results/2026-12-14_v011/pbrs_native_after.txt)。

事件還使用獨立 Blind instance，避免 Hieroglyph／Petroglyph 造成同局相同 Ante／Blind 名稱重現時，把不同關卡標籤混在一起。事件只供標籤／紀錄，不洩漏到 policy observation。完整欄位與 censor 規則見 [TRAINING_EVENT_CONTRACT](TRAINING_EVENT_CONTRACT.md)。

### 非有限更新、額外 optimizer 與計數

eager、minibatch CUDA Graph 與 epoch Graph 均檢查 loss／gradient 的有限性；非法更新跳過 optimizer，不讓 Adam moments 或模型權重前進。SIL、CEM、PPG、critic warmup 的 eager 更新也共用檢查，避免沿用 Graph 的 skip flag。

Epoch 統計使用條件選擇，避免 `NaN × 0` 污染 summary。Auxiliary metrics 對非有限值輸出 `null` 加狀態，避免一次正常處理的 overflow 最後卻在嚴格 JSON 輸出時崩潰。紀錄 attempted、completed、nonfinite-skipped 與 KL-stopped，速度比較使用真正完成的更新。

### Checkpoint／resume 與評估可信度

Checkpoint 保存 model、主／額外 optimizer、normalizer、RNG、AMP scaler／Graph scale、步數及既定 schedule end；optimizer moments 的 padding 也在續訓時適配。CPU 與 T4 都有真正訓練後存檔／續跑，T4 另有固定 minibatch 恢復後更新的對照。

Resume 僅在完整 PPO 更新邊界接續：**環境重新開始，pending／ready auxiliary queue 丟棄**。這是明確契約，不承諾遊戲軌跡逐 bit 接續。舊 hazard objective 與缺少必要 truncation state 的 legacy 訓練後端會明確拒絕。

評估使用完整的精確 64-bit 遊戲 seed 清單，拒絕浮點種子、重複、缺漏或不同面板。Checkpoint 先讀成固定 bytes，再雜湊及載入；避免 `latest` 在兩次讀取間改變。Runner 核對 source／native／reward／device／面板／endpoint 與逐局結果，失敗或不完整的 run 不送去比較，也不自動挑最好 checkpoint。

## 2. 已交付的可選功能

| 功能 | 已完成的工程內容 | 尚不能由本輪推論的結果 |
|---|---|---|
| Encoder AMP／直接組裝 | autocast 涵蓋 encoder；compact／full entity 直接組裝及梯度等價 | 整體訓練 SPS 或不同 GPU 的倍率 |
| Presence mask | 真正存在、翻面、debuff 與空槽分開；空 query 歸零及 masked pooling | mask 一定加速或提高勝率 |
| 手牌 pooling／Cross-Attention | attention token 摘要、保留原 slot 對應、限制 context／inventory memory | 互動資訊縮減是否有策略代價 |
| Pointer heads | entity-aligned 買／賣／選卡／使用打分，保留原 MultiDiscrete 與合法 mask 契約 | Joker 任意排列等價或 Gold Stake 能力提升 |
| 得分 auxiliary | 相關 action-conditioned 單手 symlog score，合法零分、飽和與 invalid masking | 係數 0.1 是最佳值或樣本效率保證 |
| Blind auxiliary | 跨 rollout 等結果、bounded queue／age／censor、由當前 encoder 重算 | 未經 calibration 的輸出是可靠通關機率 |
| 表徵與梯度診斷 | 固定 bank 的 effective rank／activity；加權梯度 norm／ratio／cosine；保持 RNG、mode 與 `.grad` | 低 rank 即是可塑性崩潰，或某個 gradient ratio 是普遍安全值 |
| 推論匯出 | `.pt`／`.safetensors`、config、manifest、固定 bank 與獨立程序 parity | 純推論匯出能用於訓練 resume |
| 實驗 runner | dry-run、7 variants × 3 training seeds、預算／來源／endpoint／CRN gates | 完整訓練矩陣已執行 |

新 auxiliary 與架構功能預設關閉，需明確旗標啟用。終止／截斷、rollout 邊界與數值修正直接生效。`K=6` survival head、事件路由／蒸餾仍依 roadmap 後置，沒有用現有 `auto_forced` 冒充完成。

## 3. 完整測試結果

| 驗證範圍 | 通過 | 失敗／錯誤 | Skip／ignored | 原始證據 |
|---|---:|---:|---:|---|
| 全部 `python-env/tests` | **583** | **0** | **11** CUDA-only skips | [JSON](../results/2026-12-14_v011/python_suite_complete.json)、[JUnit](../results/2026-12-14_v011/python_suite_complete.xml)、[stdout](../results/2026-12-14_v011/python_suite_complete.txt) |
| 真 T4：CUDA training＋gradient diagnostics | **27** | **0** | **0** | [GPU 驗證](../results/2026-12-14_v011/gpu_validation.json)、[JUnit](../results/2026-12-14_v011/cuda_suite.xml)、[stdout](../results/2026-12-14_v011/cuda_suite.txt) |
| Rust Engine library | **440** | **0** | **6** 手動入口 | [完整 Rust 報告](../results/2026-12-14_v011/rust_full_suite.json) |
| Rust Engine doc-tests | **2** | **0** | **3** 明示 ignore 範例 | 同上 |
| Rust PyO3 | **8** | **0** | **0** | 同上 |

完整 Python suite 的 **11 個 CPU skips，全部能按 testcase ID 對應到這次 T4 的 pass**。T4 27 項中還有 16 項診斷測試與 CPU suite 重複，沒有把它們當作新的獨特案例相加。Python suite 包含新增 mutation harness 的 21 個契約測試，170 個來源檔案及已安裝 native artifact 的執行前後 hash 一致。

Rust 採完整 default `cargo test`，沒有以 `--lib` 限縮：Engine binary target 也成功編譯並執行 harness，但本身 0 tests，不當作新增 assertion coverage。Rust 合計 **450 passed、9 ignored**；兩個要求外部 `FUZZ_FILE` 的對拍、SEED／STEP replay、三個手動報告以及三個 ignore 文檔範例沒有執行，沒有計為通過。

T4 gates 包含 encoder 實際 FP16 dtype、合法動作、FP32 eager／Graph 更新對照、joint auxiliary／compiled graph、nonfinite skip、epoch score、固定 minibatch optimizer／scaler 恢復，以及 eager joint／Graph joint／epoch score 三條 CLI 訓練續跑路徑。它們是短程正確性驗證，不是策略能力實驗。

測試環境：CPU Python 3.12.16／Torch `2.15.0+cpu`；T4 Python 3.13.18／Torch `2.14.1+cu130`／CUDA 13.0。未驗證其他 GPU、原生 BF16 或依賴宣告範圍內的每個歷史 PyTorch 版本。

## 4. 異變測試

| 故障集合 | 抓到／宣告 |
|---|---:|
| Entity encoder | 15／15 |
| Auxiliary targets／queue | 24／24 |
| 推論匯出契約 | 12／12 |
| Pointer heads | 6／6 |
| 梯度診斷 | 5／5 |
| 實驗 runner／評估 gates | 17／17 |
| 原生事件／truncation／PBRS | 13／13 |
| PPO 更新／rollout／resume | 14／14 |
| 真 CUDA dtype／finite／統計 | 4／4 |
| **合計** | **110／110** |

這些不是把測試內的預期答案改成錯誤：每個案例修改的是隔離副本的 production source。正常版本必須先通過，再確認測試真的載入指定副本與雜湊；錯誤版本須有實際測試失敗。Compile／import／collection error、timeout、零測試與 GPU skip 均不計 kill。

彙整時發現早期 encoder report 缺少 final import-path／SHA receipt，因此已將舊報告完整移至 history，改用檢入的通用 harness 重跑 15 案。最終正常版本 35 項通過，15 案全部被抓到；16 個程序的 imported source receipt 均核對成功。通用 Python harness 保存的是由真正 JUnit 解析出的 counts 及完整 stdout，沒有保留每個暫存 JUnit XML；receipt 明確記錄這點。

完整稽核：[mutation_summary.json](../results/2026-12-14_v011/mutation_summary.json)；可重新核對的稽核程式：[audit_mutation_summary.py](../results/2026-12-14_v011/audit_mutation_summary.py)。歷史報告、失敗的 harness preflight 與重跑紀錄均保留且排除重複計分。這是已列故障的偵測證據，不能宣稱所有可能錯誤都已排除。

## 5. T4 效能：實際量到多少

使用同一份真正 native rollout bank：4,096 列、同樣 minibatch 順序、同樣 `512,512,256` MLP 寬度、seed 42、T4、reward 與 PPO 參數。每組 10 次 warmup、50 次 steady updates、3 次 profiler，共 63 次實際完成更新；七組共 **441 次完成、0 nonfinite／KL skip**。

| 設定 | PPO update 中位時間 | 相對舊 MLP-only AMP |
|---|---:|---:|
| Entity FP32 | 111.70 ms | — |
| Entity，僅後段 MLP AMP | 105.57 ms | 1.00× |
| Encoder 也納入 AMP | 67.79 ms | 1.56× |
| Encoder AMP＋直接組裝（B1） | **57.13 ms** | **1.85×** |
| B1＋presence mask（B2） | 61.49 ms | 1.72× |
| B1＋CUDA Graph update | 56.72 ms | 1.86× |
| MLP AMP，僅作另一架構的成本參考 | 11.65 ms | 不作等能力比較 |

B1 相對全 FP32 Entity 約為 **1.96×**。Mask 比 B1 多約 7.6% 時間，Graph 比 B1 少約 0.7%；後者差異很小，本輪沒有交錯重複測量或時間差信賴區間。這些時間只包含固定 minibatch 的更新，沒有完整 rollout／傳輸／auxiliary pipeline，不可直接報成整體 SPS 或 time-to-target。

**原先「FP32 一定走未融合 attention」的判斷不成立。** 本次 T4 實際記錄到 memory-efficient SDPA 與 `fmha_cutlass...f32...sm75`；AMP 改用對應 FP16 CUTLASS kernels，未觀察到 FlashAttention。Presence mask 仍處理 34 個 dense token，不等於自動刪除空槽。

原始七份 JSON、stderr、完整命令、kernel、dtype、VRAM、warmup 與所有 windows 都已保存並核對遠端 SHA。完整說明：[T4 比較報告](../results/2026-12-14_v011/profile_gpu_comparison.md)。**本輪沒有 100× 端到端加速、樣本效率或新通關率的證據。**

## 6. 重現入口與交付邊界

先依 [INSTALL](../INSTALL.md) 建置本分支的 native extension，再執行：

```bash
cargo test --manifest-path rust-engine/Cargo.toml
cargo test --manifest-path rust-engine/py/Cargo.toml --no-default-features
PYTHONPATH=python-env/src python -m pytest python-env/tests -q

# 真 CUDA 裝置；不能以 CPU skip 代替。
PYTHONPATH=python-env/src python -m pytest \
  python-env/tests/test_cuda_training.py \
  python-env/tests/test_gradient_diagnostics.py -q

# 新輸出目錄，避免覆寫既有證據。
PYTHONPATH=python-env/src python scripts/run_aux_mutations.py \
  --manifest python-env/tests/mutations/entity_encoder.json \
  --output results/new-encoder-run/encoder_mutation_report.json
PYTHONPATH=python-env/src python scripts/run_script_mutations.py \
  --manifest python-env/tests/mutations/experiment_runner.json \
  --output results/new-runner-run/runner_mutation_report.json
```

其餘異變、profiling、export 與 runner 完整命令見相關文件及各 report。稽核及所有數據依其保存的 source／catalog／native hash 解讀；分支後續變更不會自動獲得這份驗證。

### 仍需正式實驗的部分

- 7 variants × 3 training seeds 的 screening 僅規劃，沒有啟動 105,283,584 步矩陣，也沒有把短測試算作完成。
- 新 holdout 必須在候選與選擇規則凍結後另行評估。已反覆分析的 3,000／5,000 局只能作 development／回歸資料。
- Auxiliary 係數、能力／校準、跨 Deck／Stake 泛化、Endless 與 time-to-target 仍需實測。
- `auto_forced` 目前加總多個 native rewards，但 PPO 每個 decision 只折扣一次；非零 PBRS potential 不因此具有 duration-aware 策略不變性。常用 `terminal_focus` 的 potential 為零，但 comparisons 仍須固定 decision 語意。
- HF 新推薦模型需要完整訓練、能力門檻及上傳後下載核 hash；本輪沒有替換原推薦模型，也沒有將程式候選發布為正式 0.11 tag。

暫用 T4 的成果與清理紀錄另存 [runtime_cleanup.json](../results/2026-12-14_v011/runtime_cleanup.json)。刪除前要求原始結果已讀回核 hash；只處理本次建立的 `jg-v011-validation-t4`。
