# 0.11 T4 固定 minibatch 運算比較

**本次 B1 的完整 PPO minibatch 更新中位時間為 57.134 ms；相同 FP32 Entity 基準為 111.703 ms，約為 1.96 倍運算速度。** 這是固定 batch 的工程量測。它沒有量到完整訓練 SPS、學習速度、通關率或達到相同能力所需時間。

原始資料：[比較 JSON](profile_gpu_comparison.json)、[執行 manifest 與完整命令](profile_gpu_run_manifest.json)。七份原始 report 與七份 stderr 均已從 T4 讀回，逐份核對 SHA-256 與遠端原檔完全一致。stdout 與原始 report 的位元組相同，因此不另外保存重複副本。

本次使用的 [原始 PPO bank](profile_gpu_bank.npz) 也已保存，不再依賴暫用 T4。檔案為 483,340 bytes；[讀回 receipt](profile_gpu_bank_receipt.json) 記錄分塊及完整 SHA-256 核對、ZIP CRC 與 NumPy 載入檢查。這是原始位元組的無損讀回，沒有重新產生資料或重新儲存 NPZ。

## 固定條件

| 項目 | 本次設定 |
|---|---|
| Source commit | `3c38b08694291c253837adb52b9ffa833a541a74` |
| 原生引擎 | `joker_core` 0.11.0，event schema 1；extension hash 見比較 JSON |
| 硬體／套件 | Tesla T4、PyTorch `2.14.1+cu130`、CUDA 13.0 |
| 模型 | 隨機初始化、Torch seed 42；MLP 寬度 `512,512,256`，tanh；沒有載入訓練 checkpoint |
| Observation | compact observation；Entity Attention 為 34 個 token、4 heads、head dimension 16 |
| 固定資料 | 同一個原生 rollout bank，128 環境 × 32 決策，共 4,096 列；每個 variant 使用相同完整 minibatch 與相同列順序 |
| 環境／reward | Red Deck、White Stake、`terminal_focus.json`；raw reward，沒有 RewardNormalizer |
| 其餘設定 | `relevant_heads` 開啟，停用 action types 0/1/2；`auto_forced`、smart tarot、Endless、shared trunk、DeepSets、pooling、Cross、Pointer 與 auxiliary 均關閉 |
| 更新 | 相同 PPO loss／超參數、learning rate `3e-4`、`target_kl=0`；threads 2 |
| 計時 | 每項先暖機 10 次，再量 5 個 windows，每個 window 10 次；另外 3 次 profiler 呼叫 |

Bank 先由 FP32 Entity 模型與真正的原生引擎收集，後續六組只讀取同一檔案；沒有合成 observation、reward、advantage 或 return。Bank SHA-256 為 `1733681547867d875e5caf31b9a0b0bec022d5bf2fae20d545954254b1fdb60f`。其階段分布為 PreBlind 803、Battle 2,273、PostBlind 247、Shop 773；這一份初始政策的資料不能代表所有訓練時期或局面分布。

## 實測結果

表中的 Encoder 與 Policy＋Value 都是 eager forward。即使標為 Graph，也只有 PPO update 使用 CUDA Graph。VRAM 是 `torch.cuda.max_memory_allocated` 的峰值，單位 MiB；它不是保留記憶體，也不是 `nvidia-smi` 的整張卡占用量。

| Variant | Encoder median ms | Policy＋Value median ms | PPO update median ms | Window-mean P95 ms | Peak VRAM MiB |
|---|---:|---:|---:|---:|---:|
| [Entity FP32](profile_gpu_attention_fp32.json) | 30.260 | 35.532 | 111.703 | 111.985 | 1,156.6 |
| [Entity，僅後段 MLP AMP](profile_gpu_attention_mlp_amp.json) | 31.037 | 33.030 | 105.573 | 106.674 | 1,156.3 |
| [Entity，加入 encoder AMP](profile_gpu_attention_encoder_amp.json) | 18.458 | 20.068 | 67.787 | 68.145 | 807.2 |
| [B1：encoder AMP＋direct](profile_gpu_attention_b1.json) | 18.910 | 20.565 | 57.134 | 58.000 | 808.8 |
| [B2：B1＋presence mask](profile_gpu_attention_b2.json) | 20.417 | 22.375 | 61.493 | 63.142 | 806.6 |
| [MLP AMP 運算參考](profile_gpu_mlp_amp_reference.json) | 1.760 | 3.372 | 11.655 | 12.440 | 164.6 |
| [B1＋CUDA Graph update](profile_gpu_attention_b1_graph.json) | 19.261 | 21.029 | 56.719 | 56.866 | 815.7 |

**這裡的 P95 是五個 window 平均時間的第 95 百分位，不是 50 次個別呼叫延遲的 P95。** 每個 window 都實際完成 10 次 optimizer update。每組連同暖機與 profiler 共嘗試 63 次、完成 63 次，optimizer step calls 同為 63；nonfinite／KL skips 都為 0，結束參數皆為有限數值。因此這次沒有以跳過更新取得表面速度優勢。

七組採依序執行，每組一個初始化 seed、一份固定資料。小差異仍可能包含 GPU 時脈、執行順序與計時噪音；沒有交錯重複實驗或時間差的信賴區間。各 window、暖機與 setup/capture 時間均保留在原始 JSON；本次沒有執行 compiled／Inductor variant。

## 哪些判斷獲得支持

- **Encoder AMP 是本次最大的單項差異。** 相對於只有後段 MLP AMP，將 encoder 納入 FP16 autocast，update 從 105.573 ms 降至 67.787 ms，時間減少 35.8%，約 1.56 倍運算速度；VRAM 峰值也下降。
- **直接組裝在 update 上另有收益。** 同為 encoder AMP，加入 `entity_direct` 後從 67.787 ms 降至 57.134 ms，時間減少 15.7%，約 1.19 倍。這一次沒有看到 forward median 改善；不能把整個收益一律歸為 forward 索引或特定一種 kernel。
- **B1 的執行組合約為 FP32 基準的 1.96 倍、舊 MLP-only AMP 路徑的 1.85 倍。** 這兩個數字直接來自同 bank 的 update 時間比，沒有相乘不同架構或假設的樣本效率。
- **Presence mask 在本次有成本。** B2 update 比 B1 增加 7.6%；它改變模型的有效實體／pooling 語意，不能用這一個計時結果判定是否值得。是否改善策略能力仍需 B2 對 B1 的完整訓練消融。
- **本次 Graph 優勢很小。** 56.719 ms 對 57.134 ms，時間差約 0.7%。在這個 batch 與模型上，不足以宣稱 Graph 一定有顯著收益；完整訓練的 CPU 排程與同步成本仍可能不同。
- **MLP 計算更便宜，但它不是等能力控制組。** 11.655 ms 僅提供另一個架構的成本參考，不能推出 MLP 或 Transformer 的樣本效率、最終勝率或 time-to-target。

## SDPA 的實際 kernel：修正原先假設

這個 PyTorch／T4 組合中，FP32 Entity 與 MLP-only AMP 的 Q/K/V 都是 `torch.float32`，但**已經使用融合的 memory-efficient SDPA**。Profiler 記錄到 `aten::_scaled_dot_product_efficient_attention`，以及 `fmha_cutlassF_f32_aligned_64x64_rf_sm75`、`fmha_cutlassB_f32_aligned_64x64_k32_sm75` 對應的 CUDA kernels。

Encoder AMP、B1、B2 與 Graph 的 Q/K/V 為 `torch.float16`，對應 CUTLASS `f16` kernels。本次沒有觀察到 FlashAttention。不能再把「FP32 必然退回未融合 math attention」當作這套實作已驗證的瓶頸原因；實際結果依硬體、PyTorch 版本、shape、dtype 與 mask 決定。

所有 Entity variant 的 Q shape 均為 `[4096, 4, 34, 16]`。只有 B2 傳入 boolean attention mask；它沒有把 34 個 dense token 刪掉。Graph replay 的 CPU SDPA operator 清單為空，但 CUDA kernel 清單仍有 attention kernels，不能把空的 CPU 清單解讀成沒有執行 attention。

## 後續驗收範圍

本次已完成同資料、同批量的真 GPU 計算比較與原始報告核對；沒有啟動多 seed screening，也沒有產生可推薦的新政策。完整訓練還包含環境互動、rollout／傳輸重疊、reward normalization、epoch／minibatch 排程、事件／輔助資料處理與 checkpoint 成本。這些成本，以及正式訓練中有效更新率、模型能力和 time-to-target，仍需獨立量測。

這份證據綁定上列 commit 與 wheel。之後的分支變更不會自動被這次量測涵蓋。以目前數據可以支持 encoder AMP 與 direct 的固定 batch 運算收益；無法支持端到端 100 倍加速或通關率提升。
