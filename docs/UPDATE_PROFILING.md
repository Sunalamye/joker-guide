# PPO 更新效能量測（0.11）

`scripts/update_profile.py` 量測固定 minibatch 的 encoder forward、policy/value forward，以及包含 backward、梯度裁切和實際 `optimizer.step()` 的 PPO 更新。預設暖機 3 次，接著量測 5 個獨立時間窗；每個時間窗執行 10 次。CUDA 會在計時邊界同步。

輸入必須來自原生環境 rollout，或使用者提供的固定觀測 bank。程式沒有隨機／全零觀測的替代路徑，也不會為缺少 PPO targets 的檔案偽造標籤。JSON 中的 `scope` 為 `fixed_minibatch_compute`，`end_to_end_training_sps` 固定為 `null`；這些結果不能當作環境 FPS 或整體訓練 SPS。

## CPU 與原生 rollout

在專案根目錄執行，Python 環境需已安裝當前原始碼建置的 `joker_core` 及 `joker_env`：

```bash
PYTHONPATH=python-env/src python scripts/update_profile.py \
  --device cpu --threads 1 --net-arch 32 32 \
  --n-envs 4 --n-steps 16 --batch-size 32 \
  --save-bank rollout_bank.npz --output profile_cpu.json
```

未指定 `--observations` 時會執行真實 Rust 環境。`--checkpoint` 可載入模型權重及訓練架構；明確提供的架構旗標會覆蓋該設定，權重仍以 strict 模式載入。若修改導致形狀不相容，程式會失敗，避免偷偷以新權重代替 checkpoint。

rollout 會保存模型實際抽樣的動作、old log-probability、value，並以真實 reward 計算 GAE。時間截斷使用原生事件修正後的 terminal observation 進行 bootstrap。此處使用**未正規化 reward**，結果會記錄 `reward_normalization: "none"`；用途是固定工作量的計算基準，並不代表延續 checkpoint 的完整訓練配方。環境種子、原生 transition 數、policy decision 數、階段分布及 reward config 也會記錄。

## 固定觀測 bank

`--save-bank` 輸出不需要 pickle 的 NPZ：

| 欄位 | 形狀與 dtype | 用途 |
|---|---|---|
| `obs` | `float32[B, obs_dim]` | 真實觀測 |
| `mask` | `bool[B, 78]` | 合法動作遮罩 |
| `act` | `int64[B, 23]` | rollout 動作 |
| `logp`, `adv`, `ret`, `val` | `float32[B]` | PPO targets |
| `pre_stage` | `int64[B]` | 原生階段診斷（rollout 輸出） |
| `metadata` | Unicode JSON scalar | 資料來源、種子、標籤定義 |

讀取外部 bank 會記錄檔案 SHA-256 與原始 metadata；`provenance_verified` 會是 `false`，不把檔案自述當作已驗證的環境來源。數值非有限、遮罩非法、動作越界或缺少 PPO targets 都會拒絕。

```bash
# 同一份 bank、固定 seed 會選出相同 minibatch indices。
PYTHONPATH=python-env/src python scripts/update_profile.py \
  --device cuda --checkpoint policy.pt --observations rollout_bank.npz \
  --batch-size 256 --amp --encoder-amp --output profile_cuda.json

# export parity 用的 obs/mask-only bank 只做 forward，不製造 advantage。
PYTHONPATH=python-env/src python scripts/update_profile.py \
  --device cpu --observations export_bank.npz --forward-only \
  --batch-size 32 --output forward_only.json
```

讀取 bank 不會自動恢復建立 bank 時的模型；公平比較需使用相同 checkpoint、架構、minibatch、硬體、precision 與更新設定，並記錄刻意改動的因素。程式會將實際設定及 checkpoint hash 寫進 JSON。

## Entity、AMP 與 CUDA Graph

可選架構旗標包含 `--entity-attention`、`--entity-mask`、`--entity-hand-pool`、`--entity-cross`、`--entity-direct`、`--pointer-head`、`--shared-trunk`。每個布林旗標都有 `--no-*` 形式，可明確覆蓋 checkpoint 設定。`--amp --encoder-amp --amp-dtype fp16` 開啟 CUDA encoder autocast；CPU smoke 會維持 FP32，JSON 會明確區分要求的設定與實際是否啟用 CUDA autocast。

`--mode` 支援：

| 模式 | 更新路徑 |
|---|---|
| `eager` | production PPO loss、backward、梯度裁切、Adam |
| `compiled` | 同一 PPO loss 以 `torch.compile` 編譯，其餘步驟相同 |
| `graph` | production `GraphedUpdate`，包含每次實際 Adam step |
| `compiled-graph` | production `GraphedUpdate` 加編譯 loss |

Graph 模式要求 CUDA。`update_setup_seconds` 與 `warmup_seconds` 分開記錄，編譯／capture 成本不混入 steady window。`--target-kl` 預設 0，讓重複固定 minibatch 的工作量一致；設為正值後，KL early-stop 會單獨計數，不能冒充完成的更新。

本基準只測主 PPO objective。Checkpoint 中存在的 score／blind／hazard 輔助頭會保留載入，但在更新中凍結，JSON 記錄 `auxiliary_training: false` 及相關參數名稱。輔助 loss 和完整 rollout pipeline 的額外成本須以訓練器實測。

## 讀取報告

- `encoder_forward`、`policy_value_forward`、`ppo_update`：暖機、每窗耗時、成功／跳過數量與每次呼叫毫秒數。
- `observed_dtypes`：以 eager hooks 直接觀測 encoder 模組輸出、SDPA 的 Q/K/V／mask dtype 與 shape；不根據 FP16 推測 kernel。
- `profiler.sdpa_operators`：PyTorch profiler 實際記錄的 SDPA forward/backward operator。
- `profiler.sdpa_cuda_kernels`、`cuda_kernels_top40`：實際捕捉的 CUDA kernel 名稱、次數及時間。沒有捕捉到 kernel 就保持空陣列。
- `update_counts_including_warmup_and_profiler`：所有嘗試、完成、非有限跳過、KL 跳過與 optimizer 呼叫數。額外 profiler calls 和暖機更新也明確計入。
- `optimizer_steps_match_completed`、`all_parameters_finite`：完成數必須與 optimizer hook 計數一致，參數必須保持有限。
- `peak_vram_bytes`：從固定 batch 準備完成後開始量測的 CUDA 最大配置量；CPU 為 `null`。

使用 `--trace trace.json` 匯出 Chrome trace；`--profile-steps 0` 關閉 profiler，但保留一般計時。任何更新都未成功，或模型變成非有限，程式以 exit code 2 結束並在已產生的 JSON 中標記 `success: false`。

重複固定 batch 的短測試只能驗證計算路徑與效能；不提供樣本效率、勝率或「100 倍加速」的證據。
