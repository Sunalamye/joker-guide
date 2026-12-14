# 0.11 推論模型匯出與獨立驗證

`scripts/export_policy.py` 把可信任的 `fast_ppo` checkpoint 匯出成純推論模型。它會先記錄原始模型在固定觀測集上的輸出，再開一個新的 Python 程序，分別載入 `.pt` 與 `.safetensors`，核對 logits、原尺度 value、合法動作 log probability 與 deterministic actions。只有驗證通過才會發布目的目錄。

## 使用方式

先完成專案安裝；Python 相依套件已包含 `safetensors`。從 repo 根目錄執行：

```bash
PYTHONPATH=python-env/src python scripts/export_policy.py \
  --checkpoint runs/experiment/ckpt_latest.pt \
  --bank results/fixed_observations.npz \
  --out exports/experiment
```

固定觀測檔是 `.npz`，需要以下兩個陣列。其他欄位可以保留，因此 [P01 profiling](UPDATE_PROFILING.md) 的 `--save-bank` 產物可直接使用。

| 陣列 | 格式 | 規則 |
|---|---|---|
| `obs` | `[N, obs_dim]` | 非空、有限數值；寬度須符合 checkpoint 的 compact/full 觀測設定 |
| `mask` | `[N, 78]` | boolean 或精確的 0/1；與同一列 observation 對應 |

匯出器會凍結讀入的 checkpoint 與觀測檔內容並保存 SHA-256；若訓練程序同時替換 `ckpt_latest.pt`，紀錄的 hash 仍對應這次實際讀到的內容。目的目錄必須不存在或為空，既有產物不會被覆蓋。

預設在 CPU 以 FP32 驗證；明確指定 `--device cuda` 可在有 CUDA 的主機執行，同樣使用 FP32，且關閉 AMP / TF32。若沒有 CUDA，指令會失敗，不會改到 CPU 繼續。`--batch-size` 預設 256；`--rtol`、`--atol` 預設均為 `1e-6`，浮點輸出按此容差比較，deterministic actions 必須完全相同。

## 匯出目錄

| 檔案 | 內容 |
|---|---|
| `policy.pt` | 模型參數、完整重建參數、版面與架構指紋；標示 `inference_only=true` |
| `policy.safetensors` | 同名、逐值相同的模型參數，包含必要的持久 buffer；metadata 綁定 config hash |
| `config.json` | 明確解析過的架構旗標、FP32 推論契約、來源 hash、tensor schema、驗證容差 |
| `verification_bank.npz` | 這次使用的固定觀測與 mask 原始檔案內容 |
| `verification_reference.npz` | 序列化前的 logits、value、log probability、deterministic actions |
| `verification.json` | 獨立程序的 PID、裝置、PyTorch 版本、兩種格式各自的最大誤差 |
| `manifest.json` | 產物的 SHA-256、檔案大小與驗證狀態 |

共享 policy/value trunk 的 tensor 會各自複製後寫入，避免 safetensors 因 shared storage 拒絕儲存。重建模型後，trunk 仍按 `shared_trunk` 設定共用。若原 checkpoint 把同一組共享參數的兩個名字保存成不同值，匯出器會直接拒絕。

Entity mask、hand pooling、Cross-Attention、direct gather 與 Pointer 旗標會完整保存並檢查；它們有些不改變權重形狀，因此不能只用 `load_state_dict` 成功作為架構相容證據。Auxiliary / hazard heads 及 PopArt 統計也會按來源設定保存。所有權重，包括推論時沒有使用的 auxiliary heads，都必須是有限數值。

## 再次驗證

匯出目錄含固定觀測及參考輸出，不需要原本的訓練 checkpoint：

```bash
PYTHONPATH=python-env/src python scripts/export_policy.py \
  --verify-export exports/experiment
```

驗證時會先核對 manifest，再按 `config.json` 經 `ActorCritic.from_checkpoint_args` 重建兩種格式的模型、逐值核對兩份參數，最後對固定觀測集執行比較。若改用另一種裝置或 batch size，浮點計算次序可能不同；誤差超過已保存的容差時會明確失敗。

## 使用界線

- 這份報告證明固定觀測集上的序列化與重載一致性，不代表通關率、樣本效率或 GPU 吞吐已經改善。觀測集宜涵蓋不同遊戲階段、空槽、face-down entities 與常見合法動作組合。
- 訓練 AMP 設定另存於 `training_precision` 作為來源紀錄；匯出模型的預設推論仍為 FP32。改成 AMP 推論屬於另一項需比較的執行設定。
- 匯出物不包含 optimizer、reward normalizer、RNG 或 rollout 狀態。`--resume` 會拒絕 `inference_only` checkpoint；新實驗可用 `--init-weights`，並遵守明確的參數重用 whitelist。
- `policy.safetensors` 需要搭配 `config.json` 及相容版本的 `joker_env` 實作。它是參數格式，不是獨立可執行的策略程式。
- 訓練 `.pt` 來源使用 PyTorch checkpoint 載入機制，應只傳入可信任的訓練產物。
