# 0.11 PPO 更新與事件對齊：異變測試

這組測試修改隔離副本中的 `python-env/src/joker_env/fast_ppo.py`，驗證回歸測試能否發現具體的訓練錯誤。故障定義在 `python-env/tests/mutations/fast_ppo.json`；執行結果與逐案輸出分別位於 `results/2026-12-14_v011/fast_ppo_mutation_report.json`、`fast_ppo_mutations/`。

## 重現

需先安裝與目前 Rust source 相符的 `joker_core` extension，再從專案根目錄執行：

```bash
PYTHONPATH=python-env/src python scripts/run_aux_mutations.py \
  --manifest python-env/tests/mutations/fast_ppo.json \
  --output results/2026-12-14_v011/fast_ppo_mutation_report.json \
  --timeout 180
```

Runner 先在未修改的副本執行 catalog 涉及的測試 selectors，再為每個異變建立一份全新的 Python package 副本，只執行該故障指定的測試。本節的 14 個 PPO 異變使用 CPU；真正 CUDA 路徑的獨立證據見下方。

## 已執行結果

2026-12-14 這次執行採整個相關測試檔案作 pristine baseline，結果為 **65 passed、0 failed、0 errors、0 skipped**；14 個 declared mutations 全部產生真正測試失敗，**14 killed、0 survived、0 compile/import/collection errors、0 timeout**。後續 runner 改為精確執行 catalog selectors，因此重跑的 baseline 數量以當次 report 為準。共享 `fast_ppo.py` 的 SHA-256 在整批執行前後一致：`7386437a6b8669fd0d2a0480dfc4ce7ba08886dd18a5ae20fcc4d084bd3923f0`。

PPO10 的續訓實際走到 Adam 更新，觀察到未適配的 1,797／1,856 維 moments 衝突；PPO13 的真實 joint training 則在 action／native event 不一致時明確失敗。兩者的子程序均已核對隔離後 production source 路徑與雜湊。

## 來源隔離與計分

每個 pytest 子程序先確認實際 import 的 production 檔案路徑與 SHA-256。會另外啟動訓練子程序的測試，依該次已 import 的 `fast_ppo.__file__` 決定 `PYTHONPATH`，並在訓練子程序再次驗證來源路徑與雜湊；不能偷偷回到共享工作樹的正常版本。雙緩衝的 AST 測試同樣讀取該次實際載入的 production source。

以下條件須全部成立才算 `killed`：

1. 未異變 baseline 通過。
2. 替換字串唯一命中，異變後程式能編譯及 import。
3. JUnit 回報至少一項真正測試失敗，且沒有 collection／fixture errors。
4. 執行結束後，共享 production source 的 SHA-256 保持不變。

逾時、無法編譯、無法 import、零個測試、collection errors 與無效替換都不算擊殺。每次實際執行的結果以 report 為準，不能用 catalog 的案例數推論測試通過。

## 覆蓋的故障

| ID | 注入的 production 錯誤 | 檢查方式 |
|---|---|---|
| PPO01 | 雙緩衝 rollout 清空 done-before | 執行 production rollout／GAE，與手算的 episode 邊界回報對照 |
| PPO02 | 得分頭 detach encoder features | PPO 主損失為零時，實際 `_loss_impl` 的 score 輔助項仍必須更新 encoder |
| PPO03 | Blind 頭 detach encoder features | 同上，以實際 native Blind outcome 驗證 encoder 與 Blind 頭都更新 |
| PPO04 | 得分頭使用無關動作參數 | 只改無關 action head，不應改變同一出牌的得分預測 |
| PPO05 | PPO `_loss_impl` 漏掉輔助損失 | 主損失為零，score／Blind 輔助項仍須有非零有限損失與 encoder 更新 |
| PPO06 | BUY pointer 把商店 slot 順序反轉 | 逐格對照已知 entity/query 內積與引擎 slot 順序，保持 shape 相同 |
| PPO07 | eager optimizer 跳過非有限檢查 | 非有限 loss／gradient 不可改權重或建立 optimizer moments |
| PPO08 | 只檢查 gradient，不檢查 loss | `Inf`／`NaN` loss 配有限 gradient 仍須被拒絕 |
| PPO09 | eager extra update 沿用 Graph 的 skip flag | 合法更新確實執行，完成後恢復原 Graph flag |
| PPO10 | 續訓 extra optimizer 未適配 padding | align 0 → 64 真正續訓 PPG，舊 moments 保留且新欄位正確補齊 |
| PPO11 | 允許缺少明確截斷狀態的 legacy 後端訓練 | 實際 parser 參數通過訓練驗證入口時應明確拒絕 |
| PPO12 | 重新接受不完整的舊 hazard objective | 訓練前即明確拒絕舊目標，避免靜默採用錯誤標籤 |
| PPO13 | 雙緩衝 events 放進另一半 observation | 真正 native rollout、joint auxiliary 與 checkpoint/resume 整合驗證 |
| PPO14 | 回報完成卻未呼叫 optimizer step | 合法更新後權重與 Adam step 必須確實前進 |

`test_training_updates.py` 另外實際執行 SIL、CEM、PPG 與 critic warmup 的短 CPU 訓練，核對完成／略過計數、extra optimizer 狀態、更新路徑切換的續訓限制與 ESS guard。這些基線測試已納入完整 Python suite。

## 真正 CUDA 異變

在 Tesla T4、PyTorch `2.14.1+cu130` 執行：

```bash
PYTHONPATH=python-env/src python scripts/run_aux_mutations.py \
  --manifest python-env/tests/mutations/cuda_training.json \
  --output results/new-cuda-run/cuda_mutation_report.json
```

本次 pristine baseline **3 passed、0 skipped**，四個 production mutations **4 killed**，每個案例都有一項真正 assertion failure，沒有 import／collection errors 或 timeout。來源 SHA 與上面的 CPU PPO 證據一致。

| ID | 注入故障 | 真 GPU 檢查 |
|---|---|---|
| CUDA01 | 關閉 encoder autocast | 實際 projection dtype 必須含 FP16 |
| CUDA02 | 把非有限 Graph 更新視為有效 | 權重與 Adam moments 不可前進 |
| CUDA03 | Epoch Graph 遺漏 nonfinite skip flag | 有效更新計數與參數保持一致 |
| CUDA04 | 用 NaN × 0 累加略過的統計 | Epoch summary 必須保持有限 |

原始報告：[cuda_mutation_report.json](../results/2026-12-14_v011/cuda_mutation_report.json)；逐案輸出：[cuda_training_mutations/](../results/2026-12-14_v011/cuda_training_mutations/)。CPU 上跳過的 GPU 案例不算通過，也不能算 kill。

異變集合只對上述故障提供測試靈敏度證據，不是整個 PPO 或引擎的完整正確性證明。勝率、樣本效率與端到端效能仍需另外執行固定條件的評估與基準。
