# 0.11 原生事件與截斷語義：異變測試

這組測試對隔離副本中的**實際 Rust production source** 逐一注入錯誤，再執行指定的 Rust 回歸測試。它不改共享工作樹、不替換已安裝的 Python extension，也不把另外實作的錯誤範例當作 production mutation。

故障定義在 `results/2026-12-14_v011/native_mutation_cases.json`；執行結果在同目錄的 `native_mutation_report.json`，逐案 stdout/stderr 保存在 `native_mutations/`。Catalog 內的 `defined_not_executed` 是定義標記，實際是否 killed 以 report 為準。

## 重現

從專案根目錄執行；Python 環境需與 PyO3 ABI 相容，Cargo toolchain 與套件依賴須可用。

```bash
python scripts/run_native_mutations.py \
  --work-dir /tmp/joker-v011-native-mutations \
  --source-name source --timeout 180
```

Runner 只接受新的 source 目錄。再次執行可給新的 `--source-name source-next`，沿用同一工作目錄中的依賴編譯快取。工作目錄必須在專案外；source name 只能是單一目錄名稱，不能含路徑跳脫。已存在的 source 目錄一律拒絕，不推定先前異變已被正確還原。

需要複製 `rust-engine`、`proto` 與 `configs`；其中 `configs/reward` 是 Rust golden reward tests 的輸入。Runner 會在新的測試副本開始前清除 `joker_env`／`joker_core` 兩個 package 的舊編譯產物，保留其他依賴快取，避免測試 executable 中的 `env!("CARGO_MANIFEST_DIR")` 指向另一個 checkout。

已有的 report 及 logs 會先封存至 `native_mutation_history/`。失敗的前置嘗試保留供追查，永遠不計入 kill 分數。

## 計分條件

兩個 pristine baseline 必須先通過：完整 engine library tests，以及 `--no-default-features --lib` 的 PyO3 library tests。後者會重新編譯、連結實際原生程式，並非呼叫先前安裝的未異變 wheel。

逐案處理如下：

1. 原始字串必須恰好命中 catalog 指定次數，否則標示 `patch_mismatch`。
2. 在副本中修改指定 production source，再執行該案的 Rust test filter。
3. 必須有至少一個測試被選中、成功完成編譯，且 Rust 回報實際 `test result: FAILED`，才能標為 `killed`。
4. 編譯錯誤、0 tests、timeout、程序執行錯誤與未被偵測的 `survived` 都是未通過，不可冒充 kill。
5. 每案結束都還原副本，最後比對共享原始碼與隔離副本的 SHA-256。

`python-env/tests/test_native_mutation_runner.py` 另驗證 runner 的錯誤分類與隔離目錄限制。

## 故障範圍

| ID | 注入的 production 錯誤 | 必須偵測的行為 |
|---|---|---|
| N01 | 不設定 time-limit flag | 真正時間上限應是 truncated |
| N02 | Endless 使用一般模式步數上限 | 1,500 步不應截斷仍未結束的 Endless 局 |
| N03 | 以敗北＋已過步數上限推斷 truncation | 自然敗北不應 bootstrap |
| N04 | 強制過渡忽略 truncation | auto-forced 內達到時間上限仍須回報 |
| N05 | terminal bootstrap 讀覆寫成 End 的狀態 | bootstrap 必須讀時間截斷前的真實 post-action state |
| N06 | 後續強制步覆寫 blind clear | PLAY 後自動 CASH_OUT 不可吃掉 clear |
| N07 | 只承認正分數為有效出牌 | 0 分出牌也有有效 score target |
| N08 | autoreset 重用 episode sequence | 新局不可和舊局共用標籤 key |
| N09 | 每次進 Blind 都重設 instance 為 1 | 退 Ante 後重複的 Ante/Blind 仍是不同關卡 |
| N10 | 強制進 Boss 不遞增 instance | auto-forced 的關卡識別仍須唯一 |
| N11 | clear 指向錯誤 instance | 只能解決真正過關的 pending labels |
| N12 | reset 後保留上一關 instance | autoreset next state 必須屬於新局 |
| N13 | PBRS reward 仍讀 End 階段 | 相同的 live transition 不因時間截斷丟失 Blind 進度塑形 |

異變測試只證明列出的故障可被現有回歸測試偵測；它不等同涵蓋所有可能的遊戲或訓練錯誤。
