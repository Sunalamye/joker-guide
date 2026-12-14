# Joker Guide — Installation Guide (Engine 0.9.0)

[繁體中文](#繁體中文) · [README](README.md) · [Technical reference](docs/REFERENCE.md)

The engine on main and the published `v0.9.0` tag is **0.9.0**. The recommended training path uses the `joker_core` PyO3 extension in the Python process, with Rust environments and rewards plus `fast_ppo.py`. The original gRPC/SB3 path remains available. Building the gRPC executable alone does **not** install `joker_core`.

## Requirements

| Component | Requirement / source |
|---|---|
| Python | Project metadata requires Python ≥3.10; CI uses Python 3.12. Choose a Python version also supported by your selected PyTorch build. |
| Rust | Use the stable toolchain, as in CI. The manifests do not declare a tested minimum Rust version. |
| Native build tools | A C/C++ toolchain and Python development headers for your platform. |
| PyTorch | Select a build for your OS and CPU/CUDA hardware using the [official installation selector](https://pytorch.org/get-started/locally/). |
| Maturin | Required to build/install `joker_core`; its build metadata specifies `maturin>=1.5,<2`. |
| Protobuf | Rust builds use `protoc-bin-vendored` unless `PROTOC` is set. A system `protoc` installation is not normally required. Python proto generation uses `grpcio-tools`. |

Install Rust through [rustup](https://rustup.rs/) if needed. On Debian/Ubuntu, native build tools can be installed with:

```bash
sudo apt update
sudo apt install -y build-essential python3-venv python3-dev
```

On macOS, install the Xcode Command Line Tools (`xcode-select --install`). The commands below use a POSIX shell; on Windows, use the equivalent virtual-environment activation command for your shell.

## Install the current fast path

Start in the repository root. To reproduce the published release, use the `v0.9.0` tag; when working on an existing checkout, preserve local changes before switching revisions. Historical checkpoints require their matching engine and model configuration; see the release-specific guides linked from the README.

### 1. Create and activate a Python environment

```bash
python3 -m venv python-env/.venv
source python-env/.venv/bin/activate
python -m pip install --upgrade pip
```

Install the appropriate PyTorch build using the official selector above, then install the project and tools:

```bash
python -m pip install -e "./python-env[dev]" "maturin>=1.5,<2" huggingface_hub safetensors
```

The `dev` extra includes pytest and Hypothesis. TensorBoard is already a project dependency. `huggingface_hub` and `safetensors` are used by checkpoint download/loading examples.

### 2. Build and install the PyO3 extension

Inside the active virtual environment:

```bash
maturin develop --release --manifest-path rust-engine/py/Cargo.toml
```

Alternatively, build a wheel and install it with the Python interpreter that will run the project. This also works in a Colab notebook environment without a separate virtual environment:

```bash
maturin build --release --manifest-path rust-engine/py/Cargo.toml -o /tmp/joker-guide-wheels
python -m pip install --force-reinstall --no-deps /tmp/joker-guide-wheels/joker_core-*.whl
```

Use a fresh wheel output directory when switching revisions, so the glob selects the intended build. See [Maturin's local development guide](https://www.maturin.rs/local_development) for build modes.

### 3. Verify the installed engine and layout

This check imports the packages and checks version/layout metadata; it does not start training:

```bash
python - <<'PY'
import joker_core
import torch
from joker_env.obs_schema import ENGINE_VERSION, FULL_SIZE, COMPACT_SIZE, ACTION_TYPE_COUNT
from joker_env.obs_layout import ACTION_MASK_SIZE, ACTION_PARAM_SIZES

print('Rust extension:', joker_core.ENGINE_VERSION)
print('Python schema:', ENGINE_VERSION)
print('Full / compact observation:', FULL_SIZE, COMPACT_SIZE)
print('Action types / heads / mask:', ACTION_TYPE_COUNT, len(ACTION_PARAM_SIZES), ACTION_MASK_SIZE)
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
assert joker_core.ENGINE_VERSION == ENGINE_VERSION == '0.9.0'
assert (FULL_SIZE, COMPACT_SIZE, ACTION_TYPE_COUNT, len(ACTION_PARAM_SIZES), ACTION_MASK_SIZE) == (4343, 608, 19, 23, 78)
PY
```

These expected values are for **Engine 0.9.0**. The packages' `0.1.0` metadata version is separate from `ENGINE_VERSION`. After changing Rust code, rebuild and reinstall `joker_core`; installing the editable Python package alone does not rebuild it.

Training options are listed by `python -m joker_env.fast_ppo --help`. For the exact released-model settings and checkpoint paths, use the [0.9.0 reproduction guide](docs/RELEASE_0.9.0.md), rather than treating CLI defaults as the champion's configuration.

Engine 0.9 adds opt-in `--endless` and `--smart-tarot` to the fast trainer; use `--backend pyo3` for these features. The corresponding low-level arguments are `joker_core.BatchEnv(..., endless=True, smart_tarot=True)`. Loading `endless_climb.json` or `gold_climb.json` selects reward coefficients, not the game mode, deck or stake. `eval_compare.py` restores the checkpoint's smart-tarot and action-restriction settings for standard-mode evaluation; use `eval_endless.py` for Endless metrics. Keep these settings in the experiment record.

## Original gRPC + SB3 path

### Manual setup

With the Python environment above active, build the separate server and generate Python proto files:

```bash
cargo build --release --manifest-path rust-engine/Cargo.toml
PYTHON_BIN=python ./scripts/gen_proto.sh
```

A short training example for this path is:

```bash
./train.sh 4 --timesteps 100000
```

`train.sh` starts the server and the SB3 trainer. Its `--checkpoint N` option means the **number of checkpoints**, not a file path. See [the reference](docs/REFERENCE.md#training-scripts) for manual server/trainer commands and independent SB3 defaults.

### Existing one-click setup script

```bash
./scripts/setup.sh
```

This script installs system prerequisites, Rust, the gRPC executable and the Python environment, generates proto files, and checks imports. It does **not** build/install the PyO3 extension; complete the fast-path build above to use `--backend pyo3`. The script's printed checkpoint-path example belongs to an older command interface; use the current `train.sh --checkpoint N` syntax described above.

## CPU, CUDA and Apple Silicon

- **NVIDIA CUDA:** availability depends on the installed PyTorch wheel and a compatible driver. Installing the project does not detect a GPU and choose the correct CUDA wheel for you. Check `torch.cuda.is_available()` after installation. CUDA Graph/FP16 performance results in the release guides apply to their recorded hardware and settings.
- **CPU:** choose the CPU build from the PyTorch installation selector. `fast_ppo.py` selects CPU when CUDA is unavailable; omit CUDA-specific acceleration options.
- **Apple Silicon / MPS:** the original SB3 trainer supports `--mps`, for example `./train.sh 4 --timesteps 100000 --mps`. The current `fast_ppo.py` selects CUDA or CPU and does not expose an MPS device option. Do not expect the published CUDA Graph throughput on MPS.

## Tests and rebuilding

From the repository root, with the Python environment active:

```bash
cargo test --release --lib --manifest-path rust-engine/Cargo.toml
cargo build --release --manifest-path rust-engine/Cargo.toml
maturin develop --release --manifest-path rust-engine/py/Cargo.toml
PYTHONPATH=python-env/src pytest python-env/tests/
python scripts/gen_obs_schema.py --check
```

The Python tests need `joker_core`; gRPC↔PyO3 parity tests also need the built server. Dependencies and CI commands are maintained in [`python-env/pyproject.toml`](python-env/pyproject.toml), [`rust-engine/py/pyproject.toml`](rust-engine/py/pyproject.toml), and [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Troubleshooting

| Symptom | What to check |
|---|---|
| `ModuleNotFoundError: joker_env` | Activate the intended environment and run `python -m pip install -e "./python-env[dev]"` from the repo root. |
| `ModuleNotFoundError: joker_core` | Build/install the PyO3 extension; building only `joker_env` is insufficient. |
| Installed engine version differs from the checkout | Rebuild/reinstall `joker_core` in the interpreter used for training. Restart a notebook kernel that already imported the old extension. |
| Checkpoint action-head/layout mismatch | Engine 0.6/0.7 uses a 77-wide mask; 0.8/0.9 use 78. Match the engine, layout fingerprint and network settings. A shared layout does not imply identical engine behavior; use the documented `--init-weights` migration when transferring older weights. |
| `maturin develop` cannot find a virtual environment | Activate the environment, or use the wheel build/install alternative. |
| `protoc` cannot be found | Check whether `PROTOC` points to an invalid file; the Rust build otherwise uses the vendored compiler. |
| `grpcio` build fails | Check platform wheel support and the native compiler/Python headers. |
| `nc` not found in a legacy script | Install `netcat-openbsd` on Debian/Ubuntu or `nmap-ncat` on Fedora/RHEL. |
| CUDA is false | Check the selected PyTorch wheel and NVIDIA driver; a GPU attached to Colab alone is not sufficient. |

---

# 繁體中文

## 版本與安裝路徑

目前 main 與已發布 `v0.9.0` tag 的引擎為 **0.9.0**。高速訓練在 Python 行程內載入 `joker_core` PyO3 擴充模組，使用 Rust 批次環境、Rust 獎勵與 `fast_ppo.py`。原始 gRPC／SB3 路徑仍可使用；只編譯 gRPC 執行檔不會安裝 `joker_core`。

| 元件 | 需求／來源 |
|---|---|
| Python | 專案 metadata 要求 ≥3.10；CI 使用 3.12。也需符合所選 PyTorch 版本的 Python 需求。 |
| Rust | 使用與 CI 相同的 stable 工具鏈；manifest 沒有宣告經測試的最低 Rust 版本。 |
| 原生建置工具 | 作業系統適用的 C/C++ 工具鏈與 Python 開發標頭。 |
| PyTorch | 依作業系統及 CPU／CUDA 選用[官方安裝指令](https://pytorch.org/get-started/locally/)。 |
| Maturin | 建置／安裝 `joker_core`；建置設定為 `maturin>=1.5,<2`。 |
| Protobuf | Rust 未設定 `PROTOC` 時使用內建的 `protoc-bin-vendored`，通常不需另外安裝系統 protoc；Python 使用 `grpcio-tools`。 |

缺少 Rust 時先透過 [rustup](https://rustup.rs/) 安裝。Ubuntu／Debian 可安裝 `build-essential python3-venv python3-dev`；macOS 使用 `xcode-select --install` 安裝 Command Line Tools。以下為 POSIX shell 指令，Windows 需改用該 shell 的虛擬環境啟用方式。

## 安裝目前的高速路徑

從專案根目錄開始。重現已發布版本時使用 `v0.9.0` tag；切換既有工作目錄版本前先保留本機變更。歷史模型需配合各自引擎與網路設定。

### 1. 建立環境與安裝 Python 套件

```bash
python3 -m venv python-env/.venv
source python-env/.venv/bin/activate
python -m pip install --upgrade pip
```

先依上方 PyTorch 官方選擇器安裝適合硬體的版本，再安裝專案：

```bash
python -m pip install -e "./python-env[dev]" "maturin>=1.5,<2" huggingface_hub safetensors
```

`dev` 包含 pytest 與 Hypothesis，TensorBoard 已是專案依賴；`huggingface_hub` 與 `safetensors` 用於下載、載入已發布模型。

### 2. 建置並安裝 PyO3

在已啟用的虛擬環境執行：

```bash
maturin develop --release --manifest-path rust-engine/py/Cargo.toml
```

Colab 等沒有另開虛擬環境的場合，也可先建置 wheel，再用執行專案的 Python 安裝：

```bash
maturin build --release --manifest-path rust-engine/py/Cargo.toml -o /tmp/joker-guide-wheels
python -m pip install --force-reinstall --no-deps /tmp/joker-guide-wheels/joker_core-*.whl
```

切換版本時應使用新的 wheel 輸出目錄，避免 glob 選到舊產物；建置方式見 [Maturin 官方文件](https://www.maturin.rs/local_development)。

### 3. 核對安裝結果

執行上方英文區塊的版本／版面檢查程式。Engine 0.9.0 應顯示：Rust 擴充模組與 Python schema 都是 `0.9.0`、完整觀測 `4343`、緊湊觀測 `608`、動作種類 `19`、MultiDiscrete 頭數 `23`、遮罩 `78`。這個檢查不會啟動訓練。

套件 metadata 的 `0.1.0` 與遊戲的 `ENGINE_VERSION` 是不同版本。修改 Rust 後必須重新建置安裝 `joker_core`；只重裝 editable Python 套件不會重編 Rust。

完整參數用 `python -m joker_env.fast_ppo --help` 查詢；已發布模型的設定與 checkpoint 路徑見 [0.9.0 重現指南](docs/RELEASE_0.9.0.zh-TW.md)，不要把 CLI 預設值當作冠軍模型配方。

0.9 高速訓練器新增選用的 `--endless` 與 `--smart-tarot`；使用這些功能時請指定 `--backend pyo3`。底層介面對應 `joker_core.BatchEnv(..., endless=True, smart_tarot=True)`。載入 `endless_climb.json` 或 `gold_climb.json` 只選擇獎勵係數，不會設定遊戲模式、牌組或 Stake。一般模式的 `eval_compare.py` 會讀取 checkpoint 的 smart tarot 與 action restriction 設定；Endless 成績使用 `eval_endless.py`，並把相關設定保留在實驗紀錄。

## 原始 gRPC／SB3 路徑

啟用上述 Python 環境後，編譯獨立伺服器並生成 proto：

```bash
cargo build --release --manifest-path rust-engine/Cargo.toml
PYTHON_BIN=python ./scripts/gen_proto.sh
```

此路徑的簡短訓練範例：

```bash
./train.sh 4 --timesteps 100000
```

`train.sh --checkpoint N` 的 N 是**儲存 checkpoint 的個數**，不是檔案路徑。手動啟動方式與 SB3 獨立預設見[技術參考](docs/REFERENCE.zh-TW.md#訓練腳本)。

既有 `./scripts/setup.sh` 會安裝系統依賴、Rust、gRPC 執行檔與 Python 環境，生成 proto 並檢查匯入；它尚未建置 PyO3，使用高速後端前需完成上述步驟。腳本最後印出的 checkpoint 路徑範例屬於舊介面，請依目前 `--checkpoint N` 的語法操作。

## CPU、CUDA 與 Apple Silicon

- **NVIDIA CUDA：**是否可用取決於安裝的 PyTorch wheel 與相容驅動；安裝專案不會自動依 GPU 選好 CUDA 版本。請檢查 `torch.cuda.is_available()`。發布說明的效能只適用於當時記錄的硬體與參數。
- **CPU：**依 PyTorch 官方選擇器安裝 CPU 版本。`fast_ppo.py` 在 CUDA 不可用時選擇 CPU；省略 CUDA 專用最佳化選項。
- **Apple Silicon／MPS：**原始 SB3 支援 `./train.sh 4 --timesteps 100000 --mps`。目前 `fast_ppo.py` 只選 CUDA 或 CPU，沒有 MPS device 選項；不可將 CUDA Graph 的速度數字套到 MPS。

## 測試與疑難排解

測試／重建指令與英文區塊相同。Python 測試需要 `joker_core`；gRPC↔PyO3 對拍另外需要已建好的伺服器。實際依賴與 CI 指令見 [`python-env/pyproject.toml`](python-env/pyproject.toml)、[`rust-engine/py/pyproject.toml`](rust-engine/py/pyproject.toml) 與 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)。

| 問題 | 核對方式 |
|---|---|
| 找不到 `joker_env` | 啟用正確環境，從 repo 根目錄安裝 `python -m pip install -e "./python-env[dev]"`。 |
| 找不到 `joker_core` | 建置並安裝 PyO3；只建置 gRPC 不夠。 |
| 擴充模組版本與 checkout 不同 | 在實際執行的 Python 環境重裝新 wheel；已匯入舊模組的 notebook kernel 需重新啟動。 |
| 模型 action head／layout 不合 | 0.6／0.7 遮罩為 77，0.8／0.9 為 78；核對引擎、版面指紋與網路設定。版面相同不代表引擎行為相同；較舊權重可按文件使用 `--init-weights` 遷移。 |
| `maturin develop` 找不到虛擬環境 | 啟用虛擬環境，或改用 wheel 建置／安裝方式。 |
| 找不到 `protoc` | 先檢查 `PROTOC` 是否指向不存在的路徑；未設定時 Rust 使用內建編譯器。 |
| 舊腳本找不到 `nc` | Ubuntu／Debian 安裝 `netcat-openbsd`，Fedora／RHEL 安裝 `nmap-ncat`。 |
| CUDA 顯示 false | 核對 PyTorch wheel 與 NVIDIA 驅動；Colab 配有 GPU 不代表目前 Python 的 CUDA 必然可用。 |
