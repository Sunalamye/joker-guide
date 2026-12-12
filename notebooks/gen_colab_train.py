import json, sys
cells = []
def md(src): cells.append({"cell_type":"markdown","metadata":{},"source":src.strip("\n").splitlines(True)})
def code(src): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src.strip("\n").splitlines(True)})

md("""
# Joker Guide — Colab 高速訓練（fast_ppo）

這本 notebook 會：
1. 從 GitHub clone `Sunalamye/joker-guide`（預設 `main` 分支）
2. 安裝 Rust、編譯遊戲引擎 + 同行程 Python 擴充 `joker_core`（PyO3），並跑全部測試
3. 用 `fast_ppo` 在背景訓練（引擎 0.3 在 T4 High-RAM 上約 **13 萬步/秒**，含 PPO 更新；數字見 README「訓練速度」）。
   checkpoint（含獎勵正規化統計量）存到 Google Drive，斷線後重跑「背景啟動訓練」會自動續訓
4. 監看訓練進度、TensorBoard、評估最新 checkpoint

**執行階段**：變更執行階段類型 → **T4 GPU**。

> 預設設定與 SB3 基準相同的更新比例（每輪 16k 樣本、`n_epochs=3`、`batch_size=2048`、網路 512-512-256），
> 學習效率已在相同牌局上對拍過（見 README「學習效率對齊」）。牌組與難度預設 Red / White，與 JG-Eval v1 相同。
""")

code("""
#@title ⚙️ 設定
REPO = "https://github.com/Sunalamye/joker-guide.git"
BRANCH = "main"                    #@param {type:"string"}
USE_DRIVE = True                   #@param {type:"boolean"}
RUN_NAME = "fast_v1"                 #@param {type:"string"}
TIMESTEPS = 500_000_000            #@param {type:"integer"}
N_ENVS = 1024                       #@param {type:"integer"}
N_STEPS = 16                       #@param {type:"integer"}
BATCH_SIZE = 2048                  #@param {type:"integer"}
N_EPOCHS = 3                       #@param {type:"integer"}
GAMMA = 0.99                       #@param {type:"number"}
GAE_LAMBDA = 0.95                  #@param {type:"number"}
ENT_COEF = 0.06                    #@param {type:"number"}
ENT_FINAL = 0.025                  #@param {type:"number"}
LEARNING_RATE = 3e-4               #@param {type:"number"}
NET_ARCH = "512 512 256"           #@param {type:"string"}
DECK = "red"                       #@param {type:"string"}
STAKE = "white"                    #@param {type:"string"}
SAVE_EVERY = 10_485_760            #@param {type:"integer"}

import os, pathlib
WORK = pathlib.Path("/content/joker-guide")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = pathlib.Path("/content/drive/MyDrive/joker-guide-runs") / RUN_NAME
else:
    OUT = pathlib.Path("/content/runs") / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)
print("輸出目錄:", OUT)
""")

code("""
#@title 📥 Clone 程式碼 + 安裝 Rust / Python 依賴
import subprocess, shutil
if WORK.exists():
    subprocess.run(["git", "-C", str(WORK), "fetch", "-q", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(WORK), "checkout", "-q", "-B", BRANCH, f"origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, REPO, str(WORK)], check=True)
print(subprocess.run(["git", "-C", str(WORK), "log", "--oneline", "-3"], capture_output=True, text=True).stdout)

!test -x $HOME/.cargo/bin/cargo || (curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal)
# 測試會用到 SB3（分佈對拍）；protobuf / grpcio-tools 給 Rust 端的 proto 編譯
!pip -q install maturin "stable-baselines3>=2.3" "sb3-contrib>=2.3" "gymnasium>=0.29" "grpcio>=1.75" "grpcio-tools>=1.75" "protobuf>=6.31.1" tensorboard
# 用 grpcio-tools 內建的 protoc 給 tonic-build 使用（不依賴 apt 的舊版 protoc）
pathlib.Path("/content/bin").mkdir(exist_ok=True)
pathlib.Path("/content/bin/protoc").write_text('''#!/bin/bash
INC=$(python3 -c "import grpc_tools,os;print(os.path.join(os.path.dirname(grpc_tools.__file__),'_proto'))")
exec python3 -m grpc_tools.protoc -I"$INC" "$@"
''')
os.chmod("/content/bin/protoc", 0o755)
os.environ["PATH"] = f"{os.environ['HOME']}/.cargo/bin:" + os.environ["PATH"]
os.environ["PROTOC"] = "/content/bin/protoc"
""")

code("""
#@title 🦀 編譯引擎 + joker_core，跑全部測試（Rust、Python、GPU 對拍）
%cd /content/joker-guide/rust-engine
!cargo test --release --lib -q 2>&1 | grep -E "test result|FAILED|panicked"
%cd /content/joker-guide/rust-engine/py
!maturin build --release -q -o /content/wheels 2>&1 | grep -E "Built|error"
!pip -q install --force-reinstall --no-deps /content/wheels/joker_core-*.whl
%cd /content/joker-guide
!PYTHONPATH=python-env/src python -m pytest -q python-env/tests 2>&1 | tail -2
!PYTHONPATH=python-env/src python scripts/gpu_graph_parity.py 2>&1 | grep -E "OK|Error"
""")

code("""
#@title 🚀 背景啟動訓練（可重複執行：會從輸出目錄的 ckpt_latest.pt 自動續訓）
import time, signal, torch
os.chdir(WORK)

p = globals().get("train_proc")
if p is not None and p.poll() is None:  # 先停掉本 notebook 之前啟動的訓練（會先存檔）
    p.send_signal(signal.SIGINT)
    try: p.wait(120)
    except Exception: p.kill()

latest = OUT / "ckpt_latest.pt"
done_steps = torch.load(latest, map_location="cpu", weights_only=False)["num_timesteps"] if latest.exists() else 0
remaining = max(0, TIMESTEPS - done_steps)
cmd = ["python", "-m", "joker_env.fast_ppo", "--backend", "pyo3", "--out", str(OUT), "--deck", DECK, "--stake", STAKE,
       "--n-envs", str(N_ENVS), "--n-steps", str(N_STEPS), "--batch-size", str(BATCH_SIZE),
       "--n-epochs", str(N_EPOCHS), "--gamma", str(GAMMA), "--gae-lambda", str(GAE_LAMBDA),
       "--ent-coef", str(ENT_COEF), "--ent-final", str(ENT_FINAL), "--learning-rate", str(LEARNING_RATE),
       "--net-arch", *NET_ARCH.split(), "--timesteps", str(remaining), "--save-interval", str(SAVE_EVERY),
       "--cuda-graph", "--amp", "--compile-update", "--compile-policy", "--double-buffer", "--compact-obs", "--zero-copy"]
print(f"已完成 {done_steps:,} 步，這次訓練 {remaining:,} 步" + ("（續訓）" if done_steps else ""))
env = dict(os.environ, PYTHONPATH="python-env/src", PYTHONUNBUFFERED="1")
train_log = open(OUT / "train.log", "a")
train_proc = subprocess.Popen(cmd, stdout=train_log, stderr=subprocess.STDOUT, env=env)
print("訓練 PID", train_proc.pid, "| log:", OUT / "train.log", "| 前 1–2 分鐘在編譯 CUDA Graph / Inductor kernel")
""")

code("""
#@title 📈 看進度（隨時可重跑）
status = "執行中" if train_proc.poll() is None else f"已結束 (exit {train_proc.returncode})"
print("訓練狀態:", status)
txt = (OUT / "train.log").read_text(errors="ignore")
print("\\n".join([l for l in txt.splitlines() if l.startswith(("it ", "resumed", "saved"))][-12:]))
print("\\ncheckpoints:", sorted(p.name for p in OUT.glob("ckpt_*.pt"))[-5:])
""")

code("""
#@title 📊 TensorBoard
%load_ext tensorboard
%tensorboard --logdir {OUT}/tb
""")

code("""
#@title 🧪 評估最新 checkpoint（1000 局，固定 seed；與訓練同時跑會稍微拖慢訓練）
r = subprocess.run(["python", "scripts/eval_compare.py", "--fast", str(OUT / "ckpt_latest.pt"), "--episodes", "1000"],
                   env=dict(os.environ, PYTHONPATH="python-env/src"), capture_output=True, text=True)
print(r.stdout[-3000:] or r.stderr[-3000:])
step = torch.load(OUT / "ckpt_latest.pt", map_location="cpu", weights_only=False)["num_timesteps"]
(OUT / f"eval_{step}.json").write_text(r.stdout)
""")

code("""
#@title ⏹️ 停止訓練（SIGINT → 先存 checkpoint 再結束）
if train_proc.poll() is None:
    train_proc.send_signal(signal.SIGINT)
    try: train_proc.wait(120)
    except Exception: train_proc.kill()
print("stopped")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1] if len(sys.argv) > 1 else "notebooks/colab_train.ipynb", "w"), ensure_ascii=False, indent=1)
