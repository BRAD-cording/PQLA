#!/usr/bin/env bash
# PQQP 环境搭建（远端 /home/ubuntu）
# 目标：Python 3.9 + torch 2.2.1(cu121) + 官方 requirements，可复现官方环境
set -uo pipefail
LOG="$HOME/setup_env.log"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "=== START $(date -Is) ==="
df -h "$HOME" | tail -1

if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
  echo "--- downloading miniforge ---"
  wget -q -O /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" || { echo "FAIL: miniforge download"; exit 10; }
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3" || { echo "FAIL: miniforge install"; exit 11; }
  rm -f /tmp/miniforge.sh
fi
echo "--- conda version ---"
"$HOME/miniforge3/bin/conda" --version

if [ ! -x "$HOME/miniforge3/envs/pqqp/bin/python" ]; then
  echo "--- creating env py3.9 ---"
  "$HOME/miniforge3/bin/conda" create -y -n pqqp python=3.9 || { echo "FAIL: conda create"; exit 12; }
fi
PY="$HOME/miniforge3/envs/pqqp/bin/python"
PIP="$HOME/miniforge3/envs/pqqp/bin/pip"
"$PY" --version

echo "--- pip upgrade ---"
"$PIP" install -q --upgrade pip wheel setuptools 2>&1 | tail -3

echo "--- torch 2.2.1 (cu121) ---"
"$PIP" install "torch==2.2.1" || { echo "FAIL: torch install"; exit 13; }

echo "--- requirements (official pins) ---"
# torch 已装，避免 resolve 时回退；其余按官方 pin
grep -v -E '^torch==' "$HOME/pqqp-overlap/upstream/PQQP/requirements.txt" > /tmp/req_notorch.txt
"$PIP" install -r /tmp/req_notorch.txt 2>&1 | tail -25
RC=$?
rm -f /tmp/req_notorch.txt
echo "requirements exit=$RC"

echo "--- verify ---"
"$PY" - <<'EOF'
import torch, transformers, accelerate, sys
print("PY", sys.version.split()[0])
print("TORCH", torch.__version__)
print("CUDA_AVAILABLE", torch.cuda.is_available())
print("NDEV", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU{i}", p.name, round(p.total_memory/1024**3, 1), "GiB", "cc", f"{p.major}.{p.minor}")
print("TRANSFORMERS", transformers.__version__)
print("ACCELERATE", accelerate.__version__)
x = torch.randn(1024, 1024, device="cuda")
print("MATMUL_OK", bool((x @ x).sum().abs() > 0))
EOF
V=$?
echo "verify exit=$V"

echo "--- try fast_hadamard_transform (QuaRot 依赖) ---"
"$PY" -c "import fast_hadamard_transform as fht; print('FHT_OK', fht.__name__)" 2>&1 | tail -3

echo "=== DONE $(date -Is) ==="
df -h "$HOME" | tail -1
