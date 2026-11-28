#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/miniforge3/envs/pqqp/bin:$PATH"

REQ="$HOME/pqqp-overlap/upstream/PQQP/requirements.txt"
OUT="$HOME/pqqp-overlap/experiments/env_report.txt"

{
  echo "=== $(date -Is) ==="
  echo "--- python ---"; python --version

  grep -v -E '^(torch|fast-hadamard-transform)==' "$REQ" > /tmp/req2.txt
  echo "--- installing $(wc -l < /tmp/req2.txt) pins (no fht) ---"
  pip install -q -r /tmp/req2.txt 2>&1 | tail -8
  rc=$?
  echo "pip_exit=$rc"

  echo "--- verify ---"
  python - <<'EOF'
import torch, transformers, accelerate, numpy
print("TORCH", torch.__version__)
print("CUDA_AVAIL", torch.cuda.is_available(), "NDEV", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU{i}", p.name, round(p.total_memory / 1024**3, 1), "GiB", f"cc{p.major}.{p.minor}")
print("TRANSFORMERS", transformers.__version__, "ACCEL", accelerate.__version__, "NUMPY", numpy.__version__)
x = torch.randn(2048, 2048, device="cuda")
print("MATMUL_OK", bool(((x @ x).sum().abs() > 0).item()))
EOF

  echo "--- nvcc ---"; command -v nvcc || echo NO_NVCC
  echo "--- ram ---"; free -g | head -2
  echo "--- disk ---"; df -h "$HOME" | tail -1
} 2>&1 | tee "$OUT"
