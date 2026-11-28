#!/usr/bin/env bash
# 检查 4090 主机是否具备 TensorRT 部署测量条件
set +e

PY=~/miniforge3/envs/pqqp/bin/python

echo "=== GPU / 驱动 ==="
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv,noheader

echo "=== CUDA 版本 ==="
$PY -c "import torch; print('torch', torch.__version__); print('cuda', torch.version.cuda); print('avail', torch.cuda.is_available())" 2>&1 | head -5

echo "=== TensorRT / ONNX 相关包 ==="
$PY - <<'PYEOF'
import importlib.util as u
for m in ["tensorrt","onnx","onnxruntime","pycuda","cuda"]:
    print(f"{m}: {'YES' if u.find_spec(m) else 'no'}")
PYEOF

echo "=== trtexec 是否存在 ==="
command -v trtexec || echo "trtexec: not on PATH"
ls /usr/src/tensorrt/bin/trtexec 2>/dev/null || echo "no /usr/src/tensorrt"

echo "=== 磁盘 ==="
df -h /home | tail -1

echo "=== 现有实验产物规模 ==="
ls ~/pqqp-overlap/experiments/med_audit/*.json 2>/dev/null | wc -l
du -sh ~/pqqp-overlap/experiments 2>/dev/null
