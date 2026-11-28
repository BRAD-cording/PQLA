#!/usr/bin/env bash
# Orin 环境体检：JetPack / TensorRT / Python / 功耗工具 / 硬件标识
set +e

echo "=== host ==="
hostname; hostname -I
uname -a

echo "=== JetPack ==="
head -1 /etc/nv_tegra_release 2>/dev/null

echo "=== TensorRT / onnx (python3) ==="
python3 - <<'PY'
import sys
print("python", sys.version.split()[0])
for m in ("tensorrt", "onnx", "numpy", "torch"):
    try:
        mod = __import__(m)
        print(f"{m}: {getattr(mod, '__version__', 'ok')}")
    except Exception as exc:
        print(f"{m}: MISSING ({type(exc).__name__})")
PY

echo "=== 功耗/频率工具 ==="
command -v tegrastats || echo "tegrastats: MISSING"
command -v jetson_clocks || echo "jetson_clocks: MISSING"
command -v nvpmodel || echo "nvpmodel: MISSING"

echo "=== 当前功耗模式 ==="
sudo -n nvpmodel -q 2>/dev/null | head -6 || echo "(need sudo for nvpmodel query)"

echo "=== GPU ==="
cat /sys/devices/gpu.0/devfreq/*/cur_freq 2>/dev/null | head -1
cat /proc/device-tree/model 2>/dev/null; echo

echo "=== 资源 ==="
free -h | head -2
df -h / | tail -1

echo "=== sudo 免密? ==="
sudo -n true 2>/dev/null && echo "sudo NOPASSWD: yes" || echo "sudo NOPASSWD: no"
