#!/usr/bin/env bash
# 杩滅 MedMNIST 鏁版嵁鍑嗗锛堝箓绛夛級
set -uo pipefail
PY="$HOME/miniforge3/envs/pqqp/bin/python"
PIP="$HOME/miniforge3/envs/pqqp/bin/pip"
LOG="$HOME/pqqp-overlap/experiments/medmnist_setup.log"

exec > >(tee -a "$LOG") 2>&1
echo "=== $(date -Is) ==="
"$PIP" install -q medmnist scikit-learn 2>&1 | tail -5
echo "pip_exit=$?"

"$PY" - <<'PYEOF'
from medmnist import PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST
ok = []
for cls in (PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST):
    for s in ("train", "val", "test"):
        cls(split=s, download=True, size=28)
    ok.append(cls.__name__)
print("DOWNLOADED", ok)
PYEOF

echo "=== done $(date -Is) ==="
df -h "$HOME" | tail -1

