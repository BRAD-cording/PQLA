#!/usr/bin/env bash
set -uo pipefail
cd "$HOME/pqqp-overlap" || exit 1
PY="$HOME/miniforge3/envs/pqqp/bin/python"

echo "=== seeds log tail ==="
tail -3 experiments/med_seeds.log

echo
echo "=== stage2: MedMNIST split leak check ==="
"$PY" code/leak_check_medmnist.py

echo
echo "=== stage7: paired t + BH-FDR (top 20 by q) ==="
"$PY" code/analyze_paired.py | head -24

echo
echo "=== json count ==="
ls experiments/med/*.json 2>/dev/null | wc -l
