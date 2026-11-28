#!/usr/bin/env bash
set -uo pipefail
cd "$HOME/pqqp-overlap" || exit 1
PY="$HOME/miniforge3/envs/pqqp/bin/python"

echo "=== before ==="
tail -2 experiments/med_audit.log 2>/dev/null || echo "no audit log"
echo "audit jsons: $(ls experiments/med_audit/*.json 2>/dev/null | wc -l)"

# 停掉旧的成对等待池（它正是 GPU 空转的原因）
pkill -f run_med_audit.sh 2>/dev/null && echo "[killed old pool]" || echo "[no old pool]"
sleep 3

echo "=== launch dynamic queue ==="
/usr/bin/nohup /bin/bash scripts/run_med_queue.sh > experiments/med_queue.log 2>&1 &
disown
sleep 45
head -6 experiments/med_queue.log
echo "--- gpu ---"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo
echo "=== audit analysis (cross-dataset moderator) ==="
"$PY" code/analyze_dir.py --dir experiments/med_audit --out experiments/audit_stats.json 2>&1 | tail -22
