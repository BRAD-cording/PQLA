#!/usr/bin/env bash
# 峰值驻留内存：推理期间用 tegrastats 采样 RAM（Orin 为 8 GB 共享内存）
cd /home/brad/pqqp_edge || exit 1

run_one() {
  prec=$1
  echo "=== memory during $prec ==="
  rm -f /tmp/mem_$prec.log
  tegrastats --interval 500 > /tmp/mem_$prec.log 2>/dev/null &
  TG=$!
  python3 orin_e2e.py --mode e2e \
    --onnx models30n/pathmnist_r18_s0_i28_e30_tn_dense.onnx \
    --raw-npz raw/pathmnist_raw.npz --n-classes 9 \
    --precisions "$prec" --n 400 > /dev/null 2>&1
  sleep 1
  kill $TG 2>/dev/null
  wait $TG 2>/dev/null
  python3 - "$prec" <<'PY'
import re, sys
prec = sys.argv[1]
mx = 0
for line in open(f"/tmp/mem_{prec}.log", errors="replace"):
    m = re.search(r"RAM (\d+)/(\d+)MB", line)
    if m:
        mx = max(mx, int(m.group(1)))
print(f"{prec}: peak RAM used = {mx} MB")
PY
}

run_one fp32
run_one fp16
echo MEM_DONE
