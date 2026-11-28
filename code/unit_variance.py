"""两张 4090 的单元间方差：每张卡上各自重建引擎、各自测量。

引擎不保证跨设备可移植，因此在每张卡上独立 build 才是诚实做法。
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/pqqp-overlap/code")
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from deploy_sweep import bench_engine, build_engine, load_data  # noqa: E402

OUT = "/home/ubuntu/pqqp-overlap/experiments/verify/timm_matrix"
os.makedirs(OUT, exist_ok=True)

d, _ = load_data("pathmnist", 28)
x = d["val"][0][:512]
calib = (x.numpy() if hasattr(x, "numpy") else np.asarray(x)).astype(np.float32)

rows = []
for arch, ncls in [("vit", 9), ("r18", 9)]:
    onnx = f"/home/ubuntu/pqqp-overlap/checkpoints/pathmnist_{arch}_s0_i28_e30_tn_dense.onnx"
    for prec in ("fp32", "int8"):
        per = {}
        for dev in (0, 1):
            torch.cuda.set_device(dev)
            torch.cuda.empty_cache()
            eng, meta = build_engine(onnx, prec, 28, ncls,
                                     calib=calib if prec == "int8" else None,
                                     cache=f"/tmp/u_{arch}_{prec}_d{dev}.calib")
            b = bench_engine(eng, 28, ncls, iters=300, warmup=100)
            per[f"cuda{dev}"] = b["p50_ms"]
            del eng
        diff = abs(per["cuda0"] - per["cuda1"]) / min(per.values()) * 100
        rows.append({"arch": arch, "prec": prec, **per, "diff_pct": diff})
        print(f"[unit] {arch} {prec}: cuda0={per['cuda0']:.4f} cuda1={per['cuda1']:.4f} diff={diff:.2f}%")

with open(os.path.join(OUT, "unit_variance.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=1)
print("wrote unit_variance.json")
