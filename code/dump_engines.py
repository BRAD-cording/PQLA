"""导出 FP32 与 INT8 引擎文件（vit + r18），供 polygraphy 逐层检查。

判定目标（回应审稿人 F2）：ViT 的 INT8 引擎是否真的不含量化层。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from verify_int8 import build  # noqa: E402

OUT = "/home/ubuntu/pqqp-overlap/experiments/verify/engines"
os.makedirs(OUT, exist_ok=True)


def get_calib(data, img=28, n=512):
    """复用部署脚本的数据加载，取 val[:n] 作为校准集。"""
    from deploy_sweep import load_data
    d, _ = load_data(data, img)
    x = d["val"][0][:n]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return x.astype(np.float32)


JOBS = [
    ("pathmnist", "vit", 9), ("pathmnist", "r18", 9),
]

for data, arch, ncls in JOBS:
    ck = f"checkpoints/{data}_{arch}_s0_i28_e30_tn_dense.onnx"
    calib = get_calib(data)
    for prec in ("fp32", "int8"):
        eng, nbytes, msgs = build(ck, prec, ncls,
                                  calib=calib if prec == "int8" else None,
                                  cache=f"/tmp/{data}_{arch}_{prec}.calib")
        plan = eng.serialize()
        blob = bytes(plan)
        path = os.path.join(OUT, f"{data}_{arch}_{prec}.engine")
        with open(path, "wb") as fh:
            fh.write(blob)
        print(f"[saved] {path}  {len(blob)/1e6:.2f} MB  layers={eng.num_layers}")
