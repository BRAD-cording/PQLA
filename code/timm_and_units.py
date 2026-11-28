"""补齐两条缺口：
A) timm 标准模型（DeiT / Swin / ViT-tiny / ResNet-18）的 INT8 体积比；
B) 两张 4090 的单元间延迟方差（同一引擎，不同物理卡）。
"""
import json
import os
import sys

import numpy as np
import timm
import torch

sys.path.insert(0, "/home/ubuntu/pqqp-overlap/code")
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from deploy_sweep import bench_engine, build_engine, load_data  # noqa: E402

OUT = "/home/ubuntu/pqqp-overlap/experiments/verify/timm_matrix"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)

# ---------------- A) timm 标准模型 ----------------
MODELS = [
    ("deit_tiny_patch16_224", 224),
    ("vit_tiny_patch16_224", 224),
    ("swin_tiny_patch4_window7_224", 224),
    ("resnet18", 224),
]
calib224 = np.random.default_rng(0).standard_normal((32, 3, 224, 224)).astype(np.float32)

rows = []
for name, img in MODELS:
    try:
        m = timm.create_model(name, pretrained=False, num_classes=9).eval()
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] create failed: {str(exc)[:80]}")
        continue
    onnx = os.path.join(OUT, f"{name}.onnx")
    dummy = torch.randn(1, 3, img, img)
    try:
        torch.onnx.export(m, dummy, onnx, opset_version=17,
                          input_names=["input"], output_names=["output"])
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] export failed: {str(exc)[:80]}")
        continue
    try:
        e32, m32 = build_engine(onnx, "fp32", img, 9)
        e8, m8 = build_engine(onnx, "int8", img, 9, calib=calib224,
                              cache=f"/tmp/timm_{name}.calib")
        ratio = m8["bytes"] / m32["bytes"]
        rows.append({"model": name, "img": img, "fp32_bytes": m32["bytes"],
                     "int8_bytes": m8["bytes"], "ratio": ratio})
        print(f"[{name:32s}] ratio={ratio:.3f} "
              f"{'APPLIED' if ratio < 0.9 else 'NO-OP'}")
    except Exception as exc:  # noqa: BLE001
        rows.append({"model": name, "img": img, "error": str(exc)[:120]})
        print(f"[{name:32s}] build failed: {str(exc)[:80]}")

with open(os.path.join(OUT, "timm_ratio.json"), "w", encoding="utf-8") as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=1)

# ---------------- B) 两张 4090 的单元间方差 ----------------
unit_rows = []
for data, arch, ncls in [("pathmnist", "vit", 9), ("pathmnist", "r18", 9)]:
    onnx = f"/home/ubuntu/pqqp-overlap/checkpoints/{data}_{arch}_s0_i28_e30_tn_dense.onnx"
    if not os.path.exists(onnx):
        print(f"[skip] {onnx}")
        continue
    d, _ = load_data(data, 28)
    x = d["val"][0][:512]
    calib = (x.numpy() if hasattr(x, "numpy") else np.asarray(x)).astype(np.float32)
    for prec in ("fp32", "int8"):
        e, meta = build_engine(onnx, prec, 28, ncls, calib=calib if prec == "int8" else None,
                               cache=f"/tmp/unit_{data}_{arch}_{prec}.calib")
        per = {}
        for dev in (0, 1):
            torch.cuda.set_device(dev)
            torch.cuda.empty_cache()
            r = bench_engine(e, 28, ncls, iters=300, warmup=100)
            per[f"cuda{dev}"] = r["p50_ms"]
        unit_rows.append({"data": data, "arch": arch, "prec": prec, **per,
                          "diff_pct": abs(per["cuda0"] - per["cuda1"]) / min(per.values()) * 100})
        print(f"[unit] {data} {arch} {prec}: cuda0={per['cuda0']:.4f} cuda1={per['cuda1']:.4f} "
              f"diff={unit_rows[-1]['diff_pct']:.1f}%")

with open(os.path.join(OUT, "unit_variance.json"), "w", encoding="utf-8") as fh:
    json.dump(unit_rows, fh, ensure_ascii=False, indent=1)

print("\nwrote timm_ratio.json / unit_variance.json")
