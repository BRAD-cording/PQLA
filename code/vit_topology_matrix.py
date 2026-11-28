"""ViT 拓扑矩阵：patch/depth/dim/pooling 各取几档，只审计引擎体积比。

回应审稿人 F1：单一拓扑无法支撑"架构族"结论。本脚本构造 8 个 ViT 变体（随机权重即可，
引擎体积与权重数值无关），导出 ONNX，构建 FP32 与 INT8 引擎，比较体积比。
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import tensorrt as trt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = "experiments/verify/vit_matrix"
os.makedirs(OUT, exist_ok=True)
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)


class ViTVariant(nn.Module):
    def __init__(self, img=28, patch=4, dim=192, depth=6, heads=3, ncls=9, pooling="mean"):
        super().__init__()
        self.patch, self.dim, self.pooling = patch, dim, pooling
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        n = (img // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim)) if pooling == "cls" else None
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 4,
                                           batch_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, ncls)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2) + self.pos
        if self.cls is not None:
            x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
        x = self.blocks(x)
        x = self.norm(x)
        x = x[:, 0] if self.pooling == "cls" else x.mean(dim=1)
        return self.head(x)


sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from deploy_sweep import MinMaxCalibrator  # noqa: E402


def build(onnx_path, prec, calib_np, tag):
    builder = trt.Builder(TRT_LOGGER)
    net = builder.create_network()
    parser = trt.OnnxParser(net, TRT_LOGGER)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("parse failed: " + onnx_path)
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = MinMaxCalibrator(calib_np, f"/tmp/{tag}.calib")
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("build None")
    return plan.nbytes


VARIANTS = [
    ("base", dict(patch=4, dim=192, depth=6, heads=3, pooling="mean")),
    ("d4", dict(patch=4, dim=192, depth=4, heads=3, pooling="mean")),
    ("d12", dict(patch=4, dim=192, depth=12, heads=3, pooling="mean")),
    ("dim128", dict(patch=4, dim=128, depth=6, heads=4, pooling="mean")),
    ("dim384", dict(patch=4, dim=384, depth=6, heads=6, pooling="mean")),
    ("cls", dict(patch=4, dim=192, depth=6, heads=3, pooling="cls")),
    ("patch7", dict(patch=7, dim=192, depth=6, heads=3, pooling="mean")),
    ("patch2", dict(patch=2, dim=192, depth=6, heads=3, pooling="mean")),
]

rng = np.random.default_rng(0)
calib = rng.standard_normal((32, 3, 28, 28)).astype(np.float32)

results = []
for name, kw in VARIANTS:
    torch.manual_seed(0)
    model = ViTVariant(ncls=9, **kw).eval()
    dummy = torch.randn(1, 3, 28, 28)
    onnx_path = os.path.join(OUT, f"vit_{name}.onnx")
    torch.onnx.export(model, dummy, onnx_path, opset_version=17,
                      input_names=["input"], output_names=["output"])
    try:
        f32 = build(onnx_path, "fp32", calib, f"{name}_fp32")
        i8 = build(onnx_path, "int8", calib, f"{name}_int8")
        ratio = i8 / f32
        results.append({"variant": name, "params": kw, "fp32_bytes": f32,
                        "int8_bytes": i8, "ratio": ratio})
        print(f"[{name:8s}] patch={kw['patch']} dim={kw['dim']:3d} depth={kw['depth']:2d} "
              f"pool={kw['pooling']:4s}  ratio={ratio:.3f}  "
              f"{'APPLIED' if ratio < 0.9 else 'NO-OP'}")
    except Exception as exc:  # noqa: BLE001
        results.append({"variant": name, "params": kw, "error": str(exc)[:120]})
        print(f"[{name:8s}] ERROR {str(exc)[:80]}")

with open(os.path.join(OUT, "matrix.json"), "w", encoding="utf-8") as fh:
    json.dump(results, fh, ensure_ascii=False, indent=1)

ok = [r for r in results if "ratio" in r]
applied = [r for r in ok if r["ratio"] < 0.9]
print(f"\n{len(applied)}/{len(ok)} 拓扑的 INT8 实际生效")
