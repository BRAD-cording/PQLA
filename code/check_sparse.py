"""控制检查：TensorRT 是否真的启用了 2:4 稀疏 kernel（还是静默回退）。

用 INFO 级 logger 收集构建日志，过滤 sparse / 2:4 / kernel 相关行并报告。
"""
import os
import re

import torch

import tensorrt as trt

from batch_scaling import build as _unused  # noqa: F401  (保持导入一致性)
from deploy_measure import export_onnx
from deploy_sparse import apply_2to4_, load_model


class CollectingLogger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)
        self.messages = []

    def log(self, severity, msg):
        self.messages.append((severity, msg))


def build_with_log(onnx_path, sparse):
    logger = CollectingLogger()
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    if sparse:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    plan = builder.build_serialized_network(network, cfg)
    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))
    return engine, logger.messages, plan.nbytes


def main():
    torch.cuda.set_device(0)
    model, data, ncls, _ = load_model("pathmnist", "resnet18", 0, "checkpoints", "cuda:0")

    # dense
    dense_onnx = "checkpoints/ctrl_dense.onnx"
    export_onnx(model, dense_onnx)
    e_d, msgs_d, sz_d = build_with_log(dense_onnx, sparse=False)

    # 2:4
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            apply_2to4_(m)
    sparse_onnx = "checkpoints/ctrl_s24.onnx"
    export_onnx(model, sparse_onnx)
    e_s, msgs_s, sz_s = build_with_log(sparse_onnx, sparse=True)

    pat = re.compile(r"sparse|2:4|Sparse", re.I)
    hits_s = [m for _, m in msgs_s if pat.search(m)]
    hits_d = [m for _, m in msgs_d if pat.search(m)]

    print(f"dense engine: {sz_d/1e6:.1f} MB, layers={e_d.num_layers}, sparse-log lines={len(hits_d)}")
    print(f"s24   engine: {sz_s/1e6:.1f} MB, layers={e_s.num_layers}, sparse-log lines={len(hits_s)}")
    print("\n--- sparse 相关日志（最多 12 条）---")
    for h in hits_s[:12]:
        print(" ", h[:220])
    if not hits_s:
        print("  （无：说明 TensorRT 未报告稀疏启用，可能静默回退）")


if __name__ == "__main__":
    main()
