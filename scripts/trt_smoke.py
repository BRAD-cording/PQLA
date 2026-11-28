"""TensorRT 部署链路自检：import -> ONNX 导出 -> engine 构建 -> 延迟测量。

在远程 4090 主机上运行，用于验证 TensorRT 11.x + torch 2.8 + CUDA 12.8 的组合可用。
不依赖项目代码，使用 torchvision ResNet-18 做最小验证。
"""
import sys
import time
import traceback

import numpy as np

report = []


def make_network(builder):
    """TensorRT >= 11 removed the EXPLICIT_BATCH flag (explicit batch is the only mode)."""
    try:
        return builder.create_network()
    except TypeError:
        return builder.create_network(0)


def step(name):
    def deco(fn):
        try:
            out = fn()
            report.append((name, "OK", out))
            print(f"[OK] {name}: {out}")
            return out
        except Exception as exc:  # noqa: BLE001
            report.append((name, "FAIL", repr(exc)))
            print(f"[FAIL] {name}: {exc!r}")
            traceback.print_exc()
            raise SystemExit(1) from exc
    return deco


@step("import tensorrt / onnx / torch")
def _imports():
    import tensorrt as trt
    import onnx
    import torch
    import torchvision
    return {
        "trt": trt.__version__,
        "onnx": onnx.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "trt_api": {
            "Builder.create_config": hasattr(trt.Builder, "create_config"),
            "Builder.create_builder_config": hasattr(trt.Builder, "create_builder_config"),
            "Builder.build_serialized_network": hasattr(trt.Builder, "build_serialized_network"),
            "MemoryPoolType": hasattr(trt, "MemoryPoolType"),
        },
    }


@step("torch.onnx.export (ResNet-18, 1x3x28x28)")
def _export():
    import onnx
    import torch
    import torchvision

    model = torchvision.models.resnet18(weights=None, num_classes=7).eval().cuda()
    dummy = torch.randn(1, 3, 28, 28, device="cuda")
    path = "/tmp/smoke_r18.onnx"
    torch.onnx.export(
        model,
        dummy,
        path,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    graph = onnx.load(path).graph
    return {"path": path, "nodes": len(graph.node), "inputs": [i.name for i in graph.input]}


@step("build TensorRT engines (FP32 / FP16)")
def _build():
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = make_network(builder)
    parser = trt.OnnxParser(network, logger)
    with open("/tmp/smoke_r18.onnx", "rb") as fh:
        blob = fh.read()
    if not parser.parse(blob):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("parser errors: " + "; ".join(errs))

    out = {}
    for prec, flag in (("fp32", None), ("fp16", trt.BuilderFlag.FP16)):
        cfg = (
            builder.create_config()
            if hasattr(builder, "create_config")
            else builder.create_builder_config()
        )
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if flag is not None:
            cfg.set_flag(flag)
        t0 = time.time()
        plan = builder.build_serialized_network(network, cfg)
        if plan is None:
            raise RuntimeError(f"build returned None for {prec}")
        out[prec] = {"bytes": plan.nbytes, "build_s": round(time.time() - t0, 2)}
    return out


@step("run inference and time it (FP32)")
def _run():
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    builder = trt.Builder(logger)
    network = make_network(builder)
    parser = trt.OnnxParser(network, logger)
    with open("/tmp/smoke_r18.onnx", "rb") as fh:
        parser.parse(fh.read())
    cfg = builder.create_config() if hasattr(builder, "create_config") else builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    engine = runtime.deserialize_cuda_engine(bytes(builder.build_serialized_network(network, cfg)))
    ctx = engine.create_execution_context()

    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inp = torch.randn(1, 3, 28, 28, device="cuda", dtype=torch.float32).contiguous()
    out = torch.empty(1, 7, device="cuda", dtype=torch.float32).contiguous()
    bufs = {}
    for n in names:
        mode = engine.get_tensor_mode(n)
        bufs[n] = inp if mode == trt.TensorIOMode.INPUT else out
    for n in names:
        ctx.set_tensor_address(n, bufs[n].data_ptr())

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(20):
            ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    n_iter = 500
    start.record(stream)
    with torch.cuda.stream(stream):
        for _ in range(n_iter):
            ctx.execute_async_v3(stream.cuda_stream)
    end.record(stream)
    stream.synchronize()
    ms = start.elapsed_time(end) / n_iter
    return {"tensors": names, "ms_per_infer": round(ms, 4), "fps": round(1000.0 / ms, 1)}


print("\n=== smoke test result ===")
print("ALL OK" if all(s == "OK" for _, s, _ in report) else "SOME FAILED")
