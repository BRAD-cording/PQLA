"""N1：验证 INT8 kernel 是否真的启用（ViT 与 CNN 对照）。

方法：
  1) 比较 FP32 与 INT8 引擎在同一输入上的输出差异（若完全一致 → INT8 未生效）；
  2) 比较 engine 体积（INT8 应显著更小）；
  3) 抓 INFO 日志中 int8 相关 tactic。
"""
import argparse
import json
import os
import re

import numpy as np
import torch

import tensorrt as trt

from deploy_sweep import build_arch, load_data


class CollectingLogger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)
        self.msgs = []

    def log(self, severity, msg):
        self.msgs.append(msg)


def build(onnx_path, prec, ncls, calib=None, cache=None, img=28, verbose=False):
    logger = CollectingLogger() if verbose else trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        if calib is not None:
            import sys
            sys.path.insert(0, "code")
            from deploy_sweep import MinMaxCalibrator
            cfg.int8_calibrator = MinMaxCalibrator(calib, cache)
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("build returned None")
    eng = trt.Runtime(logger).deserialize_cuda_engine(bytes(plan))
    msgs = getattr(logger, "msgs", [])
    return eng, plan.nbytes, msgs


def run(engine, x, ncls):
    ctx = engine.create_execution_context()
    inp = torch.from_numpy(x).cuda().contiguous()
    out = torch.empty(1, ncls, device="cuda")
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out.cpu().numpy().copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pathmnist")
    ap.add_argument("--arch", default="vit")
    ap.add_argument("--ckpt", default="checkpoints/pathmnist_vit_s0_i28_e30.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.cuda.set_device(0)
    blob = torch.load(args.ckpt, map_location="cuda:0")
    ncls = blob["ncls"]
    model = build_arch(args.arch, ncls, 28).cuda()
    model.load_state_dict(blob["state_dict"])
    model.eval()

    data, _ = load_data(args.data, 28)
    xcal = data["val"][0][:512].contiguous()
    x = data["test"][0][:8].numpy()
    y = data["test"][1][:8].numpy()

    dummy = torch.randn(1, 3, 28, 28, device="cuda")
    onnx = f"/tmp/n1_{args.arch}.onnx"
    torch.onnx.export(model, dummy, onnx, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])

    res = {"arch": args.arch, "data": args.data, "ckpt": args.ckpt}
    outs = {}
    for prec in ("fp32", "int8"):
        eng, nbytes, msgs = build(
            onnx, prec, ncls, calib=xcal,
            cache=f"/tmp/n1_{args.arch}_{prec}.calib",
            verbose=(prec == "int8"))
        outs[prec] = np.concatenate([run(eng, x[i:i + 1], ncls) for i in range(len(x))], axis=0)
        int8_lines = [m for m in msgs if re.search(r"int8|Int8|INT8", m)]
        res[prec] = {"bytes": nbytes, "int8_log_lines": len(int8_lines),
                     "sample_int8_logs": int8_lines[:3]}
        print(f"{prec}: engine={nbytes/1e6:.2f}MB int8_logs={len(int8_lines)}", flush=True)

    diff = np.abs(outs["fp32"] - outs["int8"]).max()
    same_pred = (outs["fp32"].argmax(1) == outs["int8"].argmax(1)).sum()
    ratio = res["int8"]["bytes"] / res["fp32"]["bytes"]
    res["max_abs_diff"] = float(diff)
    res["top1_agreement"] = f"{same_pred}/{len(x)}"
    res["engine_size_ratio"] = float(ratio)
    # 判据以体积比为准：权重若未被量化，INT8 engine 不会显著变小
    res["quantized"] = bool(ratio < 0.9)
    res["int8_effective"] = res["quantized"]
    verdict = "已量化" if res["quantized"] else "未量化(no-op)"
    print(f"max|Δlogit|={diff:.3e}  top1={same_pred}/{len(x)}  "
          f"size_ratio={ratio:.2f}  判定={verdict}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
