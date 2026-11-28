"""逐层证据：INT8 引擎里每层实际执行的精度分布（r18 对照 vit）。

结合 verify_int8.py 的"输出是否逐位不同"，回答：
  INT8 引擎是"量化了"还是"选了 FP32 tactic"。
"""
import argparse
import json
import os
from collections import Counter

import torch

import tensorrt as trt

from deploy_sweep import MinMaxCalibrator, build_arch, load_data


def build(onnx_path, prec, calib, cache, ncls):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network()
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif prec == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = MinMaxCalibrator(calib, cache)
    plan = builder.build_serialized_network(net, cfg)
    return trt.Runtime(logger).deserialize_cuda_engine(bytes(plan)), plan.nbytes


def layer_precisions(engine):
    cnt = Counter()
    for i in range(engine.num_layers):
        try:
            p = engine.get_layer(i).precision
            cnt[str(p)] += 1
        except Exception as exc:  # noqa: BLE001
            cnt[f"ERR:{type(exc).__name__}"] += 1
    return dict(cnt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="pathmnist")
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
    onnx = f"/tmp/lp_{args.arch}.onnx"
    torch.onnx.export(model, torch.randn(1, 3, 28, 28, device="cuda"), onnx,
                      opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])

    res = {"arch": args.arch}
    for prec in ("fp32", "int8"):
        eng, nbytes = build(onnx, prec, xcal, f"/tmp/lp_{args.arch}_{prec}.calib", ncls)
        dist = layer_precisions(eng)
        res[prec] = {"bytes_mb": round(nbytes / 1e6, 2), "layers": eng.num_layers,
                     "precision_histogram": dist}
        print(f"{prec}: {eng.num_layers} layers, size={nbytes/1e6:.2f}MB, precision={dist}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
