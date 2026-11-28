"""R1.8：量化校准集污染对 INT8 精度的影响（val[:512] vs 去重后的 val）。

对同一 checkpoint 构建两个 INT8 引擎：
  A) 校准集 = val[:512]（含与 train 重复的样本，OCT 约 12%）
  B) 校准集 = val 中剔除与 train 重复者后的前 512 张
比较测试集精度，量化污染偏差。
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch

from deploy_sweep import build_arch, build_engine, load_data


def raw_hashes_for(name, split, size):
    from medmnist import (PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST,
                          BreastMNIST, PneumoniaMNIST, RetinaMNIST,
                          TissueMNIST, OrganAMNIST, OrganCMNIST)
    cls = {"pathmnist": PathMNIST, "dermamnist": DermaMNIST, "octmnist": OCTMNIST,
           "bloodmnist": BloodMNIST, "breastmnist": BreastMNIST,
           "pneumoniamnist": PneumoniaMNIST, "retinamnist": RetinaMNIST,
           "tissuemnist": TissueMNIST, "organcmnist": OrganCMNIST}[name]
    ds = cls(split=split, download=True, size=size)
    arr = np.asarray(ds.imgs)
    if arr.ndim == 3:
        arr = arr[..., None]
    return [hashlib.sha256(r.tobytes()).hexdigest() for r in arr]


def acc_engine(engine, x, y, img, ncls):
    import tensorrt as trt
    ctx = engine.create_execution_context()
    inp = torch.empty(1, 3, img, img, device="cuda").contiguous()
    out = torch.empty(1, ncls, device="cuda").contiguous()
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(n)
        ctx.set_tensor_address(n, inp.data_ptr() if mode == trt.TensorIOMode.INPUT else out.data_ptr())
    stream = torch.cuda.current_stream()
    preds = np.zeros(len(x), dtype=np.int64)
    n_out = int(y.max()) + 1
    for i in range(len(x)):
        inp.copy_(x[i:i + 1])
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        preds[i] = int(out[0, :n_out].argmax().item())
    return float((preds == y.cpu().numpy()).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="r18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img", type=int, default=28)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if ":" in args.device:
        torch.cuda.set_device(int(args.device.split(":")[1]))

    tag = f"{args.data}_{args.arch}_s{args.seed}_i{args.img}_e{args.epochs}_tn"
    ckpt = f"checkpoints/{tag}.pt"
    blob = torch.load(ckpt, map_location=args.device)
    ncls = blob["ncls"]
    model = build_arch(args.arch, ncls, args.img).to(args.device)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    data, _ = load_data(args.data, args.img)
    onnx_path = f"checkpoints/{tag}_dense.onnx"
    if not os.path.exists(onnx_path):
        dummy = torch.randn(1, 3, args.img, args.img, device=args.device)
        torch.onnx.export(model, dummy, onnx_path, opset_version=17, dynamo=False,
                          input_names=["input"], output_names=["output"])

    val = data["val"][0]
    tr_h = set(raw_hashes_for(args.data, "train", args.img))
    va_h = raw_hashes_for(args.data, "val", args.img)
    keep = [i for i, h in enumerate(va_h) if h not in tr_h]
    n_dup = len(va_h) - len(keep)
    print(f"[calib] val={len(va_h)} duplicates_with_train={n_dup} kept={len(keep)}", flush=True)

    res = {"data": args.data, "arch": args.arch, "seed": args.seed,
           "val_n": len(va_h), "val_dup": n_dup, "kept": len(keep)}

    for label, xcal in (("raw_val512", val[:512].contiguous()),
                        ("dedup_val512", val[keep[:512]].contiguous())):
        try:
            eng, meta = build_engine(onnx_path, "int8", args.img, ncls, calib=xcal,
                                     cache=f"checkpoints/{tag}_{label}.calib")
            acc = acc_engine(eng, *data["test"], args.img, ncls)
            res[label] = {"acc": acc, "bytes": meta["bytes"]}
            print(f"  {label}: acc={acc:.4f} engine={meta['bytes']/1e6:.1f}MB", flush=True)
        except Exception as exc:  # noqa: BLE001
            res[label] = {"error": repr(exc)}
            print(f"  {label}: FAILED {exc!r}", flush=True)

    if "acc" in res.get("raw_val512", {}) and "acc" in res.get("dedup_val512", {}):
        res["delta_dedup_minus_raw"] = res["dedup_val512"]["acc"] - res["raw_val512"]["acc"]
        print("delta(dedup - raw) =", res["delta_dedup_minus_raw"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
