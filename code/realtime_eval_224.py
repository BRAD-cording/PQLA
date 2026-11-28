"""Real-time evaluation on a budget-binding workload: the same ResNet-18 at 224x224.

At 28x28 every configuration clears a 60 FPS budget by two orders of magnitude, so the deadline is not
informative. At 224x224 (a realistic medical frame size) the same network lands near the budget and the
precision choice starts to decide whether frames are dropped.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realtime_eval import BUDGETS, bench, build, load_calib, sustained  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = "experiments/realtime"
os.makedirs(OUT, exist_ok=True)

CKPT = "checkpoints/bloodmnist_r18_s0_i28_e30_tn.pt"
IMG = 224
NCLS = 8


def make_model():
    net = tvm.resnet18(num_classes=NCLS)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


def main():
    net = make_model()
    state = torch.load(CKPT, map_location="cpu")
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f"loaded {CKPT}; missing={len(missing)} unexpected={len(unexpected)}")
    net.eval().cuda()

    onnx_path = os.path.join(OUT, f"r18_{IMG}.onnx")
    dummy = torch.randn(1, 3, IMG, IMG, device="cuda")
    torch.onnx.export(net, dummy, onnx_path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    print("exported", onnx_path)

    out = {"device": torch.cuda.get_device_name(0), "input": f"1x3x{IMG}x{IMG}",
           "budgets_ms": BUDGETS, "configs": {}}
    calib = np.transpose(
        np.stack([np.asarray(__import__("PIL.Image").Image.fromarray(
            (np.random.rand(IMG, IMG, 3) * 255).astype(np.uint8))) for _ in range(32)], 0),
        (0, 3, 1, 2)).astype(np.float32)
    for prec in ("fp32", "fp16", "int8"):
        try:
            eng, nbytes = build(onnx_path, prec, calib)
            rec = bench(eng, NCLS)
            rec["engine_bytes"] = nbytes
            rec["sustained"] = sustained(eng, NCLS, seconds=20)
            out["configs"][f"r18_{prec}_{IMG}"] = rec
            print(f"r18 {prec:5s} {IMG}px p50={rec['p50_ms']:7.2f} p99={rec['p99_ms']:7.2f} "
                  f"miss30={rec['miss_rate_30fps_pct']:5.1f}% miss60={rec['miss_rate_60fps_pct']:5.1f}%")
        except Exception as exc:  # noqa: BLE001
            out["configs"][f"r18_{prec}_{IMG}"] = {"error": str(exc)[:200]}
            print(f"r18 {prec} FAILED {str(exc)[:100]}")

    with open(os.path.join(OUT, f"realtime_4090d_{IMG}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.join(OUT, f"realtime_4090d_{IMG}.json"))


if __name__ == "__main__":
    main()
