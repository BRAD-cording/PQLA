"""R3.4：把 ONNX 转成显式 QDQ 量化模型（在 4090 上做），供 Orin 直接构建 INT8 引擎。

Orin 的 TRT 10.3 legacy 校准器（MinMax / Entropy）均在 calibrateEngine 崩溃，
因此改用显式 Q/DQ：量化在 ONNX 层完成，设备端只需解析 QDQ 节点。
"""
import argparse
import json
import os

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)


class Reader(CalibrationDataReader):
    def __init__(self, imgs, n=256):
        self.data = [{"input": imgs[i:i + 1].astype(np.float32)} for i in range(min(n, len(imgs)))]

    def get_next(self):
        if not self.data:
            return None
        return self.data.pop(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--raw-npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-n", type=int, default=256)
    ap.add_argument("--exclude", default="fc",
                    help="不量化的节点名前缀，逗号分隔（规避 TRT 对 UINT8 zero_point 的不支持）")
    args = ap.parse_args()

    d = np.load(args.raw_npz)
    x_u8, mu, sd = d["x"], float(d["mu"]), float(d["sd"])
    imgs = ((x_u8.astype(np.float32) / 255.0 - mu) / sd).transpose(0, 3, 1, 2)
    imgs = np.ascontiguousarray(imgs, dtype=np.float32)

    excl = [s.strip() for s in args.exclude.split(",") if s.strip()]
    quantize_static(
        args.onnx,
        args.out,
        Reader(imgs, args.calib_n),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=excl,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"QDQ written: {args.out}  {size_mb:.1f} MB")
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w", encoding="utf-8") as fh:
        json.dump({"source": args.onnx, "calib_n": args.calib_n,
                   "format": "QDQ", "per_channel": True,
                   "act": "QInt8", "weight": "QInt8", "mb": size_mb}, fh, indent=1)


if __name__ == "__main__":
    main()
