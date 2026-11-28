"""Edge measurement driver: build INT8 engines (no CUDA bindings needed), then time every
configuration with trtexec and report the latency distribution that trtexec prints."""
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
MODELS = {"r18": "bloodmnist_r18_s0_i28_e30_b1.onnx", "vit": "bloodmnist_vit_s0_i28_e30_b1.onnx"}


def build_int8(onnx_name):
    """Build an INT8 engine with a MinMax calibrator (host-pointer batches)."""
    import tensorrt as trt

    calib = np.load(os.path.join(HERE, "calib64.npz"))["x"].astype(np.float32)
    out_path = os.path.join(HERE, onnx_name.replace(".onnx", "_int8.engine"))
    if os.path.exists(out_path):
        return out_path

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(os.path.join(HERE, onnx_name), "rb") as fh:
        parser.parse(fh.read())
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    class Cal(trt.IInt8MinMaxCalibrator):
        def __init__(self, data):
            trt.IInt8MinMaxCalibrator.__init__(self)
            self.d = data
            self.i, self.b = 0, 8

        def get_batch_size(self):
            return self.b

        def get_batch(self, names):
            if self.i + self.b > len(self.d):
                return None
            c = self.d[self.i:self.i + self.b]
            self.i += self.b
            return [int(c.ctypes.data)]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            pass

    cfg.int8_calibrator = Cal(calib)
    cfg.set_flag(trt.BuilderFlag.INT8)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise RuntimeError("int8 build returned None")
    with open(out_path, "wb") as fh:
        fh.write(bytes(ser))
    return out_path


LAT = re.compile(r"Latency: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, "
                 r"median = ([\d.]+) ms")
PCT = re.compile(r"percentile\(([\d.]+)%\) = ([\d.]+) ms")
THR = re.compile(r"Throughput: ([\d.]+) qps")


def run_trtexec(engine_or_onnx, precision, iterations=2000, warmup=500):
    if engine_or_onnx.endswith(".engine"):
        args = [f"--loadEngine={engine_or_onnx}"]
    elif precision == "fp32":
        args = [f"--onnx={engine_or_onnx}"]          # FP32 is trtexec's default in TensorRT 10.3
    else:
        args = [f"--onnx={engine_or_onnx}", f"--{precision}"]
    cmd = [TRTEXEC] + args + [
        f"--iterations={iterations}", f"--warmUp={warmup}", "--avgRuns=2000",
        "--noDataTransfers", "--percentile=50,95,99,99.9",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    txt = r.stdout + r.stderr
    lat = LAT.search(txt)
    if not lat:
        return {"error": txt[-400:]}
    lo, hi, mean, med = (float(x) for x in lat.groups())
    pcts = {f"p{k}_ms": float(v) for k, v in PCT.findall(txt.split("Latency:")[1].split("\n")[0])}
    thr = THR.search(txt)
    rec = {"min_ms": lo, "max_ms": hi, "mean_ms": mean, "p50_ms": med}
    rec.update(pcts)
    rec["throughput_qps"] = float(thr.group(1)) if thr else None
    rec["source"] = "trtexec percentiles over the timed iterations"
    return rec


def main():
    out = {"device": "Jetson Orin Nano Super", "trt": "10.3.0", "power_mode": "MAXN_SUPER",
           "note": "compute only (--noDataTransfers), trtexec timing; INT8 omitted because the edge INT8 build fails (see manuscript Sect. 3.4)", "configs": {}}
    for arch, onnx_name in MODELS.items():
        if not os.path.exists(os.path.join(HERE, onnx_name)):
            print("missing", onnx_name)
            continue
        for prec in ("fp32", "fp16"):
            try:
                if prec == "int8":
                    engine = build_int8(onnx_name)
                    rec = run_trtexec(engine, prec)
                else:
                    rec = run_trtexec(os.path.join(HERE, onnx_name), prec)
                out["configs"][f"{arch}_{prec}"] = rec
                if "error" in rec:
                    print(f"{arch} {prec}: ERROR {rec['error'][:120]}")
                else:
                    print(f"{arch:4s} {prec:5s} p50={rec.get('p50_ms',0):8.3f} p99={rec.get('p99_ms',0):8.3f} "
                          f"max={rec.get('max_ms',0):8.3f} qps={rec.get('throughput_qps')}")
            except Exception as exc:  # noqa: BLE001
                out["configs"][f"{arch}_{prec}"] = {"error": str(exc)[:300]}
                print(f"{arch} {prec} FAILED {str(exc)[:140]}")

    with open(os.path.join(HERE, "realtime_orin.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote realtime_orin.json")


if __name__ == "__main__":
    main()
