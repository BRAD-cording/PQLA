"""Orin 端到端测量（R3.1）与 10 分钟热稳态（R3.6）。

e2e 模式：从 uint8 原图做 归一化->CHW->H2D->推理->argmax，测"每张图总时间"与引擎占比。
thermal 模式：持续推理 N 秒，采样 tegrastats 的功耗/温度/GPU 频率，检测热节流。
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time

import numpy as np

import tensorrt as trt

from orin_measure import Cudart, build_engine


def load_engine(onnx, prec, calib, cache, workspace=256 << 20):
    return build_engine(onnx, prec, calib, cache, workspace=workspace)


def sampler(seconds, out):
    try:
        proc = subprocess.run(["timeout", str(int(seconds)), "tegrastats", "--interval", "500"],
                              capture_output=True, text=True, timeout=seconds + 30)
        out.extend(proc.stdout.splitlines())
    except Exception as exc:  # noqa: BLE001
        out.append(f"ERROR {exc!r}")


def parse(lines):
    pw, tp, fr = [], [], []
    for ln in lines:
        m = re.search(r"VDD_IN\s+(\d+)mW", ln)
        if m:
            pw.append(float(m.group(1)))
        m = re.search(r"tj@(\d+(?:\.\d+)?)C", ln)
        if m:
            tp.append(float(m.group(1)))
        m = re.search(r"GR3D_FREQ\s+(\d+)%", ln)
        if m:
            fr.append(float(m.group(1)))
    return {"power_mw_mean": float(np.mean(pw)) if pw else None,
            "power_mw_max": float(np.max(pw)) if pw else None,
            "temp_c_mean": float(np.mean(tp)) if tp else None,
            "temp_c_max": float(np.max(tp)) if tp else None,
            "gr3d_pct_mean": float(np.mean(fr)) if fr else None,
            "gr3d_pct_min": float(np.min(fr)) if fr else None,
            "samples": len(lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["e2e", "thermal"], required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--raw-npz", required=True)
    ap.add_argument("--n-classes", type=int, required=True)
    ap.add_argument("--precisions", default="fp32,fp16")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--sustain-sec", type=int, default=600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cu = Cudart()
    d = np.load(args.raw_npz)
    x_u8, y = d["x"], d["y"]
    mu, sd = float(d["mu"]), float(d["sd"])
    print(f"raw n={len(x_u8)} mu={mu:.4f} sd={sd:.4f}", flush=True)

    results = {}
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        base = os.path.splitext(args.onnx)[0]
        calib = np.load(args.raw_npz)  # 校准用同一批（仅 demo）
        cal = (((x_u8[:256].astype(np.float32) / 255.0) - mu) / sd).transpose(0, 3, 1, 2)
        engine, meta = load_engine(args.onnx, prec, cal, base + f"_{prec}.calib")

        ctx = engine.create_execution_context()
        d_in = cu.malloc(3 * 28 * 28 * 4)
        d_out = cu.malloc(args.n_classes * 4)
        for i in range(engine.num_io_tensors):
            nm = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(nm)
            ctx.set_tensor_address(nm, int(d_in.value) if mode == trt.TensorIOMode.INPUT else int(d_out.value))

        def preprocess(i):
            img = x_u8[i].astype(np.float32) / 255.0
            img = (img - mu) / sd
            return np.ascontiguousarray(img.transpose(2, 0, 1)[None, ...], dtype=np.float32)

        out = np.empty((1, args.n_classes), dtype=np.float32)

        def infer_once(buf):
            cu.h2d(d_in, buf)
            ctx.execute_async_v3(0)
            cu.sync()
            cu.d2h(out, d_out)
            return int(out[0].argmax())

        if args.mode == "e2e":
            preds = []
            total, pre_t = [], []
            for i in range(min(args.n, len(x_u8))):
                t0 = time.perf_counter()
                buf = preprocess(i)
                t1 = time.perf_counter()
                p = infer_once(buf)
                t2 = time.perf_counter()
                preds.append(p)
                pre_t.append((t1 - t0) * 1000)
                total.append((t2 - t0) * 1000)
            total = np.array(total)
            pre_t = np.array(pre_t)
            acc = float((np.array(preds) == y[:len(preds)]).mean())
            results[prec] = {
                **meta, "n": int(len(total)), "acc": acc,
                "e2e_p50_ms": float(np.percentile(total, 50)),
                "e2e_p95_ms": float(np.percentile(total, 95)),
                "e2e_mean_ms": float(total.mean()),
                "preprocess_p50_ms": float(np.percentile(pre_t, 50)),
                "preprocess_share": float(pre_t.mean() / total.mean()),
            }
            print(f"  {prec}: e2e p50={results[prec]['e2e_p50_ms']:.3f}ms "
                  f"p95={results[prec]['e2e_p95_ms']:.3f}ms 预处理占比={results[prec]['preprocess_share']*100:.0f}% "
                  f"acc={acc:.4f}", flush=True)

        else:  # thermal
            lines = []
            th = threading.Thread(target=sampler, args=(args.sustain_sec, lines))
            th.start()
            t_end = time.time() + args.sustain_sec
            n = 0
            buf = preprocess(0)
            while time.time() < t_end:
                infer_once(buf)
                n += 1
            th.join()
            pw = parse(lines)
            pw.update({"infs": n, "ips": n / max(args.sustain_sec, 1)})
            results[prec] = {**meta, "sustained": pw}
            print(f"  {prec}: {args.sustain_sec}s 持续, {n} 次 ({pw['ips']:.1f}/s), "
                  f"功耗均值={pw['power_mw_mean']} mW 最大={pw['power_mw_max']}, "
                  f"温度均值={pw['temp_c_mean']:.1f} 最高={pw['temp_c_max']:.1f}, "
                  f"GPU频率均值={pw['gr3d_pct_mean']:.0f}% 最低={pw['gr3d_pct_min']:.0f}%", flush=True)

        cu.free(d_in)
        cu.free(d_out)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"onnx": args.onnx, "mode": args.mode, "mu": mu, "sd": sd,
                   "results": results}, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
