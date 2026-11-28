"""Verify the ViT QDQ engine actually contains INT8 layers (Polygraphy layer dump)."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = "experiments/qdq_control"
PY = sys.executable


def main():
    import tensorrt as trt

    onnx_path = os.path.join(OUT, "vit_qdq_int8.onnx")
    engine_path = os.path.join(OUT, "vit_qdq.engine")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        ok = parser.parse(fh.read())
    print("parse ok:", ok)
    if not ok:
        for i in range(parser.num_errors):
            print("  err:", parser.get_error(i))
        return

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    cfg.set_flag(trt.BuilderFlag.INT8)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        print("build FAILED")
        return
    with open(engine_path, "wb") as fh:
        fh.write(bytes(ser))
    print("engine bytes:", len(bytes(ser)),
          "| fp32 engine:", os.path.getsize("checkpoints/vit_fp32_probe.engine")
          if os.path.exists("checkpoints/vit_fp32_probe.engine") else "(see qdq_control.json)")

    eng = trt.Runtime(logger).deserialize_cuda_engine(bytes(ser))
    insp = eng.create_engine_inspector()
    txt = insp.get_engine_information(trt.LayerInformationFormat.JSON)
    import re
    for prec in sorted(set(re.findall(r'"Precision"\s*:\s*"([A-Za-z0-9]+)"', txt))):
        needle = '"Precision":"' + prec + '"'
        print("  " + prec + ": " + str(txt.count(needle)))

    # polygraphy second opinion
    try:
        r = subprocess.run([PY, "-m", "polygraphy", "inspect", "model", engine_path,
                            "--show", "layers"],
                           capture_output=True, text=True, timeout=600)
        out = r.stdout + r.stderr
        import collections
        c = collections.Counter(re.findall(r"\|\s*(\w+(?:Int8|Float|Half)\w*)\s*\|", out))
        print("polygraphy layer dtypes:", dict(c) if c else "parse-limited")
    except Exception as exc:  # noqa: BLE001
        print("polygraphy skipped:", str(exc)[:120])


if __name__ == "__main__":
    main()
