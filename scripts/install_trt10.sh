#!/usr/bin/env bash
# 卸载 TensorRT 11 (cu13)，改装稳定的 TensorRT 10.x (cu12)
set -x

PY=~/miniforge3/envs/pqqp/bin/pip

$PY uninstall -y tensorrt tensorrt-cu13 tensorrt-cu13-libs tensorrt-cu13-bindings

$PY install --no-cache-dir "tensorrt-cu12<11"

$PY list 2>/dev/null | grep -i -E "tensorrt|onnx"

~/miniforge3/envs/pqqp/bin/python - <<'PYEOF'
import tensorrt as trt
print("TRT version:", trt.__version__)
flags = [m for m in dir(trt.BuilderFlag) if not m.startswith("_")]
print("FP16 available:", "FP16" in flags)
print("INT8 available:", "INT8" in flags)
print("has IInt8MinMaxCalibrator:", hasattr(trt, "IInt8MinMaxCalibrator"))
print("has IBuilderConfig:", hasattr(trt, "IBuilderConfig"))
print("has create_builder_config:", hasattr(trt.Builder, "create_builder_config"))
PYEOF
