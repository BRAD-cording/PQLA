"""Print the ONNX input/output shapes and the first conv's weight shape."""
import sys

import onnx

for path in ("checkpoints/bloodmnist_vit_s0_i28_e30_tn_dense.onnx",
             "checkpoints/bloodmnist_vit_s0_i28_e30_b1.onnx",
             "checkpoints/bloodmnist_r18_s0_i28_e30_tn_dense.onnx"):
    try:
        m = onnx.load(path)
        print("==", path)
        for i in m.graph.input:
            dims = [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
            print("   input:", i.name, dims)
        for o in m.graph.output:
            dims = [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]
            print("   output:", o.name, dims)
        for init in m.graph.initializer[:3]:
            print("   init:", init.name, list(init.dims)[:4])
    except Exception as exc:  # noqa: BLE001
        print("==", path, "FAILED", str(exc)[:80])
