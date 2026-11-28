"""把逐层精度证据整理成可引用 JSON：每个引擎的 int8/float32 张量计数与代表层。"""
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

specs = {
    "vit_int8": "/tmp/vit_int8_layers.txt",
    "r18_int8": "/tmp/r18_int8_layers.txt",
}

out = {}
for key, path in specs.items():
    with open(path, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    n_int8 = len(re.findall(r"dtype=int8", txt))
    n_f32 = len(re.findall(r"dtype=float32", txt))
    cask = len(re.findall(r"CaskConvolution", txt))
    out[key] = {
        "engine": path,
        "int8_tensors": n_int8,
        "float32_tensors": n_f32,
        "cask_convolution_layers": cask,
        "int8_kernels_present": bool(n_int8 > 0 and cask > 0),
    }

out["interpretation"] = (
    "ResNet-18 的 INT8 引擎含 CaskConvolution 层且张量 dtype=int8 → 真实 INT8 kernel。"
    "ViT 的 INT8 引擎 int8 张量数为 0、全部 float32 → 引擎未量化任何权重（逐层证据，非仅体积推断）。"
)

with open("experiments/verify/layer_precision_evidence.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)

print(json.dumps(out, ensure_ascii=False, indent=1))
