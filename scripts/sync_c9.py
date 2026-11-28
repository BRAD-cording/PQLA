"""同步 C9 claim 文本到新摘要句。"""
import io

P = r"D:\Harness\pqqp-overlap\scripts\build_claim_plan.py"
s = io.open(P, encoding="utf-8").read()

old_start = '     "for the single compact ViT topology we trained it **does not quantize at all** \\u2014 the engine size is "'
old_mid = '     "unchanged in every dataset and batch-size cell we checked, and a layer-by-layer inspection finds **no INT8 "'
old_end = '     "tensors in the engine**.",'

new = ('     "for **every ViT variant we built** (eight topologies spanning patch size, depth, width and pooling) it "\n'
       '     "**does not quantize at all** \\u2014 engine size is unchanged in every dataset and batch-size cell, a "\n'
       '     "layer-by-layer inspection finds **no INT8 tensors**, and the pattern reproduces on a second TensorRT version.",')

block = old_start + "\n" + old_mid + "\n" + old_end
if block in s:
    s = s.replace(block, new)
    print("OK  C9 replaced")
else:
    print("MISS C9 block")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
