"""stage 2 数据体检：MedMNIST 各子集 split 间是否存在精确重复（图像哈希）。"""
import hashlib
import os

import numpy as np
from medmnist import PathMNIST, DermaMNIST, OCTMNIST, BloodMNIST

SETS = {"pathmnist": PathMNIST, "dermamnist": DermaMNIST,
        "octmnist": OCTMNIST, "bloodmnist": BloodMNIST}


def hashes(cls, split):
    ds = cls(split=split, download=True, size=28)
    arr = np.asarray(ds.imgs)
    out = set()
    for im in arr:
        out.add(hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest())
    return out, len(arr)


print(f"{'dataset':12s} {'train':>7s} {'val':>6s} {'test':>6s} {'tr∩te':>7s} {'tr∩va':>7s} {'va∩te':>7s}")
for name, cls in SETS.items():
    try:
        htr, ntr = hashes(cls, "train")
        hva, nva = hashes(cls, "val")
        hte, nte = hashes(cls, "test")
    except Exception as e:
        print(f"{name:12s} ERROR {e}")
        continue
    inter_te = len(htr & hte)
    inter_va = len(htr & hva)
    inter_vt = len(hva & hte)
    flag = "  <== LEAK" if (inter_te or inter_va or inter_vt) else ""
    print(f"{name:12s} {ntr:7d} {nva:6d} {nte:6d} {inter_te:7d} {inter_va:7d} {inter_vt:7d}{flag}")
