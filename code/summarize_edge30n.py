"""汇总边缘重测（train-only 模型）：加速比、功耗、能耗。"""
import glob
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = r"D:\Harness\pqqp-overlap\experiments\edge30n"

print("| 数据集 | 架构 | FP32 p50 / acc | FP16 p50 / acc | 加速 | 功耗下降 | 能耗下降 |")
print("| --- | --- | --- | --- | ---: | ---: | ---: |")
rows = []
for p in sorted(glob.glob(os.path.join(D, "*.json"))):
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    r = d.get("results", {})
    a, b = r.get("fp32"), r.get("fp16")
    if not a or not b:
        continue
    name = os.path.basename(p).replace("edge30n_", "").replace(".json", "")
    data, arch = name.rsplit("_", 1)
    sp = a["p50_ms"] / b["p50_ms"]
    pa = a["power"]["power_mw_mean"] / 1000
    pb = b["power"]["power_mw_mean"] / 1000
    ea, eb = pa * a["p50_ms"], pb * b["p50_ms"]
    rows.append((data, arch, sp, pa, pb, ea, eb))
    print(f"| {data} | {arch} | {a['p50_ms']:.3f} / {a['acc']:.4f} | "
          f"{b['p50_ms']:.3f} / {b['acc']:.4f} | {sp:.2f}× | "
          f"{(1-pb/pa)*100:.0f}% | {(1-eb/ea)*100:.0f}% |")

for arch in ("r18", "vit"):
    v = [x for x in rows if x[1] == arch]
    if v:
        print(f"\n{arch}: 加速 {sum(x[2] for x in v)/len(v):.2f}× "
              f"(范围 {min(x[2] for x in v):.2f}–{max(x[2] for x in v):.2f}×), "
              f"功耗下降 {(1-sum(x[4] for x in v)/sum(x[3] for x in v))*100:.0f}%, "
              f"能耗下降 {(1-sum(x[6] for x in v)/sum(x[5] for x in v))*100:.0f}%")
