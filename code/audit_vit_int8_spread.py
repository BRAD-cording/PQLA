"""查 ViT 的 INT8/FP32 延迟比值极端样本，判断是真实差异还是测量扰动。"""
import glob
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rows = []
for p in glob.glob("experiments/sweep30n/*.json"):
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    if r.get("variant", "dense") != "dense" or "base" not in r or r["arch"] != "vit":
        continue
    try:
        f32 = r["results"]["fp32"]["p50_ms"]
        i8 = r["results"]["int8"]["p50_ms"]
    except Exception:  # noqa: BLE001
        continue
    rows.append((r["data"], r["seed"], f32, i8, f32 / i8))

rows.sort(key=lambda x: x[4])
print(f"{'dataset':14s} {'seed':>4s} {'fp32_ms':>8s} {'int8_ms':>8s} {'ratio':>6s}")
for d, s, f32, i8, ratio in rows:
    flag = "  <-- 异常" if ratio < 0.7 or ratio > 1.3 else ""
    print(f"{d:14s} {s:4d} {f32:8.4f} {i8:8.4f} {ratio:6.3f}{flag}")

print(f"\nn={len(rows)}  中位 {sorted(x[4] for x in rows)[len(rows)//2]:.3f}")
