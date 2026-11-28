"""审计 FIXED 项的证据是否真的存在，并抓关键字段值。

目的：防止台账里标了 FIXED 但落不了地（论文/复审时无法引用）。
"""
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = "/home/ubuntu/pqqp-overlap"


def load(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return "UNPARSED"


def check(item, rel, key_fn):
    d = load(rel)
    if d is None:
        return (item, rel, "MISSING", "-")
    if d == "UNPARSED":
        return (item, rel, "UNPARSED", "-")
    try:
        val = key_fn(d)
    except Exception as exc:  # noqa: BLE001
        val = f"ERR {type(exc).__name__}"
    return (item, rel, "OK", str(val))


rows = []

rows.append(check("R1.2/R1.3 跨 split 重复", "experiments/leak_audit_raw.json",
                  lambda d: f"oct train∩val={d['octmnist']['train_val_dup']}, "
                            f"blood={d['bloodmnist']['train_val_dup']}"))

rows.append(check("R1.8 校准污染", "experiments/calib/octmnist_r18.json",
                  lambda d: f"val_dup={d['val_dup']}, delta={d['delta_dedup_minus_raw']}"))

rows.append(check("N1 no-op (vit 旧模型)", "experiments/verify/n1_vit.json",
                  lambda d: f"diff={d['max_abs_diff']:.2e}, fp32={d['fp32']['bytes']}, int8={d['int8']['bytes']}"))

rows.append(check("N1 no-op (9 组)", "experiments/verify/noop_octmnist_vit.json",
                  lambda d: f"diff={d['max_abs_diff']:.2e}, fp32={d['fp32']['bytes']}, int8={d['int8']['bytes']}"))

rows.append(check("N1 no-op (重训复测)", "experiments/verify/noop_tn_pathmnist_vit.json",
                  lambda d: f"diff={d['max_abs_diff']:.2e}, ratio="
                            f"{d['int8']['bytes']/d['fp32']['bytes']:.4f}"))

rows.append(check("R3.4 INT8 entropy 失败", "experiments/orin_evidence/int8_entropy_pathmnist.json",
                  lambda d: str(d["result"].get("status", d["result"].get("error", "?")))[:60]))

rows.append(check("R3.4 QDQ 失败", "experiments/orin_evidence/int8_qdq_path3.json",
                  lambda d: str(d["result"].get("status", d["result"].get("error")))[:60]))

rows.append(check("R3.4 4090 对照失败", "experiments/qdq_4090.json",
                  lambda d: d.get("status", str(d.get("error"))[:60])))

rows.append(check("R3.1 端到端", "experiments/orin_evidence/e2e_pathmnist_r18.json",
                  lambda d: f"fp32 p50={d['results']['fp32']['e2e_p50_ms']:.3f}ms, "
                            f"预处理占比={d['results']['fp32']['preprocess_share']*100:.1f}%"))

rows.append(check("R3.6 10 分钟热稳态", "experiments/orin_evidence/thermal_pathmnist_r18.json",
                  lambda d: f"fp32 功耗={d['results']['fp32']['sustained']['power_mw_mean']/1000:.2f}W, "
                            f"温度峰值={d['results']['fp32']['sustained']['temp_c_max']}C"))

rows.append(check("R1.6 PyTorch 基线", "experiments/framework/pathmnist_vit.json",
                  lambda d: f"p50={d['p50_ms']:.3f}ms"))

rows.append(check("R1.6 ORT CPU", "experiments/ort_path.json",
                  lambda d: f"p50={d.get('CPUExecutionProvider', {}).get('p50_ms')}"))

rows.append(check("R2.1/R2.2 统计", "experiments/sweep30n/stats_summary.json",
                  lambda d: f"n={d['n_records']}, cmps={d['n_comparisons']}, sig={d['n_significant']}"))

# ---- 第 24 轮新增项 ----
import glob as _glob


def count(rel_glob):
    return len(_glob.glob(os.path.join(ROOT, rel_glob)))


def text_probe(rel, needle):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if needle in line:
                return line.strip()[:110]
    return ""


for item, rel, needle in (
    ("R1.4 与官方基准对比", "experiments/post/official_compare.md", "与官方差值"),
    ("R2.4 延迟重复性", "experiments/post/repeat.md", "平均变异系数"),
    ("R2.6 batch no-op", "experiments/post/batch_noop.md", "按架构平均体积比"),
):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        rows.append((item, rel, "MISSING", "-"))
    else:
        rows.append((item, rel, "OK", text_probe(rel, needle) or "(无关键行)"))

rows.append(("R3.7 稀疏对照", "experiments/sweep30n/*_s24.json",
             "OK" if count("experiments/sweep30n/*_s24.json") >= 9 else "MISSING",
             f"n={count('experiments/sweep30n/*_s24.json')}"))

rows.append(("N4 边缘重测", "experiments/edge30n/*.json",
             "OK" if count("experiments/edge30n/*.json") >= 8 else "MISSING",
             f"n={count('experiments/edge30n/*.json')}"))

print("| 异议 | 证据文件 | 状态 | 关键值 |")
print("| --- | --- | --- | --- |")
for item, rel, st, val in rows:
    print(f"| {item} | `{rel}` | {st} | {val} |")

missing = [r for r in rows if r[2] != "OK"]
print(f"\n证据齐备 {len(rows)-len(missing)}/{len(rows)}")
if missing:
    print("缺口：")
    for r in missing:
        print(f"  - {r[0]}: {r[1]} ({r[2]})")
