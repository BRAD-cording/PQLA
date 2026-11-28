"""汇总部署测量结果：按预注册准则判定 PASS/FAIL，输出 markdown 表。"""
import glob
import json
import os

DEPLOY_DIR = "experiments/deploy"
PREC_ORDER = ["fp32", "fp16", "int8"]


def load_all():
    rows = []
    for path in sorted(glob.glob(os.path.join(DEPLOY_DIR, "*.json"))):
        if os.path.basename(path).startswith(("pilot_", "SUMMARY")):
            continue
        with open(path, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def fmt(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


def main():
    rows = load_all()
    if not rows:
        print("no results")
        return

    lines = []
    lines.append("# 部署测量汇总（4090D · ResNet-18 · seed 0）\n")
    lines.append("预注册准则：Δacc ≥ −0.02 且 engine ≤ 100MB（p95 ≤ 50ms 仅对边缘设备适用）\n")
    lines.append("| 数据集 | 精度 | p50 (ms) | p95 (ms) | FPS | engine (MB) | acc | Δacc | 判定 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")

    all_json = []
    speedups = []

    for r in sorted(rows, key=lambda x: x["data"]):
        base = r.get("base", {}).get("acc")
        res = r.get("results", {})
        fp32 = res.get("fp32", {})
        for prec in PREC_ORDER:
            v = res.get(prec, {})
            if not v or "error" in v:
                lines.append(f"| {r['data']} | {prec.upper()} | — | — | — | — | — | — | FAIL({v.get('error','n/a')[:30]}) |")
                continue
            acc = v.get("acc")
            d = None if (acc is None or base is None) else acc - base
            mb = v.get("bytes", 0) / (1024 * 1024)
            ok = (d is not None and d >= -0.02) and mb <= 100
            verdict = "PASS" if ok else "FAIL"
            if prec != "fp32" and fp32.get("p50_ms"):
                speedups.append((r["data"], prec, fp32["p50_ms"] / v["p50_ms"]))
            lines.append(
                f"| {r['data']} | {prec.upper()} | {fmt(v.get('p50_ms'))} | {fmt(v.get('p95_ms'))} "
                f"| {v.get('fps', 0):.0f} | {mb:.1f} | {fmt(acc)} | {fmt(d)} | {verdict} |"
            )
            all_json.append({"data": r["data"], "prec": prec, "p50": v.get("p50_ms"),
                             "p95": v.get("p95_ms"), "acc": acc, "delta": d,
                             "mb": mb, "verdict": verdict})

    lines.append("\n## 加速比（相对 FP32 的 p50）\n")
    lines.append("| 数据集 | 精度 | 加速比 |")
    lines.append("| --- | --- | ---: |")
    for data, prec, s in speedups:
        lines.append(f"| {data} | {prec.upper()} | {s:.2f}× |")

    n_pass = sum(1 for x in all_json if x["verdict"] == "PASS")
    lines.append(f"\n**PASS {n_pass}/{len(all_json)}**")

    out_md = os.path.join(DEPLOY_DIR, "SUMMARY.md")
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(DEPLOY_DIR, "SUMMARY.json"), "w", encoding="utf-8") as fh:
        json.dump(all_json, fh, ensure_ascii=False, indent=1)

    print("\n".join(lines))
    print("\nwrote", out_md)


if __name__ == "__main__":
    main()
