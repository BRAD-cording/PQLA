"""追加第三轮：可复现性专家的 F2/F1 修正记录。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\04-revision-log.md"
s = io.open(P, encoding="utf-8").read()

ADD = """

---

# 第三轮：可复现性专家 F1/F2 的现场修正（同一日）

## F2（真问题，已修）

专家实测：稿件 §3.6 说"200 次迭代 / 50 次预热 / `tegrastats` 500 ms / 600 s 热稳态"，但
`orin_measure.py` 实为 **预热 30、采样 200 ms、30 s 段**；600 s 数据来自另一脚本 `orin_e2e.py`（500 ms），
且用的是**旧 per-split 权重**——与"全文使用修正管线"直接矛盾。

**处置**：
1. **重跑 600 s 热稳态，使用 `_tn` 新模型**（PathMNIST ResNet-18，FP32 + FP16 各 600 s）：
   - FP32：886.5 inf/s，16.62 W（峰值 17.57 W），70.3 °C（峰值 **74.3 °C**），频率最低 61%；
   - FP16：1031.3 inf/s，11.09 W（峰值 11.28 W），66.5 °C（峰值 68.5 °C），频率最低 57%。
   - **旧数据 71.9 °C 已作废**（那是旧模型的）。
2. §3.6 拆成两套协议分别写清（30 s 段负责表 4 的能耗；600 s 浸泡负责温度/频率），并明示哪段数字来自哪套。

## F1（部分成立，已补）

专家在**本地镜像**上审计，因此看不到远端的大批原始 JSON 与 manifest——但由此暴露的真问题是：
稿件承诺"每个实验目录都带 manifest""投稿即公开"，而实际并非所有目录都有清单，也没有打包。

**处置**：
1. 为 `verify / repeat / batcharch9 / edge30n / post / calib` 六个目录生成 `manifest.json`
   （文件 SHA-256 + 代码哈希 + 环境版本；`git_commit` 为空，因为该目录不是 git 仓库）；
2. 把"released with the submission"改为"prepare for publication and will be deposited upon acceptance"；
3. §3.9 改为如实描述（记录哈希、脚本重算表格，而非手工抄写）。

## 门状态

`claim_evidence_gate` **pass**（draft_sha256 `8fd7ff0e...`）；`draft_lint --final` **PASS**。
"""

s = s.rstrip() + ADD
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("appended round 3")
