"""按用户提供的信息更新作者块、Funding、CRediT；并收窄对 Szegedi2026 的描述。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# 1) 作者块（插在标题之后、Draft 行之前）
title_line = s.splitlines()[0]
author_block = (
    "\n**Yibo Zhang** (corresponding author), **Muhammad Syafiq bin Mohd Pozi**, **Osman B Ghazali**\n\n"
    "School of Computing, Universiti Utara Malaysia (UUM), Sintok, Kedah, Malaysia\n\n"
    "Corresponding author email: [to be completed]\n"
)
if "Universiti Utara Malaysia" not in s:
    s = s.replace(title_line + "\n", title_line + "\n" + author_block, 1)

# 2) Funding
s = s.replace(
    "### Funding\n\n[To be completed by the authors before submission.]",
    "### Funding\n\nThis research received no external funding.")

# 3) CRediT
s = s.replace(
    "### CRediT Author Contributions\n\n[To be completed by the authors before submission: conceptualization, methodology, software, investigation, formal\nanalysis, data curation, writing (original draft), writing (review and editing), supervision.]",
    "### CRediT Author Contributions\n\n"
    "**Yibo Zhang:** Conceptualization, Methodology, Software, Investigation, Formal analysis, Data curation, "
    "Writing - original draft, Writing - review and editing. "
    "**Muhammad Syafiq bin Mohd Pozi:** Supervision, Writing - review and editing. "
    "**Osman B Ghazali:** Supervision, Writing - review and editing.")

# 4) 收窄 Szegedi 描述（只保留标题可支撑的部分）
old = ("**Edge benchmarking on Jetson-class devices.** [Szegedi2026] compares neural-network families (including YOLO variants\n"
       "and ResNet backbones) on the Orin Nano, including TensorRT and ONNX Runtime paths, and reports throughput/latency\n"
       "trade-offs.")
new = ("**Edge benchmarking on Jetson-class devices.** [Szegedi2026] reports a comparative study of neural-network\n"
       "performance on the NVIDIA Jetson Orin Nano.")
if old in s:
    s = s.replace(old, new)
    print("Szegedi sentence narrowed")
else:
    print("WARN: Szegedi sentence pattern not found — 需人工核对")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("author block / funding / CRediT updated")
