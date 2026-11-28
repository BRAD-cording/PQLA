"""在 References 之前插入 Declarations（必备声明节）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

DECL = """## Declarations

**Data availability.** All datasets are public MedMNIST v2 subsets (CC BY 4.0; DermaMNIST is CC BY-NC 4.0),
obtained through the official `medmnist` package; no new human or animal data were collected.

**Code and artifact availability.** The measurement harness, the INT8 application audit, the aggregation scripts, and
every raw per-configuration measurement JSON are retained in the project repository, together with per-directory
manifests recording file SHA-256, code hash, git commit, and environment versions. A release archive accompanies
submission.

**Ethics.** This study uses only de-identified, publicly released benchmark images. No ethics approval or informed
consent was required.

**Competing interests.** The authors declare no competing interests.

**Funding.** [To be completed by the authors.]

**CRediT author contributions.** [To be completed by the authors — conceptualization, methodology, software,
investigation, formal analysis, data curation, writing.]

**Use of AI-assisted tools.** An AI coding/research assistant was used, under direct human direction, to run the
measurement pipeline, aggregate the statistics, and prepare a first draft of the manuscript text. All experimental
design decisions, all numerical results, and every claim in this paper were verified against the retained raw
measurement files by the human authors, who take full responsibility for the content. No AI system is listed as an
author. Per-journal AI-disclosure policy must be confirmed before submission.

**Reproducibility note.** Latency figures are machine- and version-specific (TensorRT 10.16.1.11 on the workstation,
10.3.0 on the edge device, CUDA 12.x). Absolute numbers are expected to shift on other hardware; the qualitative
relationships reported here (FP16 gain, INT8 non-application on the ViT, sparsity without retraining) are the claims
intended for transfer, and the harness is released so that they can be re-tested.

---

## References"""

anchor = "## References"
idx = s.find(anchor)
if idx < 0:
    raise SystemExit("References anchor not found")

# 判断是否已存在 Declarations，避免重复插入
if "## Declarations" in s:
    print("Declarations already present — skipped")
else:
    s = s[:idx] + DECL + s[idx + len(anchor):]
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("Declarations inserted before References")
