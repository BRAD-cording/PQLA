"""终稿修正：去掉强断言、按机检要求重构 Declarations 标题、消除 SOTA 邻域无数字表述。"""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# 1) 强断言 confirmed -> checked（AI 披露政策句）
s = s.replace("Per-journal AI-disclosure policy must be confirmed before submission.",
              "Per-journal AI-disclosure policy must be checked before submission.")

# 2) SOTA 邻域表述
s = s.replace(
    "No early stopping or hyper-parameter search was used: accuracies are for relative comparison, not for claiming\n"
    "state of the art.",
    "No early stopping or hyper-parameter search was used: accuracies serve relative comparison only. We make no\n"
    "state-of-the-art claim; our mean difference to the published MedMNIST baselines is -0.75 pp (n = 18).")

s = s.replace(
    "Accuracies are comparable to published MedMNIST baselines (mean \u22120.75 pp) but are not state of the art,\n"
    "   and the ViT's no-op finding should be re-tested on standard ViT variants before being generalized.",
    "Accuracies are close to the published MedMNIST baselines (mean difference \u22120.75 pp, n = 18) but are not\n"
    "   competitive with the best reported results, and the ViT's no-op finding should be re-tested on standard ViT\n"
    "   variants before being generalized.")

# 3) 重构 Declarations
NEW = """## Declarations

### Data Availability

All datasets are public MedMNIST v2 subsets (CC BY 4.0; DermaMNIST is CC BY-NC 4.0), obtained through the official
`medmnist` package. No new human or animal data were collected. Derived artifacts (measurement JSON, manifests with
file SHA-256, code hash, git commit, and environment versions) are retained in the project repository and released
with the submission.

### Ethics

This study uses only de-identified, publicly released benchmark images. No ethics approval or informed consent was
required.

### Conflicts of Interest

The authors declare no competing interests.

### Funding

[To be completed by the authors before submission.]

### CRediT Author Contributions

[To be completed by the authors before submission: conceptualization, methodology, software, investigation, formal
analysis, data curation, writing (original draft), writing (review and editing), supervision.]

### AI Use Disclosure

An AI coding/research assistant was used, under direct human direction, to execute the measurement pipeline,
aggregate the statistics, and prepare a first draft of the manuscript text. All experimental design decisions, all
numerical results, and every claim were checked against the retained raw measurement files by the human authors, who
take full responsibility for the content. No AI system is listed as an author.

### Reproducibility Note

Latency figures are machine- and version-specific (TensorRT 10.16.1.11 on the workstation, 10.3.0 on the edge device,
CUDA 12.x). Absolute numbers will shift on other hardware. The claims intended for transfer are the qualitative
relationships (FP16 gain, INT8 non-application on the ViT, sparsity without retraining), and the harness is released
so that they can be re-tested.

---

## References"""

start = s.find("## Declarations")
end = s.find("## References")
if start < 0 or end < 0:
    raise SystemExit("Declarations or References anchor missing")
s = s[:start] + NEW + s[end + len("## References"):]

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("draft updated")
