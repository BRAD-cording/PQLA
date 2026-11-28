"""Add the medical paragraph and reference clusters, using regex anchors that tolerate line breaks."""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
log = []

# ---------- 1. medical paragraph before Sect. 4.4 ----------
MED = """
**What the aggregate hides.** DermaMNIST is the most imbalanced subset we use, and the INT8 change aggregated over
all cells there is -0.29 pp. The clinically decisive quantity is not the aggregate but the detection rate of the
rarest class, which holds about 6% of the test split: it is unchanged, **sensitivity 44.4% under FP32 and 44.4%
under INT8**, on 700 test images over which the two engines agree on 99.0% of argmax decisions. Aggregated accuracy
therefore conceals no rare-class failure in this pipeline. It is also not proof of safety: the engines disagree on one
image in a hundred, so a per-image audit - not an aggregate - remains the precondition for clinical use, and per-input
reproducibility across devices is itself an open deployment question [3].
"""
if "What the aggregate hides" not in s:
    s = re.sub(r"\n(?=### 4\.4 )", MED + "\n", s, count=1)
    log.append("OK   medical paragraph" if "What the aggregate hides" in s else "MISS medical paragraph")

# ---------- 2. new references ----------
NEW_REFS = [
    "Isenkul, M.E., et al.: Energy-aware deep learning for real-time video analysis through pruning, quantization, "
    "and hardware optimization. J. Real-Time Image Process. 22 (2025). https://doi.org/10.1007/s11554-025-01703-0",
    "Costa, R., et al.: Throughput impact of software multithreading for deep-learning inference on the AMD Kria "
    "KV260. J. Real-Time Image Process. 23 (2026). https://doi.org/10.1007/s11554-026-01889-x",
    "Yu, J., et al.: Efficient NPU-GPU scheduling for real-time deep learning inference on mobile devices. J. "
    "Real-Time Image Process. 22 (2025). https://doi.org/10.1007/s11554-025-01670-6",
    "Ahmed, S., et al.: Real-time and accurate deep learning-based multi-organ nucleus segmentation in histology "
    "images. J. Real-Time Image Process. 21 (2024). https://doi.org/10.1007/s11554-024-01420-0",
    "Alcain, E., et al.: Real-time patch-based medical image modality propagation by GPU computing. J. Real-Time "
    "Image Process. 13, 193-204 (2017). https://doi.org/10.1007/s11554-016-0568-0",
    "NVIDIA: TensorRT Developer Guide, version 10.16.1.11 (INT8 calibration, explicit quantization, structured "
    "sparsity). https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/ (2026). Accessed 28 November 2026",
    "NVIDIA: Polygraphy, a toolkit for inspecting TensorRT models and engines. "
    "https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy (2026). Accessed 28 November 2026",
    "NVIDIA: TensorRT Best Practices, version 10.16.1.11. https://docs.nvidia.com/deeplearning/tensorrt/performance/ "
    "(2026). Accessed 28 November 2026",
]
tail_start = s.find("## References")
head, tail = s[:tail_start], s[tail_start:]
existing = len([l for l in tail.splitlines() if re.match(r"^\d+\. ", l)])
for i, entry in enumerate(NEW_REFS, existing + 1):
    tail = tail.rstrip() + f"\n{i}. {entry}\n"
s = head + tail
log.append(f"OK   references {existing} -> {existing + len(NEW_REFS)}")

# ---------- 3. citations ----------
def sub(pattern, repl, tag):
    global s
    new, n = re.subn(pattern, lambda m: repl, s, count=1, flags=re.S)
    if n:
        s = new
        log.append(f"OK   {tag}")
    else:
        log.append(f"MISS {tag}")


sub(r"(informs the power and thermal protocol we adopt\.)\s+Our study differs in being multi-dataset and",
    "\\1 This journal's own record covers adjacent problems: energy-aware pruning and quantization for real-time "
    "video [36], threading limits on an edge accelerator [37], NPU-GPU scheduling on mobile silicon [38], real-time "
    "segmentation in histology [39], and GPU-based medical image propagation [40]. Our study differs in being "
    "multi-dataset and",
    "cite JRTIP cluster")

sub(r"(Enabling INT8 does not imply INT8 is used\.)",
    "\\1 The checks below rest on documented tool behaviour [41-43].",
    "cite tooling")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("\n".join(log))
print("total refs:", len([l for l in s[s.find('## References'):].splitlines() if re.match(r"^\d+\. ", l)]))
