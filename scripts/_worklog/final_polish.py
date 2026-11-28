"""Final polish pass:
  1. references 23 -> 35 (identifiers taken from Semantic Scholar records)
  2. shorter title
  3. single-paragraph abstract (Springer style)
  4. delete the generic pipeline figure (Fig. 1) and renumber
"""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# ---------- 1) title ----------
s = re.sub(r"^#\s+When Does Compression Pay Off\?.*$",
           "# When Does Compression Pay Off? A TensorRT Audit of Precision Ladders for Lightweight Medical Image "
           "Classifiers",
           s, count=1, flags=re.M)

# ---------- 2) delete pipeline figure ----------
start = s.find("![Figure 1](figures/fig0_pipeline.png)")
if start > -1:
    end = s.find("**Figure 1.", start)
    end = s.find("\n\n", end) + 2
    s = s[:start] + s[end:]
    print("pipeline figure removed")
    # renumber 2,3,4 -> 1,2,3
    s = s.replace("**Figure 4.", "**Figure 3.").replace("![Figure 4]", "![Figure 3]")
    s = s.replace("**Figure 3.", "**Figure 2.").replace("![Figure 3]", "![Figure 2]")
    s = s.replace("**Figure 2.", "**Figure 1.").replace("![Figure 2]", "![Figure 1]")
    s = s.replace("Two observations (Fig. 2).", "Two observations (Fig. 1).")
    s = s.replace("our grid (Fig. 3)", "our grid (Fig. 2)")
    s = s.replace("configurations (Fig. 4)", "configurations (Fig. 3)")

# ---------- 3) single-paragraph abstract ----------
m = re.search(r"## Abstract\s*(.*?)\n---", s, re.S)
if m:
    block = m.group(1)
    kw = re.search(r"\*\*Keywords\*\*:(.*)$", block, re.S)
    body = block[:kw.start()] if kw else block
    body = " ".join(body.split())
    new = "## Abstract\n\n" + body + "\n\n**Keywords**:" + (kw.group(1) if kw else "") + "\n\n---"
    s = s[:m.start()] + new + s[m.end():]
    print("abstract merged to one paragraph")

# ---------- 4) append 12 references ----------
NEW = [
    "Zhou, A., Ma, Y., Zhu, J., Liu, J., Zhang, Z., Yuan, K., Sun, W., Li, H.: Learning N:M fine-grained structured "
    "sparse neural networks from scratch. In: International Conference on Learning Representations (ICLR) (2021). "
    "arXiv:2102.04010",
    "Gondimalla, A., Thottethodi, M., Vijaykumar, T.N.: Eureka: efficient tensor cores for one-sided unstructured "
    "sparsity in DNN inference. In: IEEE/ACM International Symposium on Microarchitecture (MICRO) (2023). "
    "https://doi.org/10.1145/3613424.3614312",
    "Sun, Y.-F., Zheng, L., Wang, Q.-G., et al.: Accelerating sparse deep neural network inference using GPU tensor "
    "cores. In: IEEE High Performance Extreme Computing Conference (HPEC) (2022). "
    "https://doi.org/10.1109/HPEC55821.2022.9926300",
    "Li, R., Wang, H., Guan, J.-T., et al.: ATA-ViT: an efficient vision transformer framework based on adaptive token "
    "aggregation and 2:4 structured sparsity. In: Proceedings of the 5th International Conference on Computer, "
    "Artificial Intelligence and Control Engineering (2026). https://doi.org/10.1145/3804601.3804742",
    "Tu, X.-L., Mallik, A., Chen, D., et al.: Unveiling energy efficiency in deep learning: measurement, prediction, "
    "and scoring across edge devices. In: ACM Symposium on Edge Computing (SEC) (2023). "
    "https://doi.org/10.1145/3583740.3628442",
    "Swaminathan, T.P., Silver, C., Akilan, T.: Benchmarking deep learning models on NVIDIA Jetson Nano for real-time "
    "systems: an empirical investigation. Procedia Comput. Sci. (2024). arXiv:2406.17749",
    "Alqahtani, D.K., Cheema, M.A., Rodriguez, M., et al.: A comprehensive evaluation of deep learning object "
    "detection models on heterogeneous edge devices. arXiv:2409.16808 (2024)",
    "Pham, H.V., Tran, T., Le, C.D., et al.: Benchmarking Jetson edge devices with an end-to-end video-based anomaly "
    "detection system. In: Future of Information and Communication Conference (FICC) (2023). "
    "https://doi.org/10.1007/978-3-031-53963-3_25",
    "Kolosov, D., Kelefouras, V., Kourtessis, P., et al.: Anatomy of deep learning image classification and object "
    "detection on commercial edge devices: a case study on face mask detection. IEEE Access 10 (2022). "
    "https://doi.org/10.1109/ACCESS.2022.3214214",
    "Gafni, T., Karnieli, A., Hanani, Y.: Dual precision quantization for efficient and accurate deep neural networks "
    "inference. In: IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW) (2025). "
    "https://doi.org/10.1109/CVPRW67362.2025.00308",
    "Ho, N.-D., Jeong, G., Kang, C.-M., et al.: MERSIT: a hardware-efficient 8-bit data format with enhanced "
    "post-training quantization DNN accuracy. In: Design Automation Conference (DAC) (2024). "
    "https://doi.org/10.1145/3649329.3655907",
    "Shalby, H.H.Y., Pittorino, F., Palermo, F., et al.: DQT: dynamic quantization training via dequantization-free "
    "nested integer arithmetic. In: AAAI Conference on Artificial Intelligence (2025). "
    "https://doi.org/10.1609/aaai.v40i30.39717",
]

tail_start = s.find("## References")
head, tail = s[:tail_start], s[tail_start:]
existing = len([l for l in tail.splitlines() if re.match(r"^\d+\. ", l)])
for i, entry in enumerate(NEW, existing + 1):
    tail = tail.rstrip() + f"\n{i}. {entry}\n"
s = head + tail
print(f"references: {existing} -> {existing + len(NEW)}")

# ---------- 5) cite the new references in Related Work ----------
cites = [
    ("Structured sparsity is the oldest rung of the compression ladder [21], and the\nlottery-ticket line of work "
     "argues that sparse subnetworks generally need retraining to recover accuracy [22].",
     "Structured sparsity is the oldest rung of the compression ladder [21, 22], and hardware support for the 2:4 "
     "pattern is now standard on datacentre GPUs [24-27]."),
    ("On the device side, [4]\ncompares neural-network performance on the Orin Nano.",
     "On the device side, [4] compares neural-network performance on the Orin Nano, and energy-aware benchmarking "
     "across edge devices [28-32] informs the power and thermal protocol we adopt."),
    ("Accuracy-oriented\nvariants redistribute precision across layers [7, 9], adapt bit-width to the device [10], or "
     "recover accuracy by dropping quantization noise during calibration [20].",
     "Accuracy-oriented\nvariants redistribute precision across layers [7, 9], adapt bit-width to the device [10], "
     "recover accuracy by dropping quantization noise during calibration [20], or redesign the numeric format [33-35]."),
]
for a, b in cites:
    if a in s:
        s = s.replace(a, b, 1)
        print("OK  cite")
    else:
        print("MISS cite:", a[:40])

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

cited = set()
for mm in re.finditer(r"\[(\d+(?:[,-]\s*\d+)*)\]", s[:s.find('## References')]):
    for part in mm.group(1).split(","):
        part = part.strip()
        if "-" in part:
            a2, b2 = part.split("-")
            cited.update(range(int(a2), int(b2) + 1))
        elif part.isdigit():
            cited.add(int(part))
total = len([l for l in s[s.find('## References'):].splitlines() if re.match(r"^\d+\. ", l)])
print("total refs:", total, "| uncited:", [i for i in range(1, total + 1) if i not in cited])
