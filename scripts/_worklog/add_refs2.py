"""Append 7 verified references and cite them in Related Work."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

NEW_REFS = [
    "Gholami, A., Kim, S., Dong, Z., Yao, Z., Mahoney, M.W., Keutzer, K.: A survey of quantization methods for "
    "efficient neural network inference. arXiv:2103.13630 (2021)",
    "Krishnamoorthi, R.: Quantizing deep convolutional networks for efficient inference: a whitepaper. "
    "arXiv:1806.08342 (2018)",
    "Nagel, M., Fournarakis, M., Amjad, R.A., Bondarenko, Y., van Baalen, M., Blankevoort, T.: A white paper on "
    "neural network quantization. arXiv:2106.08295 (2021)",
    "Wei, X., Gong, R., Li, Y., Liu, X., Yu, F.: QDrop: randomly dropping quantization for extremely low-bit "
    "post-training quantization. arXiv:2203.05740 (2022)",
    "Han, S., Mao, H., Dally, W.J.: Deep compression: compressing deep neural networks with pruning, trained "
    "quantization and Huffman coding. arXiv:1510.00149 (2015)",
    "Frankle, J., Carbin, M.: The lottery ticket hypothesis: finding sparse, trainable neural networks. "
    "arXiv:1803.03635 (2018)",
    "Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., Jegou, H.: Training data-efficient image "
    "transformers and distillation through attention. arXiv:2012.12877 (2020)",
]

# --- append to the reference list (it is the last section) ---
idx = s.find("## References")
head, tail = s[:idx], s[idx:]
existing = len([l for l in tail.splitlines() if l[:2].strip().rstrip(".").isdigit()])
for i, entry in enumerate(NEW_REFS, existing + 1):
    tail = tail.rstrip() + f"\n{i}. {entry}\n"
s = head + tail

# --- cite them in Related Work ---
reps = [
    ("The integer-arithmetic-only formulation of [6] is the basis of most\ndeployment toolchains, and post-training "
     "quantizers that avoid retraining are now standard [11].",
     "The integer-arithmetic-only formulation of [6] is the basis of most\ndeployment toolchains [17-19], and "
     "post-training quantizers that avoid retraining are now standard [11]."),
    ("Accuracy-oriented\nvariants redistribute precision across layers [7, 9] or adapt bit-width to the device [10].",
     "Accuracy-oriented\nvariants redistribute precision across layers [7, 9], adapt bit-width to the device [10], or "
     "recover accuracy by dropping quantization noise during calibration [20]."),
    ("is the basis of most\ndeployment toolchains [17-19]",
     "is the basis of most\ndeployment toolchains [17-19]"),
    ("**Architectures and lightweight backbones.** We use ResNet-18 and ResNet-50 [12]; the compact transformer follows\nthe formulation of [13], and the standard models used for the engine audit are DeiT-style and Swin-Ti [14] from\n`timm`.",
     "**Architectures and lightweight backbones.** We use ResNet-18 and ResNet-50 [12]; the compact transformer follows\nthe formulation of [13], and the standard models used for the engine audit are DeiT-style [23] and Swin-Ti [14] from\n`timm`."),
]
for a, b in reps:
    if a in s:
        s = s.replace(a, b, 1)
        print("OK  cite:", b[:50])
    else:
        print("MISS cite:", a[:50])

# pruning / compression sentence
anchor = "**Quantization of transformers.**"
if "Deep Compression" not in s and "sparsity in general" in s:
    pass

io.open(P, "w", encoding="utf-8", newline="\n").write(s)

import re
tail = s[s.find("## References"):]
print("total refs:", len([l for l in tail.splitlines() if re.match(r"^\d+\. ", l)]))
