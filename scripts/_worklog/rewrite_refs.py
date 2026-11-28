"""Rewrite References in Springer numbered style and convert in-text keys to [n]."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# ordered: (in-text key, Springer-style entry)
REFS = [
    ("PQQP2026",
     "Kim, M., Choi, J., Yang, H., Kim, J., Song, J., Kang, U.: Prune-then-quantize or quantize-then-prune? "
     "Understanding the impact of compression order in joint model compression. In: International Conference on "
     "Learning Representations (ICLR) (2026). arXiv:2603.18426"),
    ("MedMNIST2023",
     "Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., Ni, B.: MedMNIST v2 - a large-scale "
     "lightweight benchmark for 2D and 3D biomedical image classification. Sci. Data 10, 41 (2023). "
     "https://doi.org/10.1038/s41597-022-01721-8"),
    ("Shin2026",
     "Shin, Y.: Is INT8 portable? A cross-platform measurement study of quantized inference on embedded and "
     "automotive accelerators. arXiv:2609.16085 (2026)"),
    ("Szegedi2026",
     "Szegedi, R., Bukschat, Y., Vetter, M.: A comparative study of neural network performance on the NVIDIA Jetson "
     "Orin Nano. IEEE Access 14, 107765-107785 (2026). https://doi.org/10.1109/ACCESS.2026.3712902"),
    ("HanViT2023",
     "Han, K., Wang, Y., Chen, H., Chen, X., Guo, J., Liu, Z., Tang, Y., Xiao, A., Xu, C., Xu, Y., Yang, Z., "
     "Zhang, Y., Tao, D.: A survey on vision transformer. IEEE Trans. Pattern Anal. Mach. Intell. 45(1), 87-110 "
     "(2023). https://doi.org/10.1109/TPAMI.2022.3152247"),
    ("Jacob2018",
     "Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., Kalenichenko, D.: Quantization and "
     "training of neural networks for efficient integer-arithmetic-only inference. In: Proceedings of the IEEE "
     "Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2704-2713 (2018). "
     "https://doi.org/10.1109/CVPR.2018.00286"),
    ("PTQ4ViT2022",
     "Yuan, Z., Xue, C., Chen, Y., Wu, Q., Sun, G.: PTQ4ViT: post-training quantization for vision transformers with "
     "twin uniform quantization. In: European Conference on Computer Vision (ECCV), LNCS, pp. 191-207 (2022). "
     "https://doi.org/10.1007/978-3-031-19775-8_12"),
    ("HViT2025",
     "Liu, J., Lai, J., Deng, X., Jiang, C., Zheng, N.: H-ViT: hardware-friendly post-training quantization for "
     "efficient vision transformer inference. Auton. Intell. Syst. 5, 32 (2025). "
     "https://doi.org/10.1007/s43684-025-00121-0"),
    ("Chauhan2023",
     "Chauhan, A., Tiwari, U., Raj, V.: Post training mixed precision quantization of neural networks using "
     "first-order information. In: Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops "
     "(ICCVW) (2023). https://doi.org/10.1109/ICCVW60793.2023.00144"),
    ("NestQuant2025",
     "Xie, J., Ding, C., Li, X., et al.: NestQuant: post-training integer-nesting quantization for on-device DNN. "
     "IEEE Trans. Mob. Comput. (2025). https://doi.org/10.1109/TMC.2025.3582583"),
    ("VLCQ2025",
     "Abdel-Salam, R., Abdel-Gawad, A.H., Wassal, A.: VLCQ: post-training quantization for deep neural networks using "
     "variable length coding. Future Gener. Comput. Syst. (2025). "
     "https://doi.org/10.1016/j.future.2024.107654"),
    ("He2016",
     "He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: Proceedings of the IEEE "
     "Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770-778 (2016). "
     "https://doi.org/10.1109/CVPR.2016.90"),
    ("ViT2021",
     "Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., "
     "Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., Houlsby, N.: An image is worth 16x16 words: transformers "
     "for image recognition at scale. In: International Conference on Learning Representations (ICLR) (2021). "
     "arXiv:2010.11929"),
    ("Swin2021",
     "Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., Guo, B.: Swin transformer: hierarchical vision "
     "transformer using shifted windows. In: Proceedings of the IEEE/CVF International Conference on Computer Vision "
     "(ICCV) (2021). https://doi.org/10.1109/ICCV48922.2021.00986"),
    ("MobileNetV2",
     "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C.: MobileNetV2: inverted residuals and linear "
     "bottlenecks. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), "
     "pp. 4510-4520 (2018). https://doi.org/10.1109/CVPR.2018.00474"),
    ("Shen2017",
     "Shen, D., Wu, G., Suk, H.-I.: Deep learning in medical image analysis. Annu. Rev. Biomed. Eng. 19, 221-248 "
     "(2017). https://doi.org/10.1146/annurev-bioeng-071516-044442"),
    ("AutoML2021",
     "He, X., Zhao, K., Chu, X.: AutoML: a survey of the state-of-the-art. Knowl.-Based Syst. 212, 106622 (2021). "
     "https://doi.org/10.1016/j.knosys.2020.106622"),
]

# 1) convert in-text keys to numbers
for i, (key, _) in enumerate(REFS, 1):
    s = s.replace(f"[{key}]", f"[{i}]")

# 2) rebuild the reference section
start = s.find("## References")
end = s.find("## Declarations")
if end < start:
    end = len(s)

body = ["## References", ""]
for i, (_, entry) in enumerate(REFS, 1):
    body.append(f"{i}. {entry}")
    body.append("")
s = s[:start] + "\n".join(body) + "\n" + s[end:]

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print(f"references rewritten: {len(REFS)} entries")
print("remaining bracketed keys:", re.findall(r"\[[A-Za-z]+\d{4}\]", s))
