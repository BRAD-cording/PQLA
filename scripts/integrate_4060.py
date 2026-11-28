"""整合第三台设备（RTX 4060 Laptop, 8 GB）结果。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()


def sub(old, new, tag):
    global s
    if old in s:
        s = s.replace(old, new, 1)
        print(f"OK   {tag}")
    else:
        print(f"MISS {tag}")


# 1) 摘要：设备清单
sub("built and measured with TensorRT on an RTX 4090 workstation and on a\nJetson Orin Nano Super.",
    "built and measured with TensorRT on an RTX 4090 workstation, a Jetson Orin Nano Super, and an RTX 4060\nLaptop GPU.",
    "abstract devices")

# 2) §4.2 第三台设备
sub("**Is this specific to one runtime version?** No.",
    """**Is this specific to one machine?** No. Running the same audit on a third device — an RTX 4060 Laptop GPU with
8 GB of memory, a different power and thermal envelope — gives the same split under TensorRT 10.16.1.11: the ViT
engine goes from 11.21 MB to 11.19 MB (ratio 0.998, no quantization) while ResNet-18 goes from 54.58 MB to 11.66 MB
(ratio 0.214). The three devices now cover two SM generations (8.9 and 8.7), two TensorRT versions, and two memory
classes (24 GB and 8 GB).

**Is this specific to one runtime version?** No.""",
    "§4.2 third device")

# 3) 局限：设备清单更新
sub("1. **Two devices, one vendor toolchain.** One RTX 4090 and one Jetson Orin Nano Super, both TensorRT. Different\n"
    "   runtimes (ONNX Runtime, OpenVINO, vendor NPUs) may reorder our conclusions.",
    "1. **Three devices, one vendor toolchain.** Two RTX 4090 units (one of which we also ran under TensorRT 10.3), one\n"
    "   Jetson Orin Nano Super and one RTX 4060 Laptop GPU — all TensorRT. Different runtimes (ONNX Runtime,\n"
    "   OpenVINO, vendor NPUs) may reorder our conclusions, and no datacentre-class accelerator (A100/H100) was tested.",
    "§6 device inventory")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("written")
