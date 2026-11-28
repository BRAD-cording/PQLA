"""审核台账追加：RTX 4060 Laptop 第三台设备结果。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\05-systematic-audit.md"
s = io.open(P, encoding="utf-8").read()

ADD = """

---

# 第六轮：第三台设备（RTX 4060 Laptop, 8 GB）——已补齐

## 设备与执行

| 项 | 值 |
| --- | --- |
| 主机 | 192.168.3.11（Windows 11 / 用户 hp），SSH 直连 |
| GPU | **NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB，driver 610.91** |
| 运行时 | 初装 TRT **11.5.0.63**（`IInt8MinMaxCalibrator` 已移除）→ 降到 **10.16.1.11** 后可用 |
| 依赖 | 仅 `tensorrt-cu12<11` + `numpy`（不装 torch）；用 ctypes 调 `cudart64_12.dll` 做校准 |
| 产物 | `models/laptop_audit/laptop_audit.json` |

**踩坑记录（可复现）**：TRT 11 移除了 `IInt8MinMaxCalibrator`；Windows 上 `cudart64_12.dll` 不在 PATH，
需从 `site-packages/nvidia/**/bin` 主动加载并 `os.add_dll_directory`。

## 结果

| 模型 | FP32 | INT8 | 体积比 | 判定 |
| --- | ---: | ---: | ---: | --- |
| PathMNIST ViT | 11.21 MB | 11.19 MB | **0.998** | **NO-OP** |
| PathMNIST ResNet-18 | 54.58 MB | 11.66 MB | **0.214** | 已量化 |

## 证据面（更新后）

| 维度 | 覆盖 |
| --- | --- |
| 物理设备 | **3 台**（2× RTX 4090 D + 1× RTX 4060 Laptop + 1× Jetson Orin Nano）→ 实为 4 个设备单元 |
| SM 代际 | **2**（8.9 Ada / 8.7 Ampere） |
| TensorRT 版本 | **2**（10.16.1.11 / 10.3.0） |
| 显存类别 | **2**（24 GB / 8 GB） |
| Transformer 实例 | **11**（8 个自建拓扑 + DeiT-Ti + ViT-Ti + Swin-Ti） |
| CNN 阳性对照 | 6 个单元（3 数据集 × 2 架构）+ timm resnet18 + 4060 上的 r18 |

## 结论变更

`NO-OP` 在**第三台、另一显存类别、消费级功耗包络**的设备上仍然成立，且同一设备上 ResNet-18 正常量化。
因此"这是特定机器的怪现象"这一质疑已被排除。

**仍未覆盖**：datacenter 级加速器（A100/H100）与 NVIDIA NVDLA / 其他厂商 NPU。
"""

s = s.rstrip() + ADD
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("audit updated with 4060 result")
