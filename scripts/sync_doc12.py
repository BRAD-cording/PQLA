"""同步 docs/12 中受 N1 影响的 5 处表述。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\12-结果评审-AI4Scholar查重.md"
L = io.open(P, encoding="utf-8").read().splitlines()

L[10] = ("| ViT 的 INT8 收益低于 CNN | 部分 | **已修正**：ViT 的 INT8 实际未生效"
         "（engine 体积比 1.00，9/9 数据集） | 前作归因于 ISA；我们发现的是**量化传播失败**"
         "（位置编码广播缺动态范围）→ 转化为 no-op 检测方法学贡献 |")

L[23] = ("1. **INT8 在本文 ViT 上是 no-op**：engine 体积比 1.00（3 数据集 × 3 架构一致），"
         "权重未被量化；Δlogit 仅 0–1.3e−3，靠输出差异无法察觉。根因是广播张量缺动态范围；")

L[29] = ("- 必须引用 `Is INT8 Portable?` 并明确区分：**他们测跨设备/跨 ISA，我们报告的是"
         "同设备下 INT8 未生效（量化传播失败）以及一个可复用的体积比检测器**；")

L[38] = ("| 审稿人指出 INT8 变慢已被报告 | 低（已改写） | 我们不再声称架构决定 INT8 收益，"
         "改为报告 no-op 现象与检测方法 |")

L[44] = ("最实的定位是**\"反直觉审计 + 双依赖规律\"**：一个工具链陷阱（ViT 的 INT8 静默 no-op，"
         "9/9 复现）+ 一个负结果（结构化稀疏仅 1.0–1.2×）+ 一个跨设备规律（架构差距压缩），"
         "配 81 次工作站测量与 8 次边缘实测。")

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("updated 5 lines in", P)
