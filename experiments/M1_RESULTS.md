# M1 · 真实权重测量（进行中，被主机下线中断）

> 运行环境：`ubuntu@223.107.73.4:1606` · 2026-11-26 00:50–00:55 (CST)
> 中断原因：目标主机四个端口（22/1606/80/443）+ ICMP 全部不可达，traceroute 未到目标。**与代码/方案无关。**

## M1a · magnitude 剪枝（已完成）

模型：`TinyLlama/TinyLlama-1.1B-Chat-v1.0`（1.1B，Llama 架构，非 gated）
设置：155 个线性层，p=0.5，groupsize=128，权重级测量（无需前向/校准）
脚本：`code/measure_rho.py`

| b | ρ（权重加权） | 1−ρ² | 含 ρ<1 的组占比 | Δ_total | Δ_scale |
| --- | --- | --- | --- | --- | --- |
| 2 | **1.0000** | 0.0000 | **0.0%** | 0.000e+00 | 0.000e+00 |
| 4 | **1.0000** | 0.0000 | **0.0%** | 0.000e+00 | 0.000e+00 |

**判读**：在真实 LLM 权重上，magnitude 剪枝**从不剪掉块内最大元**——Harma 定理的前提不是"近似成立"，是**精确成立**。因此该剪枝族下尺度通道**结构性为零**，合成实验的 C1 在现实中复现。

**证据出处**：远端 `experiments/rho_tinyllama_p50.json`（主机下线前已写出；因不可达**尚未回传**）。终端输出已逐字记录于会话。

## M1b · Wanda 式剪枝（已完成，后端切换为本地 CPU + ModelScope）

缘由：远端主机下线后，HF 直连不通、`hf-mirror` 308 跳回被墙地址。改为**本地 CPU + ModelScope 模型 + 本地语料**，不依赖任何被墙服务。

- 模型：`Qwen/Qwen2-0.5B-Instruct`（ModelScope，988 MB，169 个线性层）
- 打分：Wanda 式 `|w|·E|x|`，真实激活（8×512 token，本地语料 52,782 字符）
- 脚本：`code/measure_rho_wanda.py --text-file ...`

| b | ρ（加权） | 1−ρ² | 含 ρ<1 的组占比 | Δ_total | Δ_scale |
| --- | --- | --- | --- | --- | --- |
| 2 | **0.9990** | 0.0019 | **0.50%** | −2.07e−07 | +2.07e−07 |
| 4 | **0.9990** | 0.0019 | **0.50%** | −5.24e−09 | +5.24e−09 |

**一致性自检**：`Δ_scale = errA_old − errA` 与 `Δ_total = errA − errB` 幅值相等、符号相反 → "整个 Δ 就是尺度项"，实现路径与定义自洽。

**判读**：Wanda 这类按"权重×激活"打分的剪枝器，同样几乎不剪块内最大元（仅 0.5% 的组）。两个独立模型、两种剪枝准则，ρ 均 ≈1。

**局限（必须写进论文）**：
1. 0.5B / 1.1B 小模型；更大模型上 ρ 可能不同（分布尾部更厚）。
2. 校准仅 8×512 token，列范数估计有噪声；正式实验需 128×2048。
3. **未测 SparseGPT**（Hessian 加权），其显著度与幅值解耦最强，是唯一可能真正打破前提的剪枝器——需 GPU 与 `fast-hadamard-transform` 之外的依赖（GPTQ 路径可用）。
4. 未测混合精度、旋转基（QuaRot 因无 nvcc 不可用）。

## 结论（M1 汇总）

| 剪枝器 | 模型 | ρ | 尺度通道 |
| --- | --- | --- | --- |
| magnitude | TinyLlama-1.1B | **1.0000**（精确） | 结构性为零 |
| Wanda | Qwen2-0.5B | **0.9990** | ≈0（仅 0.5% 组） |

→ **尺度通道在实践剪枝器下不是"小"，是基本关闭。** 这一条同时解释了：Harma 定理为何在真实模型上成立（前提被满足）、PQQP 的单调性为何经验上成立（干扰项太小翻不动符号）。

## 恢复后第一条命令

```bash
ssh -p 1606 ubuntu@223.107.73.4
cd ~/pqqp-overlap
tail -40 experiments/wanda_run.log 2>/dev/null
# 若未跑完/未启动：
HF_ENDPOINT=https://hf-mirror.com nohup ~/miniforge3/envs/pqqp/bin/python -u \
  code/measure_rho_wanda.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --p 0.5 --bits 2 4 --nsamples 32 \
  --out experiments/rho_wanda_tinyllama_p50.json > experiments/wanda_run.log 2>&1 & disown
# 回传已完成的结果：
scp -P 1606 ubuntu@223.107.73.4:~/pqqp-overlap/experiments/rho_tinyllama_p50.json experiments/
```

## 已核对的环境事实（恢复后无需重装）

| 项 | 值 |
| --- | --- |
| Python | 3.9.23（`~/miniforge3/envs/pqqp`） |
| torch | 2.2.1+cu121，CUDA True，2×RTX 4090 D 23.5 GiB cc8.9 |
| transformers / accelerate / numpy | 4.56.2 / 0.27.2 / 1.26.4 |
| GPU 矩阵乘 | ✅ OK |
| nvcc | ❌ 无 → `fast-hadamard-transform` 装不上 → **QuaRot 暂不可用**（RTN/GPTQ 不受影响） |
| 磁盘 | 61 GB 可用（装完环境后） |
| RAM | 125 GB 总 |

详见远端 `experiments/env_report.txt`（同样因下线未回传）。
