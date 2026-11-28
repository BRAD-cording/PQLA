"""列出 ONNX 中靠近输出的节点名与 Q/DQ 节点，用于精确排除。"""
import argparse

import onnx

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--tail", type=int, default=12)
args = ap.parse_args()

m = onnx.load(args.onnx)
nodes = list(m.graph.node)
print(f"total nodes={len(nodes)}")
print("\n最后 12 个节点：")
for n in nodes[-args.tail:]:
    print(f"  {n.op_type:18s} name={n.name}  inputs={list(n.input)[:3]}")

qdq = [n for n in nodes if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
print(f"\nQ/DQ 节点数 = {len(qdq)}")
bias_dq = [n for n in qdq if "bias" in n.name.lower()]
print(f"含 'bias' 的 Q/DQ 节点：{[n.name for n in bias_dq][:10]}")
