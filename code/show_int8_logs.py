"""打印 ViT INT8 构建日志中与回退/跳过相关的行，定位未量化的原因。"""
import json
import re

d = json.load(open("experiments/verify/n1_vit.json", encoding="utf-8"))
lines = d.get("int8", {}).get("sample_int8_logs", [])
print(f"采样日志 {len(lines)} 条：")
for x in lines:
    print(" -", x[:220])

# 完整日志未保存，这里提示需要重新抓取含关键字的部分
print("\n如需完整原因，请用 --verbose 重新构建并过滤 skipping/fallback/unsupported")
