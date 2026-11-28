"""Resync claims C5/C9 to the rewritten abstract and add C10 for the Q/DQ control."""
import io
import re

B = r"D:\Harness\pqqp-overlap\scripts\build_claim_plan.py"
s = io.open(B, encoding="utf-8").read()

# C5: the edge sentence
s = re.sub(r'     "RE:On the edge, FP16 gives 1\\\.60\u00d7\.\*\?end-to-end\\s\+latency\\\.",',
           '     "RE:On the edge, FP16 gives 1\\\\.60\u00d7.*?end-to-end\\\\s+latency\\\\.",', s)

# C9: the ViT sentence in the new abstract
s = re.sub(r'     "RE:for every vision transformer we built it\\s\+does not quantize at all\.\*\?three\\s\+devices\\\.",',
           '     "RE:for every vision transformer we built it sl\\\\.*?zero INT8\\\\s+tensors\\\\.",', s)

# add C10 right after the C9 tuple
anchor = '     "experiments/post/batch_noop.md", "strong", "DEMONSTRATES", "RESULT"),'
c10 = (anchor + '\n    ("C10",\n'
       '     "RE:the same network under an explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors",\n'
       '     "experiments/qdq_control_summary.json", "strong", "DEMONSTRATES", "RESULT"),')
if "C10" not in s:
    s = s.replace(anchor, c10, 1)

io.open(B, "w", encoding="utf-8", newline="\n").write(s)

# report the C5/C9/C10 lines
for key in ('"C5"', '"C9"', '"C10"'):
    i = s.find(key)
    print(s[i:i+160].split("\n")[0], "|", s[i:i+200].split("\n")[1][:120] if i > 0 else "MISS")
