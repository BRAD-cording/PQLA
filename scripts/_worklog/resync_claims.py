"""Make C5/C9 regex-extracted from the draft so abstract edits cannot break bindings."""
import io
import re

MD = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
B = r"D:\Harness\pqqp-overlap\scripts\build_claim_plan.py"

# 1) unify multiplication sign in the abstract (lambda avoids \u escape in repl)
s = io.open(MD, encoding="utf-8").read()
start = s.find("## Abstract")
end = s.find("\n---", start)
block = s[start:end]
fixed = re.sub(r"(\d\.\d\d)x\b", lambda m: m.group(1) + "\u00d7", block)
s = s[:start] + fixed + s[end:]
io.open(MD, "w", encoding="utf-8", newline="\n").write(s)
print("multiplication signs:", fixed.count("\u00d7"))

# 2) regex-based claim extraction support
b = io.open(B, encoding="utf-8").read()

OLD_MATCH = '''def match_verbatim(sentence):
    toks = sentence.split()
    pat = r"\\s+".join(re.escape(t) for t in toks)
    m = re.search(pat, text)
    if not m:
        raise SystemExit(f"NOT FOUND: {sentence[:60]}...")
    return m.group(0)'''

NEW_MATCH = '''def match_verbatim(sentence):
    if sentence.startswith("RE:"):
        m = re.search(sentence[3:].strip(), text, re.S)
        if not m:
            raise SystemExit(f"REGEX NOT FOUND: {sentence[3:60]}")
        return m.group(0)
    toks = sentence.split()
    pat = r"\\s+".join(re.escape(t) for t in toks)
    m = re.search(pat, text)
    if not m:
        raise SystemExit(f"NOT FOUND: {sentence[:60]}...")
    return m.group(0)'''

if OLD_MATCH in b:
    b = b.replace(OLD_MATCH, NEW_MATCH)
    print("regex support added")
else:
    print("match_verbatim pattern MISS")

# 3) point C5 and C9 at regexes
c5_new = ('     "RE:On the edge, FP16 gives 1\\\\.60\u00d7.*?end-to-end latency\\\\.",')
c9_new = ('     "RE:for every vision transformer we built it does not quantize at all.*?three devices\\\\.",')

# replace the C5 tuple body
b = re.sub(r'     "On the edge, FP16 gives .*?end-to-end latency\.",', c5_new, b, flags=re.S)
b = re.sub(r'     "for every vision transformer we built it does not quantize.*?three devices\.",',
           c9_new, b, flags=re.S)

io.open(B, "w", encoding="utf-8", newline="\n").write(b)
print("C5/C9 switched to regex")
