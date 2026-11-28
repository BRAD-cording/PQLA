"""Fix table/caption/header defects: stray warning glyph, missing period, running title, cell wrapping."""
import io
import re

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

# 1) the warning glyph inside the table became the literal text "Note:" via Unicode normalisation.
s = s.replace("| ViT (6 blocks) | 1.39× | [1.29, 1.50] | 0.91× ⚠ | [0.84, 0.98] |",
              "| ViT (6 blocks) | 1.39× | [1.29, 1.50] | 0.91× a | [0.84, 0.98] |")
s = s.replace("⚠ The ViT INT8 row is **not** an INT8 benefit: see §4.2. The number is what you measure when you *ask* for INT8.",
              "^a^ The ViT INT8 row is **not** an INT8 benefit: see Sect. 4.2. The number is what you measure when you "
              "*ask* for INT8 on an engine that was never quantized.")

# 2) caption punctuation lost when the caption was rewritten
s = s.replace("**Fig. 1** Precision ladder on the RTX 4090 D (batch = 1) Mean speedup",
              "**Fig. 1** Precision ladder on the RTX 4090 D (batch = 1). Mean speedup")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("stray glyph:", s.count("⚠"), "| caption period:", "(batch = 1). Mean" in s)

# 3) builder: running title + keep short cells from wrapping
B = r"D:\Harness\pqqp-overlap\scripts\build_svjour3.py"
b = io.open(B, encoding="utf-8").read()

if "\\titlerunning" not in b:
    b = b.replace('tex += "\\\\title{" + title + "}\\n\\n"',
                  'SHORT = "When Does Compression Pay Off?"\n'
                  'tex += "\\\\titlerunning{" + SHORT + "}\\n"\n'
                  'tex += "\\\\title{" + title + "}\\n\\n"')
    print("titlerunning added")

if "keep cells from wrapping" not in b:
    anchor = 'body, n_tbl = re.subn(r"\\\\begin\\{longtable\\}\\[\\]\\{(.*?)\\}(.*?)\\\\end\\{longtable\\}",'
    helper = '''# keep numeric ranges and verdicts on one line inside tables
def nowrap_cells(block):
    block = re.sub(r"(\\[[\\-\\d.,\\s]+\\])", r"\\\\mbox{\\1}", block)
    block = block.replace("not quantized", "\\\\mbox{not quantized}")
    block = block.replace("parse rejected", "\\\\mbox{parse rejected}")
    return block


'''
    b = b.replace(anchor, helper + anchor, 1)
    b = b.replace('body, n_tbl = re.subn(', 'body, n_tbl = re.subn(', 1)
    # apply the helper inside conv_table's returned block
    b = b.replace('            f"\\\\begin{{tabular}}{{{head.strip()}}}\\n{inner.strip()}\\n\\\\end{{tabular}}}}\\n"',
                  '            f"\\\\begin{{tabular}}{{{head.strip()}}}\\n{nowrap_cells(inner.strip())}\\n\\\\end{{tabular}}}}\\n"')
    print("cell nowrap added")

io.open(B, "w", encoding="utf-8", newline="\n").write(b)
