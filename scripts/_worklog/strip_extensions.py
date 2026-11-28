"""Strip the image extension in \\includegraphics so either Fig1.pdf or Fig1.eps resolves."""
import io
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\scripts\build_svjour3.py"
s = io.open(P, encoding="utf-8").read()

anchor = 'tex = re.sub(r"\\\\caption\\{\\\\textbf\\{(?:Fig\\.|Table)\\s+\\d+[a-z]?\\.?\\}\\s*", r"\\\\caption{", tex)'
assert anchor in s, "anchor not found"

add = ('# leave the extension off so graphicx can pick Fig1.pdf (pdftex) or Fig1.eps (source package)\n'
       'tex = re.sub(r"(\\\\includegraphics\\[[^\\]]*\\]\\{[^}]+?)\\.(?:pdf|png|eps)\\}", r"\\1}", tex)\n\n')

if "leave the extension off" not in s:
    s = s.replace(anchor, add + anchor, 1)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("extension stripping added")
else:
    print("already present")
