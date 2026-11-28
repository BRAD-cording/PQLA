"""Add global Unicode->LaTeX normalisation to build_svjour3.py."""
import io

P = r"D:\Harness\pqqp-overlap\scripts\build_svjour3.py"
s = io.open(P, encoding="utf-8").read()

anchor = 'io.open(OUT, "w", encoding="utf-8", newline="\\n").write(tex)'
if anchor not in s:
    raise SystemExit("anchor not found")

PATCH = '''# --- global Unicode -> LaTeX normalisation (font independent) ---
_UNI = {
    "\\u00d7": r"$\\times$", "\\u2013": "--", "\\u2014": "---", "\\u00b1": r"$\\pm$",
    "\\u2264": r"$\\le$", "\\u2265": r"$\\ge$", "\\u0394": r"$\\Delta$",
    "\\u00b0": r"$^{\\circ}$", "\\u00b7": r"$\\cdot$", "\\u2212": r"$-$",
    "\\u2192": r"$\\rightarrow$", "\\u2260": r"$\\neq$", "\\u2248": r"$\\approx$",
    "\\u26a0\\ufe0f": "Note:", "\\u26a0": "Note:",
}
for _k, _v in _UNI.items():
    tex = tex.replace(_k, _v)

'''

if "_UNI" not in s:
    s = s.replace(anchor, PATCH + anchor, 1)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("patched with _UNI")
else:
    print("already patched")
