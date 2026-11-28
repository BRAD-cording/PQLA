"""Render the pages that carry tables so the layout can be inspected visually."""
import os

import fitz

SRC = "/home/ubuntu/pqqp-overlap/docs/paper/paper_svjour3.pdf"
OUT = "/home/ubuntu/pqqp-overlap/docs/paper/rendered"
os.makedirs(OUT, exist_ok=True)

doc = fitz.open(SRC)
print("pages:", doc.page_count)
for i in range(doc.page_count):
    txt = doc[i].get_text()
    marks = [k for k in ("Table 1", "Table 2", "Table 3", "Table 4", "Table 5", "Table 6", "Fig. 1") if k in txt]
    print(f"p{i+1}: chars={len(txt):5d} contains={marks}")

for i, name in ((8, "p9"), (9, "p10")):
    if i < doc.page_count:
        pix = doc[i].get_pixmap(dpi=150)
        path = os.path.join(OUT, f"{name}.png")
        pix.save(path)
        print("rendered", path, pix.width, "x", pix.height)
