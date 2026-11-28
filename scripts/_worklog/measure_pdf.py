"""Report how full the last pages are, to size the trim correctly."""
import fitz

d = fitz.open("paper_svjour3.pdf")
print("pages:", d.page_count)
for k in range(max(0, d.page_count - 3), d.page_count):
    t = d[k].get_text().strip()
    first = t.split("\n")[0][:70] if t else "(empty)"
    print(f"p{k+1}: chars={len(t):5d}  first={first}")
