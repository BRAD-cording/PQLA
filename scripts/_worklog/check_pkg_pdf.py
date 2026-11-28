"""Report the page count and first-page header of the independently compiled package."""
import fitz

d = fitz.open("/tmp/pkgtest/main.pdf")
print("pages:", d.page_count)
t = d[0].get_text().strip().splitlines()
print("first lines:")
for line in t[:4]:
    print("  ", line[:70])
