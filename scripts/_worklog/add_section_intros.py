"""Add short lead-in paragraphs to Methods and Results (currently heading -> subsection with no prose)."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

M_INTRO = """## Methods

We describe the data, the models, the serving engines and the measurement protocol, in the order in which the
pipeline runs. Three design choices deserve emphasis up front: normalization statistics come from the training split
only, engines are rebuilt locally on every device, and no INT8 result is reported without an engine-size check.

"""
R_INTRO = """## Results

We report the ladder first (Sect. 4.1), then the INT8 non-application result that determines how the ladder must be
read (Sect. 4.2), then accuracy (Sect. 4.3) and the auxiliary measurements that establish how stable those numbers
are (Sect. 4.4-4.6). Sect. 4.7 reports the sparsity control and Sect. 4.8 the data-handling pitfall that changed our
own numbers by more than most of the effects.

"""

for old, new, tag in (("## 3 Methods\n\n", None, "methods"),
                      ("## 4 Results\n\n", None, "results")):
    pass

if "## Methods\n\n### Data" in s or "## 3 Methods\n\n### 3.1 Data" in s:
    print("already has intro?")

# insert after the Methods heading
for head, intro, tag in (("## 3 Methods\n", M_INTRO, "methods"),
                         ("## 4 Results\n", R_INTRO, "results")):
    idx = s.find(head)
    if idx < 0:
        print(f"MISS {tag}")
        continue
    after = idx + len(head)
    rest = s[after:]
    if rest.lstrip().startswith(("### ", "## ")) and "We describe the data" not in s[:after + 400]:
        s = s[:after] + "\n" + intro[len(head):] + s[after:]
        print(f"OK  {tag} intro inserted")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("done")
