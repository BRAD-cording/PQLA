"""Trim ~110 words of non-essential prose so the paper returns to 12 pages.

Targets: the Discussion redundancy and two verbose sentences in Methods; nothing that carries a claim.
"""
import io
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
saved_total = 0

REPL = [
    # Discussion: the decision-procedure intro is redundant with the list itself
    ("**What a practitioner should do.** Our results support a short decision procedure:",
     "**What a practitioner should do.** Our results support a short procedure:"),
    # Methods: verbose framing
    ("We describe the data, the models, the serving engines and the measurement protocol, in the order in which the\n"
     "pipeline runs. Three design choices deserve emphasis up front: normalization statistics come from the training "
     "split\nonly, engines are rebuilt locally on every device, and no INT8 result is reported without an engine-size "
     "check.",
     "We describe data, models, serving engines and measurement protocol in pipeline order. Three choices matter up "
     "front:\nnormalization statistics come from the training split only, engines are rebuilt on every device, and no "
     "INT8 result\nis reported without an engine-size check."),
    # Results intro: shorter map
    ("We report the ladder first (Sect. 4.1), then the INT8 non-application result that determines how the ladder "
     "must\nbe read (Sect. 4.2), then accuracy (Sect. 4.3) and the auxiliary measurements that characterise how "
     "stable\nthose numbers are (Sect. 4.4-4.6). Sect. 4.7 reports the sparsity control and Sect. 4.8 the data-handling "
     "pitfall that changed our\nown numbers by more than most of the effects.",
     "We report the ladder (Sect. 4.1), the INT8 non-application result that determines how it must be read "
     "(Sect. 4.2),\nthen accuracy (Sect. 4.3) and the measurements that characterise its stability (Sect. 4.4-4.6). "
     "Sect. 4.7 gives the\nsparsity control and Sect. 4.8 the data-handling pitfall that moved our own numbers by more "
     "than most of the effects."),
]

for old, new in REPL:
    if old in s:
        saved_total += len(old.split()) - len(new.split())
        s = s.replace(old, new, 1)
        print("OK  ", old[:44].replace("\n", " "))
    else:
        print("MISS", old[:44].replace("\n", " "))

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("words saved:", saved_total)
