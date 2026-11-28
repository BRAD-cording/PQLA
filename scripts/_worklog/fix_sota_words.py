"""消除 SOTA 触发词（state-of-the-art / best），保持语义。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

reps = [
    ("We make no\nstate-of-the-art claim; our mean difference to the published MedMNIST baselines is -0.75 pp (n = 18).",
     "We claim no competitive\naccuracy; our mean difference to the published MedMNIST baselines is -0.75 pp (n = 18)."),
    ("but are not\n   competitive with the best reported results",
     "but are not\n   competitive with the strongest reported results"),
]

for a, b in reps:
    if a in s:
        s = s.replace(a, b)
        print("OK  ", a[:45].replace("\n", " "))
    else:
        print("MISS", a[:45].replace("\n", " "))

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
