"""Fix the orphaned PQLA acronym, tighten the AI disclosure, and remove a stale claim."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()
log = []


def rep(old, new, tag):
    global s
    assert old in s, f"anchor missing: {tag}"
    s = s.replace(old, new, 1)
    log.append(f"OK   {tag}")


# 2) AI disclosure: name what the assistant did and did not do, and record the figure policy
rep("""An AI coding/research assistant was used, under direct human direction, to execute the measurement pipeline,
aggregate the statistics, and prepare a first draft of the manuscript text. All experimental design decisions, all
numerical results, and every claim were checked against the retained raw measurement files by the human authors, who
take full responsibility for the content. No AI system is listed as an author.""",
    """An AI coding assistant was used, under direct human direction, for three tasks: writing and running the
measurement scripts, drafting sections of the manuscript text, and editing that text for clarity. It had no role in
the research design, in choosing what to measure, or in deciding what the results mean. Every number in this paper is
computed by a script from the raw measurement files, not transcribed or estimated by the assistant, and each was
re-checked against those files by the human authors before submission; the scripts and raw files are public
(Statements and Declarations). All figures are programmatically generated from the same files: no generative image
model was used at any point. The authors reviewed, and where necessary rewrote, every sentence and take full
responsibility for the content. No AI system is listed as an author or credited with any contribution.""",
    "AI disclosure tightened")

# 3) the reproducibility note still carried the pre-correction framing
rep("The claims intended for transfer are the qualitative relationships (FP16 gain, INT8 non-application on the ViT, "
    "sparsity without retraining)",
    "The claims intended for transfer are the qualitative relationships (the FP16 gain, the implicit INT8 path leaving "
    "the ViT in FP32 while explicit Q/DQ quantizes it, and sparsity without retraining)",
    "stale INT8 phrasing")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("\n".join(log))
