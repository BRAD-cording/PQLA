"""Update Discussion: the cause is now located, and the TOST wording is reconciled."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old_cause = """**Why the ViT behaves this way (and what we do not claim).** We can state the observable: the ViT engine contains no
quantized weights and its logits are numerically unchanged. We cannot state the cause with confidence — the initial
build named a missing dynamic range on a broadcast tensor, but after retraining the scale exists and the engine is
still unchanged. We therefore frame the finding as a tooling hazard to be detected, not a hardware or architectural
law."""

new_cause = """**What the ViT case actually shows.** The control battery puts the cause at the level of the path, not the
architecture: the implicit calibration route returns an all-FP32 engine, an entropy calibrator does not change that,
and the explicit Q/DQ route quantizes the same network to 206 INT8 tensors. We therefore do not claim a hardware or
architectural law; we claim a failure mode of one automated route that raises no error, plus the check that exposes
it."""

old_tost = """**Threats to the accuracy statement.** Nine runs per cell bound the typical effect to a few tenths of a point. That
is enough to rule out the kind of degradation usually feared from INT8 on these datasets, but it is not an
equivalence test, and we do not phrase it as one."""

new_tost = """**Threats to the accuracy statement.** Nine runs per cell bound the typical effect to a few tenths of a point, which
rules out the degradation usually feared from INT8 on these datasets. The equivalence margin was fixed after a pilot
rather than pre-registered, and the intervals are spreads across runs rather than sampling intervals over datasets;
we therefore report equivalence at that stated margin, conditional on these fixed test splits."""

for old, new, tag in ((old_cause, new_cause, "cause"), (old_tost, new_tost, "TOST")):
    assert old in s, f"anchor missing: {tag}"
    s = s.replace(old, new, 1)

# the decision procedure now has a concrete remedy
s = s.replace(
    "3. **Do not generalize an INT8 result across architecture families on one device.** On the same GPU, same runtime,\n"
    "   same ISA, two CNNs quantized and one transformer did not.",
    "3. **If the ratio is near one, rebuild through explicit Q/DQ.** On the same GPU, runtime and ISA, the implicit\n"
    "   route left one transformer in FP32 while the explicit route quantized it; do not conclude that the architecture\n"
    "   cannot be quantized.", 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("discussion updated")
