"""Update the Conclusion to the corrected finding."""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

old = """Compression pays off, but not along the ladder practitioners expect. On a workstation GPU and a Jetson-class device,
FP16 delivered every gain we could defend — 2.94×/2.57×/1.39× on three architectures, 1.60× with 58% lower energy on
the edge — while INT8 was either a large win (4.06× for ResNet-18) or **not applied at all** (our ViT: engine size
unchanged, logits unchanged). The accuracy cost we could detect was negligible (no comparison survived correction at
BH correction, largest change 0.30 pp), which we report as an absence of detected difference rather than as
equivalence.

The transferable artifact is a one-line precondition: report `size(INT8)/size(FP32)` before reporting an INT8
speedup. Without it, "INT8 gave 0.91×" and "INT8 was not applied at all" are indistinguishable in a results table."""

new = """Compression pays off, but not along the ladder practitioners expect. On a workstation GPU and a Jetson-class device,
FP16 delivered every gain we could defend — 2.94×/2.57×/1.39× on three architectures, 1.60× with 58% lower energy on
the edge — while INT8 was a large win for the CNNs (4.06×) and, for the ViT, **an engine that had not been quantized
at all**: same size, same logits. The accuracy cost we could detect was negligible (no comparison survived BH
correction, largest change 0.30 pp), which we report as an absence of detected difference rather than as
equivalence.

What makes the ViT case actionable is that the failure is not in the architecture. Under an explicit symmetric Q/DQ
graph the same network quantizes to 206 INT8 tensors at 0.38× the FP32 engine size, and an entropy calibrator leaves
the implicit path no better; so the silent no-op belongs to the implicit calibration path, not to transformers. The
transferable artifacts are therefore two: report `size(INT8)/size(FP32)` before reporting an INT8 speedup, and when
it comes back near one, build the network through explicit Q/DQ instead of trusting the flag."""

assert old in s, "conclusion anchor missing"
s = s.replace(old, new, 1)

# precision tweak: name the path when saying an engine is unquantized
s = s.replace("its engine is not quantized, so they carry no information about INT8 accuracy",
              "its implicit-path engine is not quantized, so they carry no information about INT8 accuracy", 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("conclusion updated")
