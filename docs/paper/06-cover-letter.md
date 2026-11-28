# Cover letter (JRTIP submission)

> JRTIP requires the cover letter to state **which specific real-time issues the manuscript addresses**, and warns
> that merely reporting processing time or speed is not a full treatment of real-time issues (submission guidelines,
> "Additional Information"). The four numbered paragraphs below answer that requirement directly.

---

Dear Editor-in-Chief,

We submit the manuscript **"When Does Compression Pay Off? A TensorRT Audit of Implicit and Explicit INT8 Paths for
Lightweight Medical Image Classifiers"** for consideration in the *Journal of Real-Time Image Processing*.

**Real-time issues addressed (the required statement).** The manuscript is not a report of "how fast our model is".
It examines four real-time engineering questions that decide whether a medical image classifier can meet a latency
budget on deployed hardware:

1. **Which precision rung actually bounds the latency.** We quantify end-to-end latency and throughput for FP32,
   FP16, INT8 post-training quantization and 2:4 structured sparsity on the same models, and show that the ranking is
   not the one practitioners assume: FP16 delivers 2.94x/2.57x/1.39x, while the next rung does not always exist.
2. **Whether the requested precision was applied at all.** We show that TensorRT's implicit calibration path can
   return an "INT8" engine containing no quantized weights, leaving latency unchanged. We establish the engine-size
   ratio as a one-comparison screen for that failure, and — through two controls — locate the fault in the path
   rather than in the architecture: an entropy calibrator changes nothing, while the same network under an explicit
   symmetric Q/DQ graph quantizes to 206 INT8 tensors at 0.38x the FP32 engine size.
3. **Where the latency budget is actually spent.** We measure the preprocessing share of end-to-end latency (3-5%),
   so the reported speedups are not an artifact of excluding the data path.
4. **Whether the gain survives sustained operation.** We report a 600 s thermal soak with board power, peak
   temperature and frequency reduction, rather than a single cold-start measurement.

**Findings.** FP16 is the immediate gain (2.94x, 2.57x and 1.39x over FP32 across three architectures, 27 runs
each). INT8 behaves differently by architecture: for our ResNets the implicit path quantizes (engine-size ratio
0.16-0.21) and yields 4.06x and 2.94x, whereas for every vision transformer we built it produced an FP32 engine —
no INT8 tensors, size unchanged. The controls then show that this is a property of the implicit path, not of
transformers: given an explicit Q/DQ graph the same ViT quantizes. On the edge device, FP16 gives 1.60x with 58%
lower energy per inference.

We believe this suits JRTIP's readership because it turns an informal engineering assumption ("INT8 will give us
another speedup") into a measurable check that costs one integer comparison per engine, and because it shows what
the failure looks like when it occurs silently.

**Originality and disclosure.** The manuscript is original, is not under consideration elsewhere, and all authors
have approved the submission. All datasets are public benchmarks (MedMNIST v2); no human or animal subjects were
involved. The authors declare no competing interests. The measurement harness, every raw per-configuration
measurement file and the manuscript sources are publicly available at https://github.com/BRAD-cording/PQLA under an
MIT licence. An AI-assisted tool was used under direct human direction for pipeline execution, statistics
aggregation and first-draft preparation; all design decisions, all numbers and every claim were checked against the
retained raw files by the authors.

Yours sincerely,

Yibo Zhang (corresponding author), on behalf of all authors
Muhammad Syafiq bin Mohd Pozi, Osman B Ghazali
School of Computing, Universiti Utara Malaysia (UUM), Sintok, Kedah, Malaysia
zhang_yibo@ahsgs.uum.edu.my
