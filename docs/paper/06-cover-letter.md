# Cover letter (JRTIP submission)

> JRTIP requires the cover letter to state **which specific real-time issues the manuscript addresses**,
> and warns that merely reporting processing time or speed is not a full treatment of real-time issues
> (submission guidelines, "Additional Information"). The paragraph marked below answers that requirement directly.

---

Dear Editor-in-Chief,

We submit the manuscript **"When Does Compression Pay Off? A Real-Time Serving Audit of Precision Ladders for
Lightweight Medical Image Classifiers on a GPU and an Edge SoC"** for consideration in the *Journal of Real-Time
Image Processing*.

**Real-time issues addressed (the required statement).** The manuscript is not a report of "how fast our model is".
It examines four real-time engineering questions that determine whether a medical image classifier can actually meet
a latency budget on deployed hardware:

1. **Which precision rung actually bounds the latency.** We quantify the end-to-end latency and throughput of FP32,
   FP16, INT8 post-training quantization and 2:4 structured sparsity for the same models, and show that the ranking
   is not the one practitioners assume: FP16 delivers 2.94x/2.57x/1.39x while the next rung does not always exist.
2. **Whether the requested precision was applied at all.** We show that TensorRT can produce an "INT8" engine that
   contains no quantized weights, leaving latency unchanged; we establish the engine-size ratio as a necessary
   precondition for interpreting any INT8 latency number, and verify it layer by layer.
3. **Where the latency budget is actually spent.** We measure the preprocessing share of end-to-end latency (3-5%),
   so that the reported speedups are not an artifact of excluding the data path.
4. **Whether the gain survives sustained operation.** We report a 600 s thermal soak with board power, peak
   temperature and GPU-frequency reduction, rather than a single cold-start measurement.

**Findings.** The immediate gain is FP16 (2.94x, 2.57x and 1.39x over FP32 across three architectures, 27 runs
each). INT8 is architecture-dependent in a stronger sense than usually reported: for our ResNets it quantizes
(engine-size ratio 0.16-0.21) and yields 4.06x and 2.94x, whereas for every vision transformer we built — eight
topologies plus three standard timm models — the engine is produced without any INT8 tensor, on two TensorRT
versions and three devices. On the edge device, FP16 gives 1.60x with 58% lower energy per inference.

We believe this is a useful contribution for JRTIP's readership because it converts an informal engineering
assumption into a measurable, falsifiable check that costs one integer comparison per engine.

**Originality and disclosure.** The manuscript is original, is not under consideration elsewhere, and all authors
have approved the submission. All datasets are public benchmarks (MedMNIST v2); no human or animal subjects were
involved. The authors declare no competing interests. The measurement harness and every raw per-configuration
measurement file are retained with SHA-256 manifests and will be deposited upon acceptance. An AI-assisted tool was
used under direct human direction for pipeline execution, statistics aggregation and first-draft preparation; all
design decisions, all numbers and every claim were checked against the retained raw files by the authors.

Yours sincerely,

Yibo Zhang (corresponding author), on behalf of all authors
Muhammad Syafiq bin Mohd Pozi, Osman B Ghazali
School of Computing, Universiti Utara Malaysia (UUM), Sintok, Kedah, Malaysia
zhang_yibo@ahsgs.uum.edu.my
