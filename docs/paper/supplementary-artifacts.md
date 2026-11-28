# Supplementary material: artifact inventory

This file accompanies the manuscript. It is not part of the 12-page limit.

## Appendix A. Artifact inventory

| Artifact | Path | Content |
| --- | --- | --- |
| Workstation sweep | `experiments/sweep30n/` | 81 dense + 9 sparsity raw JSON |
| INT8 application audit | `experiments/verify/` | engine sizes, Δlogit, per-dataset and retrained-model checks |
| Latency repeatability | `experiments/repeat/` | 9 configurations × 3 independent builds |
| Batch sweep | `experiments/batcharch9/` | 27 files, batch 1/8/32 × 3 architectures × 3 datasets |
| Edge measurements | `experiments/edge30n/` | 8 latency/power runs + 4 end-to-end runs |
| Statistics | `experiments/post/` | BH-FDR table, official-baseline comparison, no-op table, summary tables |
| Manifests | `experiments/*/manifest.json` | file SHA-256, code hash, git commit, environment |
