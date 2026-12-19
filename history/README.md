# Benchmark archive and diagnostics

This archive covers the order-processing pilot and versions 1 through 3 as of November 22, 2026. The [diagnostic report](Benchmark_Diagnostic_Analysis_KO.md) preserves the original analysis in Korean.

| Directory | Purpose |
| --- | --- |
| `originals/` | Nine of ten source materials are standalone files. The tenth, the v2 experiment archive, is inside the v3 archive under `baselines/`. |
| `preservation/` | Versions, sizes, checksums, nested archive verification and reproduced file hashes |
| `analysis/` | Reaggregation, counterfactual history replay, missing-record reconstruction, field experiments and new-sample design |
| `evidence/` | Decisions on withheld records, abstention causes, counterexamples and model and dataset summaries |

## CPU verification

Run the following commands from `history/`. The first checks source integrity. The second also reproduces the diagnostic tables and compares their hashes with the archive.

```sh
python analysis/verify_originals.py
python reproduce.py
```

The replayer reads the v2 archive from v3. To restore a separate copy, run `python analysis/verify_originals.py --export-to originals Benchmark_v2_Experiment_Results.zip`. The exporter checks the public checksum. A [standalone copy](https://raw.githubusercontent.com/ReviveCoding/transaction-evidence-benchmark/v4.0.2/history/originals/Benchmark_v2_Experiment_Results.zip) was also distributed with v4.0.2.

For model execution and public data collection in v3, follow the instructions inside `originals/Benchmark_v3_Reproducibility.zip`. Obtain weights and external conversations from the pinned sources.

## Distribution identity

The [deposit record](preservation/deposited_source_sha256.json) lists the original hashes and sizes of all ten materials. The [public checksums](preservation/source_sha256.json) apply after adjusting citations and machine-specific paths. Use the repository-level `SHA256SUMS` to check this distribution. The original integrated ZIP recorded by the v4 preregistration has SHA-256 `6e32f33db78fd5397f9f4800cc581caf7d89f1b5bf1e2a14eca7303ecb780f5e`.
