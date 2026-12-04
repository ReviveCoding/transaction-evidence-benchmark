# Transaction Evidence Benchmark

Two order histories can end with the same updated address even if only one recorded customer consent before the change. This benchmark removes combinations of six evidence sources and tests whether an evaluator can still pass a compliant history, reject a violation, or defer when the remaining records are inconclusive.

## Results

| Evaluation | Comparator | Result |
|---|---|---|
| New orders under four familiar policies, 64 additional bytes per history | Copying source fields and row positions vs a transaction-linked record | Compliant histories automatically passed rose from 24.52% to 48.85%. Confirmed violations rose from 75.13% to 86.70%. The paired 95% intervals for the gains were 23.10 to 25.52 and 10.67 to 12.46 percentage points. |
| Two held-out policy mechanisms, same byte cap | The same fixed-field and transaction-linked records | Automatic passes rose from 19.23% to 24.68%. The proposed field-selection objective tied exhaustive positive-coverage selection at 64 bytes in both evaluations. |
| Clarification in 360 synthetic customer tasks | Ask whenever the target is ambiguous vs ask when possible final actions differ | Questions fell from 120 to 80. Both rules completed all 180 authorized changes and passed all 360 tasks. |
| Public retail evaluation | Replaying published traces, and separately running new agent conversations | Replay agreed with the official database outcome in 576 of 576 published runs. The agents achieved none of the 50 required state changes in the fresh retail evaluation. |

Each evidence test uses 2,000 distinct root orders, two opposite-label histories per order, and 64 source-loss patterns per history. Automatic pass rates include compliant refusals. In the familiar-policy test, 63,936 of 65,472 remaining compliant deferrals involved a legitimate write. The confirmed gains apply to these test conditions. Real review cost and transaction-level consent accuracy on the airline conversations remain unmeasured. [Integrated analysis (PDF)](docs/Benchmark_Integrated_Analysis_KO.pdf) · [Editable analysis](docs/Benchmark_Integrated_Analysis_KO.md) · [v4 results](docs/Benchmark_v4_CPU_Experiment_Results_KO.md)

## Reproduce

Use Python 3.12 on Linux and run from the repository root. The stored-result checks and offline core replay require NumPy and pandas. The core reads a 119 KiB historical witness table. The full replay stages three studies, extracting the v2 ZIP from the v3 archive.

```bash
python -m pip install --constraint benchmark_v4_cpu/requirements.txt numpy pandas
sha256sum --check --strict --quiet SHA256SUMS
python benchmark_v4_cpu/reproduce.py verify
python benchmark_v4_cpu/reproduce.py core --output ./new_core_run
python scripts/compare_core.py ./new_core_run
```

Use a new or empty output directory. Each full replay launches its model servers on private Unix sockets. For a standalone model replay, pass the same fresh `--output DIR` to `agents_cpu.py development` and `agents_cpu.py locked` so the latter can verify the development lock. An explicit `--port` uses authenticated loopback TCP on Linux. The verifier aggregates 360,000 stored prediction vectors and 3,864 recorded synthetic model completions. The replay freezes the field and comparator choices before running the two independent test cohorts. It uses up to two CPU workers by default. Pass `--jobs 1` to reduce peak memory. The comparison checks 29 files, including decompressed prediction payloads, and the development statistics after removing elapsed time.

For a second full replay, pass `--reuse-inputs ./previous_full_run` to `all` to reuse model weights and public inputs whose checksums match. Each run generates its own model responses and scores. [Full reproduction guide](benchmark_v4_cpu/README.md)

To regenerate the paired estimates and subgroup rates alone, run the following command from the repository root. It uses the same comparison code as the core and full replays and reads each test export once.

```bash
python benchmark_v4_cpu/compare_exports.py benchmark_v4_cpu/results/evidence \
  benchmark_v4_cpu/freeze/selection_lock.json ./paired-reports
```

Fresh model inference can give different choices for the same inputs, even with the same weights, seed and host. After a full run, compare its model logs with the archived choices using `python scripts/compare_agents.py ./new_full_run`. The report counts changed answers to shared prompts and calls that occur in only one run when an earlier answer changes the interaction.

## Continuous integration and delivery

GitHub Actions runs the integrity checks and independent CPU replay on pull requests, pushes to main and version tags. Manual runs are also available. A pushed version tag publishes the tagged source, results, reports and checksums as a ZIP after the replay passes. Download the ZIP and its SHA-256 file from the same release into an empty directory, then run `sha256sum --check ./*.sha256` there. [Workflow](.github/workflows/benchmark.yml)

## Evidence and data

| Path | Contents |
|---|---|
| [Frozen protocol](benchmark_v4_cpu/freeze/Benchmark_v4_Preregistration.json) | Root-order splits, budgets, comparators and claim thresholds |
| [Per-order results](benchmark_v4_cpu/results/evidence) | Raw prediction masks, byte accounting, paired estimates and strata |
| [Stress tests](benchmark_v4_cpu/results/stress) and [record delivery checks](benchmark_v4_cpu/results/integrity) | Rollbacks, retries, indistinguishable histories and record routing |
| [Agent results](benchmark_v4_cpu/results/agents) and [external evaluations](benchmark_v4_cpu/results) | Saved CPU responses, public benchmark outcomes and corrected retail scores |
| [Historical studies](history/README.md) | Pilot through v3 source packages, diagnostic tables, and original and distribution checksums |
| [Third-party notices](benchmark_v4_cpu/inputs/licenses) | Notices accompanying the distributed upstream material |
