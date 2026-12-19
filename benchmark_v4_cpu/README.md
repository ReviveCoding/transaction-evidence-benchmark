# Replaying the v4 CPU benchmark

Run the commands below from the repository root. The [v4 research report](../docs/Benchmark_v4_CPU_Experiment_Results_KO.md) records the main experiments, secondary diagnostics and unmeasured outcomes in Korean. See the [historical archive](../history/README.md) for the pilot through v3.

## Choose a replay

The original run used Linux x86-64, Python 3.12.14, SQLite 3.53.1 and Node 24.22.3. The offline checks use NumPy and pandas. The pinned requirements also install jsonschema and Pydantic for a full replay.

```sh
python -m pip install -r benchmark_v4_cpu/requirements.txt
sha256sum --check SHA256SUMS
python benchmark_v4_cpu/reproduce.py verify
python benchmark_v4_cpu/reproduce.py core --output ./new_core_run
```

- `verify` checks the published tables against history masks, recorded model responses and public task scores.
- `core` replays development, selection and both held-out cohorts in a new or empty folder. It checks split overlap, order-level error bounds, transaction faults, counterexamples and slot mismatches. Field selection and comparators are locked before the tests. The two test splits run concurrently when capacity allows. Pass `--jobs 1` to limit memory use.
- `all` includes the transaction replay, public rule and shopping tasks, retail conversations and airline review forms. The first run requires npm and network access to retrieve three fixed models (732,572,000 bytes of weights in total), the CPU runtime and pinned public inputs. The bundled v3 archive contains the required v2 materials.

```sh
python benchmark_v4_cpu/reproduce.py all --output ./new_full_run
python benchmark_v4_cpu/reproduce.py all --output ./second_full_run --reuse-inputs ./new_full_run
```

Reuse copies weights, runtime archives and public files only when their checksums match. The script fetches missing or changed inputs from their pinned sources. npm uses its cache and the distribution lockfile. Model responses, selections and scores are recomputed.

## Compare outputs

`python benchmark_v4_cpu/cold_core.py` copies the code and specifications into a temporary folder and compares 17 deterministic outputs. It records hashes in `results/independent_core_reproduction.json`. Compare gzip contents after decompression to exclude header timestamps.

Some responses differed even with the same seeds, model weights and hardware. After a full run, `python scripts/compare_agents.py ./new_full_run` reports changed choices for matching questions and follow-up calls present in only one run, grouped by model and split.

## Evidence map

Paths are relative to `benchmark_v4_cpu/`.

| Path | Contents |
| --- | --- |
| `freeze/` | Preregistration, held-out splits, budgets, adoption criteria, field choices, selection lock and code hashes |
| `results/evidence/development_all_subsets.csv` | All 1,024 field combinations under the 32, 64 and 128 byte caps |
| `results/evidence/paired_comparisons.csv` and `slices.csv` | Intervals, family-wise error correction and subgroup results |
| `results/evidence/` | Root labels, compressed prediction vectors, actual bytes and method totals |
| `results/diagnostics/` | Overlap, selection precision, order error bounds and byte differences at equal caps |
| `results/stress/` and `results/integrity/` | Database replay, duplicate and ordering tests, rollback, 936 prior counterexamples, ablations and delivery-slot mismatches |
| `results/agents/` | Frozen tasks, per-model decisions, calls, token counts and recorded responses |
| `results/airline_review/` | 60 source conversations, policy, 92 attempted writes and two independently randomized forms |
| `results/runtime_and_provenance.json` and `inputs/` | Runtime, input and model hashes, source versions and licenses |

Each `pass_masks` or `fail_masks` value is a hexadecimal representation of eight little-endian bytes. Bit i encodes the decision for missingness combination i. Neither bit set means abstention. The six bits of i identify omissions in the order target, operation, value, version or sequence, receipt and source of consent. Aggregate compliant and violating histories separately and resample root orders for intervals. The three model logs repeat the deterministic rule results. Count 180 legitimate changes and 360 total cases for that independent rule denominator.

## Input sources

`prepare_public.py` retrieves versioned public inputs and verifies model weights and the llama.cpp distribution. Obtain full conversations, model weights and large datasets from the original distributors.

- [JSON Schema Test Suite (pinned revision)](https://github.com/json-schema-org/JSON-Schema-Test-Suite/tree/e2a68a15cd490750fd6b95e604e4054d7d978d1f)
- [τ²-bench (pinned revision)](https://github.com/sierra-research/tau2-bench/tree/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4)
- [TrajDebug and AgentDebugBench (pinned revision)](https://github.com/THU-KEG/TrajDebug/tree/5b04f98b1995ec758d9aba70940d17bb7d2d169b)
- [llama.cpp b12590](https://github.com/ggml-org/llama.cpp/releases/tag/b12590)
