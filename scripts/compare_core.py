"""Compare a fresh CPU core run to the archived v4 results."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"
ADDITIONAL = (
    "freeze/integrity_extension.json",
    "results/diagnostics/order_error_bounds.csv",
    "results/diagnostics/selection_precision.csv",
    "results/diagnostics/split_overlap.csv",
    "results/stress/ablation.csv",
    "results/stress/bounded.json",
    "results/stress/cross_order_key.csv",
    "results/stress/legacy_witness_summary.json",
    "results/stress/legacy_witnesses.csv",
    "results/stress/transaction_and_masks.json",
    "results/integrity/summary.json",
    "results/integrity/witnesses.csv",
)


def digest(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def development_statistics(root):
    result = json.loads((root / "results/evidence/development.json").read_bytes())
    del result["time_seconds"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory supplied to reproduce.py core --output")
    fresh = parser.parse_args().run / "benchmark_v4_cpu"
    recorded = json.loads((BASELINE / "results/independent_core_reproduction.json").read_bytes())["tables"]
    files = dict.fromkeys(ADDITIONAL)
    files.update(recorded)
    differences = []
    for name, recorded_hash in files.items():
        baseline_hash = digest(BASELINE / name)
        if (recorded_hash is not None and baseline_hash != recorded_hash) or digest(fresh / name) != baseline_hash:
            differences.append(name)
    if development_statistics(fresh) != development_statistics(BASELINE):
        differences.append("results/evidence/development.json (excluding time_seconds)")
    if differences:
        raise SystemExit("Replay differences:\n" + "\n".join(differences))
    print(f"Matched {len(files)} locked outputs and the development statistics. "
          "Gzip payloads were compared after decompression.")


if __name__ == "__main__":
    main()
