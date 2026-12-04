"""Verify the stored results or replay the benchmark in an empty directory."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / "history"
WITNESSES = Path("evidence/residual_witnesses.csv")
BASELINE_ARCHIVES = (
    "Benchmark_Experiments_Code_Data_Results.zip",
    "Benchmark_v2_Experiment_Results.zip",
    "Benchmark_v3_Reproducibility.zip",
)
CORE_CHECKS = ("sampling_audit", "stress", "integrity4")
FULL_CHECKS = ("legacy_checks", "public_rules", "webshop", "public_traj_replay", "public_retail",
               "retail_score", "retail_scope_replay", "public_question_check", "secondary_analysis",
               "verify_results")


def copy_verified(source, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    with destination.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {source.name}")


def setup(target, full=False):
    target = target.resolve()
    if any(target.is_relative_to(path) for path in (ROOT, HISTORY, ROOT.parent / ".git")):
        raise ValueError("Choose an output directory outside the benchmark sources and history.")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError(f"Output directory must be new or empty: {target}")
    work = target / ROOT.name
    work.mkdir(parents=True)
    modules = ("evidence_run", "traces", "codec4", "prediction_io", "compare_exports", *CORE_CHECKS)
    vendors = ("v2", "v3")
    if full:
        modules += ("prepare_public", "agents_cpu", *FULL_CHECKS)
        vendors += ("native", "retailbench")
    for name in modules:
        shutil.copy2(ROOT / (name + ".py"), work)
    for name in vendors:
        destination = work / "vendor" / name
        destination.mkdir(parents=True)
        for source in (ROOT / "vendor" / name).glob("*.py"):
            shutil.copy2(source, destination)
    (work / "freeze").mkdir()
    shutil.copy2(ROOT / "freeze/Benchmark_v4_Preregistration.json", work / "freeze")

    hashes = json.loads((HISTORY / "preservation/evidence_sha256.json").read_bytes())
    copy_verified(HISTORY / WITNESSES, target / "history" / WITNESSES, hashes[WITNESSES.name])
    if full:
        # Seed a fresh replay only with the published inputs, even after a download in the checkout.
        prefix = ROOT.name + "/inputs/"
        for line in (ROOT.parent / "SHA256SUMS").read_text().splitlines():
            checksum, name = line.split("  ", 1)
            if name.startswith(prefix):
                copy_verified(ROOT.parent / name, work / "inputs" / name.removeprefix(prefix), checksum)
        subprocess.run([sys.executable, str(HISTORY / "analysis/verify_originals.py"),
                        "--export-to", str(target / "baseline_inputs"), *BASELINE_ARCHIVES], check=True)
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "core", "all"))
    parser.add_argument("--output", type=Path, help="New or empty directory for core or all")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Benchmark checks require Python assertions. Unset PYTHONOPTIMIZE and run without -O.")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(work, name, *arguments):
        subprocess.run([sys.executable, str(work / name), *arguments], check=True, cwd=work, env=env)

    if args.mode == "verify":
        run(ROOT, "verify_results.py")
        return
    if args.output is None:
        parser.error("--output is required for a replay")
    work = setup(args.output, full=args.mode == "all")
    for split in ("development", "selection", "test_familiar_policy", "test_held_out_mechanisms"):
        run(work, "evidence_run.py", split)
    evidence = work / "results/evidence"
    with TemporaryDirectory(dir=work / "results") as temp:
        reports = Path(temp)
        run(work, "compare_exports.py", evidence, work / "freeze/selection_lock.json", reports)
        for name in ("paired_comparisons.csv", "slices.csv"):
            (reports / name).replace(evidence / name)
    for name in CORE_CHECKS:
        run(work, name + ".py")
    if args.mode == "core":
        return

    run(work, "prepare_public.py")
    node = work.parent / "benchmark_v4_runtime/node"
    node.mkdir(parents=True, exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        shutil.copy2(work / "inputs/node" / name, node / name)
    subprocess.run(["npm", "ci", "--prefix", str(node), "--ignore-scripts", "--no-fund", "--no-audit"],
                   check=True, env=env)
    for split in ("development", "locked"):
        run(work, "agents_cpu.py", split)
    for name in FULL_CHECKS:
        run(work, name + ".py")


if __name__ == "__main__":
    main()
