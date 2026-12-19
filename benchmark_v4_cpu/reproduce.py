"""Verify the stored results or replay the benchmark in an empty directory."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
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
CORE_CHECKS = ("stress", "integrity4", "sampling_audit")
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
    modules = ("evidence_run", "traces", "codec4", "prediction_io", "verify_results", "compare_exports", *CORE_CHECKS)
    vendors = ("v2", "v3")
    if full:
        modules += ("prepare_public", "agents_cpu", "model_transport", *FULL_CHECKS)
        modules = tuple(dict.fromkeys(modules))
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


def run_batch(run, commands, jobs):
    if jobs == 1:
        for command in commands:
            run(*command)
        return
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run, *command) for command in commands]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            for future in futures:
                future.cancel()


def replay_core(work, run, jobs):
    run("evidence_run.py", "development")
    run("evidence_run.py", "selection")
    # Both test cohorts read the completed selection lock and write separate exports.
    splits = ("test_familiar_policy", "test_held_out_mechanisms")
    run_batch(run, [("evidence_run.py", split) for split in splits], jobs)
    evidence = work / "results/evidence"
    with TemporaryDirectory(dir=work / "results") as temp:
        reports = Path(temp)
        checks = [(name + ".py",) for name in CORE_CHECKS]
        checks.append(("compare_exports.py", evidence, work / "freeze/selection_lock.json", reports))
        run_batch(run, checks, jobs)
        for name in ("paired_comparisons.csv", "slices.csv"):
            (reports / name).replace(evidence / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "core", "all"))
    parser.add_argument("--output", type=Path, help="New or empty directory for core or all")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    parser.add_argument("--jobs", type=int, default=min(2, available), metavar="N",
                        help="Concurrent offline CPU stages (default: up to 2). Use 1 to limit memory.")
    parser.add_argument("--reuse-inputs", type=Path, metavar="RUN",
                        help="For all, copy checksum-verified public inputs from a previous run")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Benchmark checks require Python assertions. Unset PYTHONOPTIMIZE and run without -O.")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.mode != "verify" and args.output is None:
        parser.error("--output is required for a replay")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.pop("TEB_REUSE_INPUTS", None)
    if args.reuse_inputs is not None:
        if args.mode != "all" or not args.reuse_inputs.is_dir():
            parser.error("--reuse-inputs requires mode all and an existing run directory")
        env["TEB_REUSE_INPUTS"] = str(args.reuse_inputs.resolve())
    work = ROOT if args.mode == "verify" else setup(args.output, full=args.mode == "all")

    def run(name, *arguments):
        subprocess.run([sys.executable, str(work / name), *arguments], check=True, cwd=work, env=env)

    if args.mode == "verify":
        run("verify_results.py")
        return
    replay_core(work, run, args.jobs)
    if args.mode == "core":
        return

    run("prepare_public.py")
    node = work.parent / "benchmark_v4_runtime/node"
    node.mkdir(parents=True, exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        shutil.copy2(work / "inputs/node" / name, node / name)
    subprocess.run(["npm", "ci", "--prefix", str(node), "--ignore-scripts", "--no-fund", "--no-audit"],
                   check=True, env=env)
    for split in ("development", "locked"):
        run("agents_cpu.py", split)
    for name in FULL_CHECKS:
        run(name + ".py")


if __name__ == "__main__":
    main()
