"""Recompute paired comparisons and subgroup rates from exported v4 predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prediction_io import read_predictions
from verify_results import RESULTS, csv_rows, verify_predictions


CAPS = (32, 64, 128)
DIMENSIONS = ("policy", "outcome", "flaw")
COLUMNS = ("root", "gold", *DIMENSIONS, "cap", "method", "pass_n", "fail_n", "pass_masks", "fail_masks")
CASES = {
    "test_familiar_policy": (
        ("structure_familiar", "structure", "manual_transaction_bound_record"),
        ("field_selection_familiar", "algorithm", "objectively_selected_schema"),
    ),
    "test_held_out_mechanisms": (
        ("field_selection_transfer", "algorithm", "objectively_selected_schema"),
    ),
}


def matched_rows(candidate, reference):
    """Return pass/fail histories in the same root order for a paired bootstrap."""
    identity = ["root", "gold", *DIMENSIONS]
    if candidate.empty or not candidate[identity].reset_index(drop=True).equals(
        reference[identity].reset_index(drop=True)
    ):
        raise ValueError("Candidate and reference histories or subgroup labels differ")
    if candidate.duplicated(["root", "gold"]).any() or candidate[identity].isna().any().any():
        raise ValueError("Each root and label must identify one complete history")
    positive = candidate.gold.eq("pass").to_numpy()
    negative = candidate.gold.eq("fail").to_numpy()
    strata = ["root", "policy"]
    if not (positive | negative).all() or not positive.any() or not np.array_equal(
        candidate.loc[positive, strata].to_numpy(), candidate.loc[negative, strata].to_numpy()
    ):
        raise ValueError("Each root needs one pass and one fail history in the same policy stratum")
    return positive, negative


def intervals(deltas, policies):
    if not np.any(deltas):
        return np.zeros((3, 2))
    strata = [np.flatnonzero(policies == policy) for policy in sorted(set(policies))]
    rng = np.random.default_rng(20261122)
    draws = np.zeros((2, 10000))
    for start in range(0, draws.shape[1], 100):
        chunk = draws[:, start:start + 100]
        for ids in strata:
            sample = rng.choice(ids, size=(100, len(ids)))
            for index, delta in enumerate(deltas):
                chunk[index] += delta[sample].sum(axis=1) / len(policies)
    return np.quantile(draws * 100, [.05 / 3, .025, .975], axis=1)


def validate_counts(frame):
    """Guard direct callers as well as the manifest-checked CSV entry point."""
    fields = ["pass_masks", "fail_masks", "pass_n", "fail_n"]
    if not set(fields).issubset(frame.columns):
        raise ValueError("Prediction masks and counts are required")
    for pass_hex, fail_hex, n_pass, n_fail in frame[fields].itertuples(index=False, name=None):
        if not all(isinstance(x, str) and len(x) == 16 for x in (pass_hex, fail_hex)):
            raise ValueError("Prediction masks must each contain 64 bits")
        passed, failed = bytes.fromhex(pass_hex), bytes.fromhex(fail_hex)
        if len(passed) != 8 or len(failed) != 8:
            raise ValueError("Prediction masks must each contain 64 bits")
        passed = int.from_bytes(passed, "little")
        failed = int.from_bytes(failed, "little")
        if (not all(type(n) is int for n in (n_pass, n_fail)) or passed & failed
                or passed.bit_count() != n_pass or failed.bit_count() != n_fail):
            raise ValueError("Counts and disjoint prediction masks must agree")


def compare_case(blocks, case, ref_key, method, references, records, slices):
    for cap in CAPS:
        ref = references[str(cap)][ref_key]
        try:
            sub, baseline = blocks[cap, method], blocks[cap, ref]
        except KeyError as error:
            raise ValueError(f"Missing prediction group for {case}/{cap}: {error}") from error
        validate_counts(sub)
        validate_counts(baseline)
        positive, negative = matched_rows(sub, baseline)
        deltas = []
        for gold, column, mask in (("pass", "pass_n", positive), ("fail", "fail_n", negative)):
            candidate = sub.loc[mask]
            left = candidate[column].to_numpy()
            right = baseline.loc[mask, column].to_numpy()
            difference = (left - right) / 64
            deltas.append(difference)
            for key in DIMENSIONS:
                labels = candidate[key].to_numpy()
                for label in sorted(set(labels)):
                    group = labels == label
                    slices.append(dict(case=case, cap=cap, gold=gold, dimension=key, level=label,
                                       roots=int(group.sum()), candidate=float(left[group].mean() / 64),
                                       reference=float(right[group].mean() / 64),
                                       delta_pp=100 * float(difference[group].mean())))
        lo, low95, high95 = intervals(deltas, sub.loc[positive, "policy"].to_numpy())
        fp = int(sub.loc[negative, "pass_n"].sum())
        fn = int(sub.loc[positive, "fail_n"].sum())
        records.append(dict(case=case, cap=cap, method=method, reference=ref,
                            positive_delta_pp=100 * np.mean(deltas[0]), negative_delta_pp=100 * np.mean(deltas[1]),
                            positive_adjusted_lower_pp=lo[0], negative_adjusted_lower_pp=lo[1],
                            positive_ci95_low=low95[0], positive_ci95_high=high95[0],
                            negative_ci95_low=low95[1], negative_ci95_high=high95[1], false_pass=fp, false_fail=fn,
                            coverage_gate_pass=bool(lo[0] > 0 and lo[1] > -1 and not (fp or fn))))


def run(predictions: Path, lock: Path, output: Path) -> None:
    if output.resolve() == predictions.resolve():
        raise ValueError("Write post-hoc reports to a separate output directory")
    refs = json.loads(lock.read_bytes())["references"]
    records, slices = [], []
    for source, cases in CASES.items():
        required = {method for _, _, method in cases}
        required.update(refs[str(cap)][key] for _, key, _ in cases for cap in CAPS)
        path = predictions / f"{source}_predictions.csv.gz"
        # A paired comparison alone cannot detect an order missing from both arms.
        manifest = RESULTS / "evidence"
        verify_predictions(path, csv_rows(manifest / f"{source}_roots.csv"),
                           csv_rows(manifest / f"{source}_methods.csv"))
        frame = read_predictions(path, columns=COLUMNS, methods=required)
        frame.sort_values(["root", "gold"], inplace=True)
        blocks = {key: group for key, group in frame.groupby(["cap", "method"], sort=False)}
        for case, ref_key, method in cases:
            compare_case(blocks, case, ref_key, method, refs, records, slices)

    output.mkdir(parents=True, exist_ok=True)
    for name, result in (("paired_comparisons.csv", records), ("slices.csv", slices)):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("selection_lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.predictions, args.selection_lock, args.output)
