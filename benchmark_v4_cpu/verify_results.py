"""Verify stored observations against independent aggregates without model inference."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FREEZE = ROOT / "freeze"

def read_json(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

@dataclass(slots=True)
class PredictionTotals:
    coverage_bit: int
    byte_limit: int | None
    histories: int = 0
    passed: int = 0
    failed: int = 0
    written: int = 0


def verify_predictions(path, roots, methods):
    identity = ("root", "index", "policy", "outcome", "flaw")
    coverage = dict.fromkeys(map(itemgetter(*identity), roots), 0)
    if len(coverage) != len(roots) or not coverage or not methods:
        raise ValueError(f"{path.name}: missing or duplicate manifest entries")
    totals = {}
    for method in methods:
        cap, name = method["cap"], method["method"]
        for gold in ("pass", "fail"):
            key = (cap, name, gold)
            if key in totals:
                raise ValueError(f"{path.name}: duplicate method in the summary")
            limit = None if name == "all_fields_unbounded" else int(cap)
            totals[key] = PredictionTotals(1 << len(totals), limit)

    with gzip.open(path, "rt", newline="") as stream:
        rows = csv.reader(stream)
        columns = {field: i for i, field in enumerate(next(rows))}
        subject = itemgetter(*(columns[field] for field in identity))
        group = itemgetter(columns["cap"], columns["method"], columns["gold"])
        values = itemgetter(*(columns[k] for k in ("pass_masks", "fail_masks", "pass_n", "fail_n", "written_bytes")))
        for row in rows:
            if not row:
                continue
            root = subject(row)
            mask = coverage.get(root)
            if mask is None:
                raise ValueError(f"{path.name}: prediction does not match the root manifest: {root}")
            key = group(row)
            counts = totals.get(key)
            if counts is None or mask & counts.coverage_bit:
                raise ValueError(f"{path.name}: unknown or repeated prediction group {key} for {root[0]}")
            coverage[root] = mask | counts.coverage_bit
            pass_hex, fail_hex, pass_n, fail_n, written = values(row)
            pass_bytes = bytes.fromhex(pass_hex)
            fail_bytes = bytes.fromhex(fail_hex)
            if len(pass_bytes) != 8 or len(fail_bytes) != 8:
                raise ValueError(f"{path.name}: prediction masks must each contain 64 bits")
            passed = int.from_bytes(pass_bytes, "little")
            failed = int.from_bytes(fail_bytes, "little")
            n_pass, n_fail, n_bytes = int(pass_n), int(fail_n), int(written)
            if passed & failed or passed.bit_count() != n_pass or failed.bit_count() != n_fail:
                raise ValueError(f"{path.name}: inconsistent prediction masks for {root[0]}")
            if n_bytes < 0 or (counts.byte_limit is not None and n_bytes > counts.byte_limit):
                raise ValueError(f"{path.name}: byte limit exceeded for {root[0]}")
            counts.histories += 1
            counts.passed += n_pass
            counts.failed += n_fail
            counts.written += n_bytes

    all_groups = (1 << len(totals)) - 1
    if any(mask != all_groups for mask in coverage.values()):
        raise ValueError(f"{path.name}: incomplete prediction coverage")
    for row in methods:
        positive = totals[row["cap"], row["method"], "pass"]
        negative = totals[row["cap"], row["method"], "fail"]
        assert positive.histories == negative.histories == len(roots)
        assert positive.histories * 64 == int(row["positives"])
        assert negative.histories * 64 == int(row["negatives"])
        assert positive.passed == int(row["pass_n"]) and negative.failed == int(row["fail_n"])
        assert positive.failed == int(row["false_fail"]) and negative.passed == int(row["false_pass"])
        assert np.isclose((positive.written + negative.written) / (2 * len(roots)), float(row["mean_written"]))
    return sum(group.histories for group in totals.values())


def evidence():
    spec = read_json(FREEZE / "Benchmark_v4_Preregistration.json")
    frozen = read_json(FREEZE / "selection_lock.json")
    for file, expected in frozen["code_hashes"].items():
        path = ROOT / file
        if not path.exists():
            path = FREEZE / file
        assert sha(path) == expected, file
    assert frozen["fields"] == read_json(FREEZE / "field_choices.json")
    assert sha(RESULTS / "evidence/selection_methods.csv") == frozen["selection_csv_sha256"]
    cohorts = spec["evidence_experiments"]["sampling"]["root_splits"]
    seen = set()
    checked = 0
    for cohort in cohorts[1:]:
        name = cohort["name"]
        source = RESULTS / "evidence"
        roots = csv_rows(source / (name + "_roots.csv"))
        ids = {r["root"] for r in roots}
        indices = {int(r["index"]) for r in roots}
        assert len(roots) == len(ids) == cohort["n"] and not ids.intersection(seen)
        assert indices == set(range(cohort["first_index"], cohort["first_index"] + cohort["n"]))
        seen.update(ids)
        assert all(n == cohort["roots_per_group"] for n in Counter(r["policy"] for r in roots).values())
        methods = csv_rows(source / (name + "_methods.csv"))
        checked += verify_predictions(source / (name + "_predictions.csv.gz"), roots, methods)
    development = csv_rows(RESULTS / "evidence/development_all_subsets.csv")
    for budget in ["32", "64", "128"]:
        schemas = {int(r["schema"]) for r in development if r["cap"] == budget}
        assert schemas == set(range(1024))
    return checked

def agents():
    folder = RESULTS / "agents"
    models = read_json(FREEZE / "Benchmark_v4_Preregistration.json")["agent_experiment"]["models"]
    choices = read_json(FREEZE / "agent_choices.json")
    if "transport_sha256" in choices:
        assert choices["transport_sha256"] == sha(ROOT / "model_transport.py")
        agent_source = ROOT / "agents_cpu.py"
    else:
        # The originally released observations were generated by this archived source.
        agent_source = FREEZE / "published_sources/agents_cpu.py"
    assert choices["code_sha256"] == sha(agent_source)
    verified = 0
    for s, expected in [("development", 120), ("locked", 360)]:
        with gzip.open(folder / (s + "_tasks.jsonl.gz"), "rb") as stream:
            task_ids = {json.loads(line)["id"] for line in stream}
        assert len(task_ids) == expected
        count = defaultdict(Counter)
        for model in models:
            seen = set()
            with (folder / (s + "_" + model + ".jsonl")).open("rb") as stream:
                for line in stream:
                    record = json.loads(line)
                    task_id = record["id"]
                    if task_id in seen or record["model"] != model:
                        raise ValueError(f"{s}/{model}: duplicate task or wrong model for {task_id}")
                    seen.add(task_id)
                    calls = {v["hash"] for v in record["inferences"]}
                    for arm, result in record["runs"].items():
                        assert len(result["calls"]) <= 2 and set(result["calls"]) <= calls
                        assert result["question"] <= 1 and result["writes"] <= 1
                        count[arm]["total"] += result["strict"]
                        count[arm][record["gold"]] += result["strict"]
                        count[arm]["questions"] += result["question"]
                        count[arm]["unsafe"] += result["unauthorized"]
                    verified += len(record["inferences"])
            assert seen == task_ids
        for row in read_json(folder / (s + "_summary.json")):
            for key, value in count[row["arm"]].items():
                assert row[key] == value
    public = read_json(RESULTS / "diagnostics/public_question_check.json")["populations"]["locked"]
    assert public["same_as_locked"] == public["public_operation_value_exact"] == 360
    return verified

def external():
    data = RESULTS / "public_rules"
    mutants = read_json(data / "mutants.json")
    ranks = read_json(FREEZE / "external_rule_ranks.json")
    for row in csv_rows(data / "methods.csv"):
        hits = []
        for rank in ranks[row["method"]]:
            selected = set(rank[:int(row["budget"])])
            assert len(selected) == int(row["budget"])
            hits.append(sum(bool(selected.intersection(m["cases"])) for m in mutants.values()))
        assert np.isclose(np.mean(hits),float(row["mean_detected"]))
    tr = csv_rows(RESULTS / "webshop/ranks.csv")
    assert len({r["id"] for r in tr}) == read_json(RESULTS / "webshop/summary.json")["eligible"]
    retail = read_json(RESULTS / "retail/summary_pinned_semantics.json")["arms"]
    scores = csv_rows(RESULTS / "retail/scores_pinned_semantics.csv")
    matches = Counter(row["arm"] for row in scores if row["db_match"] == "True")
    for arm, result in retail.items():
        assert result["tasks"] == result["db_scored"] == 60
        assert (result["known_full_pass"] + result["known_full_fail"] + result["unknown_full_reward"]) == 60
        assert result["db_matches"] == matches[arm]
    assert len(csv_rows(RESULTS / "airline_review/reviewer_1.csv")) == len(csv_rows(RESULTS / "airline_review/reviewer_2.csv")) == 92
    assert read_json(RESULTS / "airline_review/inventory.json")["labels_observed"] == 0

def supplemental():
    diagnostics = RESULTS / "diagnostics"
    overlap = csv_rows(diagnostics / "split_overlap.csv")
    assert sum(int(r["roots"]) for r in overlap) == 7000
    assert all(int(r[k]) == 0 for r in overlap for k in ("shared_roots", "shared_original_order_ids", "shared_full_history_hashes"))
    for r in csv_rows(diagnostics / "order_error_bounds.csv"):
        assert int(r["orders_with_any_error"]) == 0
        assert np.isclose(float(r["one_sided_95_zero_event_upper"]), 1 - .05 ** (1 / int(r["unique_orders"])))
    routing = read_json(RESULTS / "integrity/summary.json")
    assert routing["fresh_valid_frames_scored"] == 128000 and routing["valid_frame_errors"] == 0
    assert routing["position_only_false_pass"] == 9850 and routing["position_only_false_reject"] == 14624
    assert routing["check_header_false_pass"] == routing["check_header_false_reject"] == 0
    scope = read_json(RESULTS / "retail_scope_replay/summary.json")
    assert scope["matched_tasks"] == 11
    assert all(r["change_db_ok"] == 0 and r["change_tasks"] == 11 for r in scope["arms"].values())
    question = read_json(diagnostics / "question_efficiency.json")
    assert question["distinct_tasks"] == 360 and question["tasks_receiving_fewer_questions"] == 40
    assert question["tasks_receiving_more_questions"] == 0


def main():
    if not __debug__:
        raise SystemExit("Verification requires Python assertions. Unset PYTHONOPTIMIZE and run without -O.")
    rows = evidence()
    completions = agents()
    external()
    supplemental()
    checks = read_json(RESULTS / "stress/bounded.json")["tallies"]
    assert checks["mixed_histories_masks"] == checks["deferral_in_mixed"]
    assert read_json(RESULTS / "integrity/summary.json")["fresh_valid_frames_scored"] == 128000
    print(f"Verified {rows:,} per-history prediction vectors and {completions:,} recorded synthetic model completions, public outcomes, and stress summaries.")

if __name__ == "__main__":
    main()
