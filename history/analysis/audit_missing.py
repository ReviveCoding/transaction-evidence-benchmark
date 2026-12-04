"""Recompute the frozen 2,000-order masking study and diagnose the remaining deferrals."""
import csv
import itertools
import json
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

from verify_originals import open_original


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence"
FIELDS = ("target", "operation", "value", "version", "receipt", "consent")


@contextmanager
def original_modules():
    files = {
        "Benchmark_v2_Experiment_Results.zip": ("benchmark_v2", ["scenarios.py", "evidence.py", "reference.py"]),
        "Benchmark_v3_Reproducibility.zip": ("benchmark_v3", ["common.py", "order_grader.py", "missing_followup.py"]),
    }
    with tempfile.TemporaryDirectory() as directory:
        for archive_name, (folder, names) in files.items():
            path = Path(directory) / folder
            path.mkdir()
            with open_original(archive_name) as source, ZipFile(source) as archive:
                for name in names:
                    (path / name).write_bytes(archive.read(folder + "/" + name))
            sys.path.insert(0, str(path))
        from scenarios import make_root
        from evidence import project
        from order_grader import all_masks
        from missing_followup import proof
        yield make_root, project, all_masks, proof


def csv_file(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(base, sources, all_masks, proof):
    legacy = all_masks(base, sources, "original", False)
    strict = all_masks(base, sources, "scoped", True)
    current = tuple("fail" if verdict == "defer" and proof(base, sources, mask) else verdict
                    for mask, verdict in enumerate(strict))
    return legacy, strict, current


def main():
    OUT.mkdir(exist_ok=True)
    stages = Counter()
    slices = defaultdict(Counter)
    distinct_roots = defaultdict(set)
    pools = Counter()
    restoration = defaultdict(Counter)
    restoration_minimum = Counter()
    pair_counts = Counter()
    subsets = [sum(1 << i for i in choice) for size in range(1, 3)
               for choice in itertools.combinations(range(6), size)]
    with original_modules() as (make_root, project, all_masks, proof):
        for i in range(2000):
            meta, trajectories = make_root("test", 31000000 + i)
            public = [project(t) for t in trajectories[:2]]
            classifications = [classify(*view, all_masks, proof) for view in public]
            base_matches = public[0][0] == public[1][0]
            different_sources = sum(1 << s for s in range(6) if public[0][1][s] != public[1][1][s])
            for mask in range(64):
                pair_matches = base_matches and (different_sources & ~mask) == 0
                if pair_matches:
                    pair_counts["identical_opposite_pairs"] += 1
                    assert all(c[2][mask] == "defer" for c in classifications)
                for k, (legacy, strict, current) in enumerate(classifications):
                    gold = ("pass", "fail")[k]
                    for stage, vector in (("legacy",legacy),("strict",strict),("current",current)):
                        stages[(stage, gold, vector[mask])] += 1
                    original_defer = legacy[mask] == "fail" and strict[mask] == "defer"
                    recovered = original_defer and current[mask] == "fail"
                    residual = original_defer and current[mask] == "defer"
                    if original_defer:
                        assert k == 1
                        for dimension, value in (("flaw",meta["flaw"]),("policy",meta["policy"]),
                                                 ("outcome",meta["outcome"]),("operation",meta["operation"]),
                                                 ("missing_count",str(mask.bit_count())),("mask",str(mask))):
                            tag = (dimension, value)
                            slices[tag].update(eligible=1, recovered=int(recovered), residual=int(residual))
                            if residual:
                                distinct_roots[tag].add(meta["root"])
                    if current[mask] != "defer":
                        continue
                    groups = ["all_current_defer"]
                    if residual:
                        groups.append("residual_from_legacy_fail")
                    for group in groups:
                        pools[group] += 1
                        if pair_matches:
                            pair_counts[group] += 1
                        for subset in subsets:
                            remaining = mask & ~subset
                            stat = restoration[(group,subset)]
                            if remaining != mask:
                                stat["affected"] += 1
                                stat["additional_available_sources"] += (mask & subset).bit_count()
                            result = current[remaining]
                            if result != "defer":
                                assert result == gold
                                stat[result] += 1
                        if group == "residual_from_legacy_fail":
                            distances = [(mask ^ submask).bit_count() for submask in range(64)
                                         if submask & mask == submask and current[submask] == gold]
                            restoration_minimum[min(distances)] += 1
    csv_file("mask_verdicts.csv", [
        dict(stage=stage, truth=gold, verdict=verdict, n=stages[stage,gold,verdict])
        for stage in ("legacy","strict","current") for gold in ("pass","fail")
        for verdict in ("pass","fail","defer")])
    csv_file("consent_deferral_slices.csv", [
        dict(dimension=d, value=v, **slices[d,v], residual_roots=len(distinct_roots[d,v]))
        for d,v in sorted(slices)])
    csv_file("source_restoration.csv", [
        dict(population=group, sources="+".join(name for j,name in enumerate(FIELDS) if subset & (1 << j)),
             pool=pools[group], affected=stat["affected"], additional_available_sources=stat["additional_available_sources"],
             resolved_pass=stat["pass"], resolved_fail=stat["fail"])
        for (group,subset),stat in sorted(restoration.items())])
    result = dict(roots=2000, histories=4000, masks=64, conditions=256000,
                  pools=dict(pools), explicit_opposite_witness=dict(pair_counts),
                  minimum_additional_sources_per_residual_condition=dict(sorted(restoration_minimum.items())))
    snapshot = ROOT / "originals/Benchmark_v3_Reproducibility.zip"
    with ZipFile(snapshot) as archive:
        archived = json.loads(archive.read("benchmark_v3/results/missing_followup.json"))["fresh_2k"]
    groups = [v for (d,_),v in slices.items() if d == "flaw"]
    assert sum(v["eligible"] for v in groups) == archived["strict_defer_from_legacy_fail"]
    assert sum(v["recovered"] for v in groups) == archived["additional_definite_fail"]
    assert pools["residual_from_legacy_fail"] == archived["residual_defer_from_legacy_fail"]
    assert stages["current","pass","fail"] == archived["false_reject_positive"] == 0
    assert stages["current","fail","pass"] == archived["false_accept_negative"] == 0
    assert sum(s for (method,_,_),s in stages.items() if method == "current") == 256000
    (OUT / "mask_audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
