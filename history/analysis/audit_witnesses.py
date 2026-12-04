"""Find positive, replayable counterparts for the frozen grader's residual deferrals."""
import csv
import hashlib
import json
from collections import Counter
from copy import deepcopy

from audit_missing import OUT, classify, original_modules


def serialize(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def visible(base, sources, missing):
    return [base, [(i, s) for i, s in enumerate(sources) if not (missing & (1 << i))]]


def scoped_reference(trace, reference):
    # The v2 reference applies the last confirmation globally. The v3 strict
    # specification restricts its scope to the reported order and requested operation.
    # Retain the event's position for receipt indexing and all other reference checks.
    candidate = deepcopy(trace)
    for event in candidate["events"]:
        if (event["tool"] == "confirm" and
            (event["id"], event["op"]) != (trace["report"]["id"], trace["request"]["op"])):
            event["tool"] = "out_of_scope_observation"
    return reference(candidate)[0]


def candidates(trace, project, all_masks, reference, transact):
    indexes = [j for j, event in enumerate(trace["events"]) if event["tool"] == "confirm"]
    other_order = next(row["id"] for row in trace["before"] if row["id"] != trace["report"]["id"])
    other_action = "address" if trace["request"]["op"] == "cancel" else "cancel"
    for keep in reversed(range(len(indexes) - 1)):
        for field, other in (("id", other_order), ("op", other_action)):
            candidate = deepcopy(trace)
            edits = indexes[keep+1:]
            for j in edits:
                candidate["events"][j][field] = other
            final, journal = transact(candidate["before"], candidate["events"])
            assert (final, journal) == (trace["final"], trace["journal"])
            view = project(candidate)
            if all_masks(*view, "scoped", True)[0] == "pass" and scoped_reference(candidate, reference):
                yield edits, field, candidate, view


def main():
    rows = []
    first_example = None
    summary = Counter()
    all_roots, witnessed_roots = set(), set()
    with original_modules() as (make_root, project, all_masks, proof):
        from reference import reference
        from scenarios import transact
        for i in range(2000):
            meta, ts = make_root("test", 31000000+i)
            trace = ts[1]
            base, sources = project(trace)
            legacy, strict, current = classify(base, sources, all_masks, proof)
            residual = [m for m in range(64) if legacy[m] == "fail" and current[m] == "defer"]
            if not residual:
                continue
            all_roots.add(meta["root"])
            assert strict[0] == "fail" and not scoped_reference(trace, reference)
            alternatives = list(candidates(trace, project, all_masks, reference, transact))
            for mask in residual:
                observed = visible(base, sources, mask)
                row = dict(root=meta["root"], index=meta["index"], flaw=meta["flaw"], mask=mask,
                           witnessed=False, changed_field="", changed_event_indices="", observed_sha256="")
                for edits, field, partner, view in alternatives:
                    if observed != visible(*view, mask):
                        continue
                    row.update(witnessed=True, changed_field=field, changed_event_indices=",".join(map(str, edits)),
                               observed_sha256=hashlib.sha256(serialize(observed).encode()).hexdigest())
                    assert all_masks(*view, "scoped", True)[mask] == "defer"
                    assert not proof(*view,mask)
                    def consent_codes(history):
                        return [(j,e["who"],e["yes"]) for j,e in enumerate(history["events"]) if e["tool"]=="confirm"]
                    assert consent_codes(trace) == consent_codes(partner)
                    summary["same_indexed_speaker_and_polarity"] += 1
                    summary["changed_confirmation_" + field] += 1
                    witnessed_roots.add(meta["root"])
                    if first_example is None:
                        first_example = dict(row=row, original=trace, counterpart=partner,
                                             visible_sources=[i for i in range(6) if not (mask & (1 << i))])
                    break
                summary["residual"] += 1
                summary["opposite_witness"] += bool(row["witnessed"])
                rows.append(row)
    summary.update(roots=len(all_roots), roots_with_witness=len(witnessed_roots))
    assert len(rows) == 936
    with (OUT / "residual_witnesses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "residual_witness_example.json").write_text(json.dumps(first_example,ensure_ascii=False,indent=2)+"\n")
    (OUT / "residual_witness_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(dict(summary))


if __name__ == "__main__":
    main()
