"""Summarize split overlap, order-level error bounds and selection-only paired dispersion."""
import numpy as np

from evidence_run import RESULT, roots, write_rows
from prediction_io import read_predictions
from traces import HERE, digest, make

DEST = HERE / "results" / "diagnostics"
SPLITS = ("development", "selection", "test_familiar_policy", "test_held_out_mechanisms")
METHODS = ("fixed_field_copy", "manual_transaction_bound_record", "exact_positive_coverage_only", "objectively_selected_schema")


def overlap():
    seen_roots, seen_orders, seen_histories, seen_templates = set(), set(), set(), set()
    rows = []
    for split in SPLITS:
        root_ids, order_ids, histories, templates = set(), set(), set(), []
        for index, _, policy in roots(split):
            meta, pair = make(split, index, policy)
            root_ids.add(meta["root"])
            order_ids.update(r["id"] for r in pair[0]["before"])
            for trace in pair:
                histories.add(digest(trace))
                templates.append((policy, trace["request"]["op"], tuple(e["tool"] for e in trace["events"])))
        row = dict(split=split, roots=len(root_ids), original_order_ids=len(order_ids),
                   full_history_hashes=len(histories), shared_roots=len(root_ids & seen_roots),
                   shared_original_order_ids=len(order_ids & seen_orders),
                   shared_full_history_hashes=len(histories & seen_histories),
                   histories_with_previously_seen_template=sum(t in seen_templates for t in templates),
                   all_histories=len(templates), distinct_templates=len(set(templates)))
        rows.append(row)
        assert row["shared_roots"] == row["shared_original_order_ids"] == row["shared_full_history_hashes"] == 0
        seen_roots.update(root_ids)
        seen_orders.update(order_ids)
        seen_histories.update(histories)
        seen_templates.update(templates)
    write_rows(DEST / "split_overlap.csv", rows)


def order_risk():
    out = []
    for split in SPLITS[2:]:
        select = read_predictions(
            RESULT / f"{split}_predictions.csv.gz",
            columns=("cap", "method", "root", "policy", "gold", "pass_n", "fail_n"),
            methods=METHODS,
            cap=64,
        )
        select["error"] = ((select.gold == "pass") & (select.fail_n > 0)) | ((select.gold == "fail") & (select.pass_n > 0))
        for method, rows in select.groupby("method"):
            for group, subset in [("all", rows), *list(rows.groupby("policy"))]:
                err = subset.groupby("root").error.any()
                n, k = len(err), int(err.sum())
                assert k == 0
                out.append(dict(split=split, method=method, group=group, unique_orders=n,
                                orders_with_any_error=k, one_sided_95_zero_event_upper=1-.05**(1/n)))
    write_rows(DEST / "order_error_bounds.csv", out)


def selection_precision():
    comparisons = (("structure", "manual_transaction_bound_record", "fixed_field_copy"),
                   ("field_selection", "objectively_selected_schema", "exact_positive_coverage_only"))
    data = read_predictions(
        RESULT / "selection_predictions.csv.gz",
        columns=("cap", "method", "root", "policy", "gold", "pass_n", "fail_n"),
        methods={method for _, candidate, reference in comparisons for method in (candidate, reference)},
        cap=64,
    )
    out = []
    for comparison, candidate, reference in comparisons:
        select = data[data.method.isin((candidate, reference))]
        for gold, field in (("pass", "pass_n"), ("fail", "fail_n")):
            paired = select[select.gold == gold].pivot(index=["root","policy"],columns="method",values=field)
            delta = ((paired[candidate] - paired[reference]) / 64).rename("delta")
            standard_errors = []
            for policy, group in delta.groupby(level="policy"):
                sd = float(group.std(ddof=1))
                standard_errors.append(sd**2 / 500)
                out.append(dict(comparison=comparison,gold=gold,policy=policy,selection_orders=len(group),
                                paired_mean_pp=float(100*group.mean()),paired_sd_pp=100*sd,
                                nominal_test_se_pp=100*sd/np.sqrt(500)))
            out.append(dict(comparison=comparison,gold=gold,policy="all_four_equal_strata",
                            selection_orders=len(delta),paired_mean_pp=float(100*delta.mean()),
                            paired_sd_pp=float(100*delta.std(ddof=1)),
                            nominal_test_se_pp=100*np.sqrt(sum(standard_errors))/4))
    write_rows(DEST / "selection_precision.csv", out)


if __name__ == "__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    overlap()
    order_risk()
    selection_precision()
