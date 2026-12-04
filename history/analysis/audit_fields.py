"""Ablate consent fields and measure lossless transport when event positions are reconstructable."""
import json
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np
from audit_missing import OUT, ROOT, csv_file, original_modules


def main():
    variant_rows = defaultdict(lambda: defaultdict(Counter))
    size_totals = Counter()
    roots_by_policy = Counter()
    root_costs = []
    calls = reads = charged_histories = comparisons = 0
    selectors = set()
    with original_modules() as (make_root, project, all_masks, proof):
        from common import digest, packed
        from order_grader import GROUP, charged, encode
        from evidence import needs
        for i in range(4000):
            meta, ts = make_root("test", 23000000 + i)
            selector = ts[0]["request"]["selector"]
            assert selector not in selectors
            selectors.add(selector)
            roots_by_policy[meta["policy"]] += 1
            old_new = [0, 0]
            for slot, trace in enumerate(ts[:2]):
                base, sources = project(trace)
                gold = 1 - slot
                common = digest([base, *sources[:5]])
                flags = [(x["index"], x["who"] == "customer", x["yes"]) for x in sources[5]]
                positions = [j for j,t in enumerate(base["sequence"]) if t == "confirm"]
                assert positions == [j for j,_,_ in flags]
                codes = [2*int(who) + int(yes) for _,who,yes in flags]
                variants = {
                    "none": [], "positions": positions, "indexed_customer": [[j,w] for j,w,_ in flags],
                    "indexed_polarity": [[j,p] for j,_,p in flags], "indexed_joint": list(zip(positions,codes)),
                    "ordered_joint": codes, "unordered_joint": sorted(codes), "last_joint": codes[-1:],
                }
                for name, data in variants.items():
                    key = (common,packed(data))
                    variant_rows[(name,"all")][key][gold] += 1
                    variant_rows[(name,meta["policy"])][key][gold] += 1
                    size_totals[name] += len(packed(data).encode())
                original = encode(sources[5],"scoped")
                compact = [row[1:] for row in original]
                decoded = [[pos,*row] for pos,row in zip(positions,compact,strict=True)]
                assert decoded == original
                comparisons += 1
                verdict,n_calls,n_reads,nbytes = charged(base,sources,"scoped",GROUP,True)
                assert verdict == ("pass" if gold else "fail")
                reads += n_reads
                calls += n_calls
                req = needs(base)
                # Source 5 is first and individually requested in this frozen policy.
                sent = req >= 0 and bool(req & 32)
                charged_histories += int(sent)
                discount = len(packed(original).encode()) - len(packed(compact).encode()) if sent else 0
                old_new[0] += nbytes
                old_new[1] += nbytes - discount
            root_costs.append(old_new)
    with ZipFile(ROOT / "originals/Benchmark_v3_Reproducibility.zip") as archive:
        original = json.loads(archive.read("benchmark_v3/results/order_summary.json"))
    rows = []
    for (name,policy), groups in variant_rows.items():
        n = 8000 if policy == "all" else 2*roots_by_policy[policy]
        bound = sum(min(c[0],c[1]) for c in groups.values())
        rows.append(dict(variant=name,policy=policy,n=n,minimum_binary_errors=bound,
                         error_floor=bound/n,mean_sidecar_bytes=size_totals[name]/8000 if policy == "all" else ""))
    byname = {r["variant"]:r["minimum_binary_errors"] for r in rows if r["policy"] == "all"}
    assert [byname[n] for n in ("none","indexed_customer","indexed_polarity","indexed_joint")] == original["counts"]["fresh"]["forced_conflicts"]
    assert byname["positions"] == byname["none"] and byname["ordered_joint"] == byname["indexed_joint"]
    costs = np.array(root_costs)
    total = costs.sum(axis=0)
    reference = original["cost"]["fresh"]["means"]
    assert total[0]/8000 == reference["fixed_compact_bytes"]
    assert calls/8000 == reference["fixed_compact_calls"] and reads/8000 == reference["fixed_compact_reads"]
    rng = np.random.default_rng(15223)
    savings = []
    for _ in range(50):
        sums = costs[rng.integers(0,4000,size=(100,4000))].sum(axis=1)
        savings.extend((1-sums[:,1]/sums[:,0]).tolist())
    payload = dict(histories=comparisons, distinct_roots=len(selectors), addressed_consent_reads=charged_histories,
                   exact_decodes=comparisons, full_response_bytes_before=total[0]/8000,
                   full_response_bytes_after=total[1]/8000, additional_reduction=1-total[1]/total[0],
                   additional_reduction_ci95=np.quantile(savings,[.025,.975]).tolist(),
                   vs_individual=1-(total[1]/8000)/reference["fixed_individual_bytes"],
                   calls_per_history=calls/8000, source_reads_per_history=reads/8000)
    csv_file("field_ablations.csv",sorted(rows,key=lambda r:(r["policy"],r["variant"])))
    (OUT/"encoding_diagnostic.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(byname, payload)


if __name__ == "__main__":
    main()
