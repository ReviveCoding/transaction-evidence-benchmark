"""Isolate the value of retaining the per-confirmation order and operation on an independent channel."""
import csv
import json
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
from audit_missing import OUT, csv_file, original_modules


VARIANTS = {"current": 0, "order": 1, "operation": 2, "order_operation": 3}


def store_scope(base, events, variant):
    positions = [j for j, kind in enumerate(base["sequence"]) if kind == "confirm"]
    records = [[event[field] for flag,field in ((1,"id"),(2,"op")) if flag & variant]
               for event in events if event["tool"] == "confirm"]
    return positions, records


def proof_view(sources, mask, variant, stored):
    positions, records = stored
    projected = sources.copy()
    if variant & mask & 1:
        projected[0] = {"events":[[j,r[0],None] for j,r in zip(positions,records,strict=True)]}
    if variant & mask & 2:
        projected[1] = [[j,r[-1]] for j,r in zip(positions,records,strict=True)]
    return projected, mask & ~variant


def final_decision(base,sources,mask,strict,current,variant,stored,proof):
    if current != "defer" or not (mask & 32 and mask & variant):
        return current
    assert strict == "defer"
    projected, mask_for_proof = proof_view(sources,mask,variant,stored)
    public = [None if mask_for_proof & (1 << j) else value for j,value in enumerate(projected)]
    return "fail" if proof(base,public,mask_for_proof) else "defer"


def main():
    witnesses=defaultdict(list)
    with (OUT/"residual_witnesses.csv").open() as f:
        for row in csv.DictReader(f):
            if row["witnessed"] == "True":
                witnesses[int(row["index"])].append(row)
    output=[]
    counters=Counter()
    seen_roots=set()
    with original_modules() as (make_root,project,all_masks,proof):
        from common import packed
        from reference import reference
        for cohort,start in (("discovery",31000000),("fresh_same_generator",47000000)):
            counts=defaultdict(Counter)
            root_gains=defaultdict(list)
            for i in range(2000):
                meta,ts=make_root("test",start+i)
                assert meta["root"] not in seen_roots
                seen_roots.add(meta["root"])
                root_counts=Counter()
                for k,trace in enumerate(ts[:2]):
                    b,s=project(trace)
                    strict=all_masks(b,s,"scoped",True)
                    assert reference(trace)[0] == (k==0)
                    assert strict[0] == ("pass" if k==0 else "fail")
                    legacy=all_masks(b,s,"original",False)
                    current=tuple("fail" if v=="defer" and proof(b,s,m) else v for m,v in enumerate(strict))
                    for name,variant in VARIANTS.items():
                        stored=store_scope(b,trace["events"],variant)
                        c=counts[name]
                        c["written_bytes"]+=len(packed(stored[1]).encode()) if variant else 0
                        for m,old in enumerate(current):
                            new=final_decision(b,s,m,strict[m],old,variant,stored,proof)
                            changed=old!=new
                            assert not changed or (old,new)==("defer","fail")
                            originally_residual=legacy[m]=="fail" and old=="defer"
                            c.update(conditions=1,defer=new=="defer",new_definite_fail=changed,
                                     false_reject=k==0 and new=="fail",false_accept=k==1 and new=="pass",
                                     old_residual=originally_residual,old_residual_recovered=originally_residual and changed)
                            root_counts[name]+=changed
                for name in VARIANTS:
                    root_gains[name].append(root_counts[name])
                for row in witnesses.get(start+i, []):
                    partner=deepcopy(ts[1])
                    field=row["changed_field"]
                    value=(next(x["id"] for x in partner["before"] if x["id"]!=partner["report"]["id"])
                           if field=="id" else ("address" if partner["request"]["op"]=="cancel" else "cancel"))
                    for j in map(int,row["changed_event_indices"].split(",")):
                        partner["events"][j][field]=value
                    b,s=project(partner)
                    m=int(row["mask"])
                    assert all_masks(b,s,"scoped",True)[0]=="pass"
                    for name,variant in VARIANTS.items():
                        stored=store_scope(b,partner["events"],variant)
                        decision=final_decision(b,s,m,"defer","defer",variant,stored,proof)
                        counters[name+"_positive_witnesses"]+=1
                        counters[name+"_false_reject_witnesses"]+=int(decision=="fail")
            for name,c in counts.items():
                values=np.array(root_gains[name])
                rng=np.random.default_rng(18160)
                draws=[]
                for _ in range(50):
                    draws.extend((values[rng.integers(0,2000,size=(100,2000))].mean(axis=1)/128).tolist())
                lo,hi=np.quantile(draws,[.025,.975])
                assert c["conditions"]==256000
                output.append(dict(cohort=cohort,method=name,**c,bytes_per_history=c["written_bytes"]/4000,
                                   coverage_gain=c["new_definite_fail"]/256000,gain_ci95_lo=lo,gain_ci95_hi=hi))
    csv_file("scope_record_results.csv",output)
    assert counters["order_operation_positive_witnesses"] == 936
    (OUT/"scope_record_witness_checks.json").write_text(json.dumps(counters,indent=2,sort_keys=True)+"\n")
    print([(r["cohort"],r["method"],r["new_definite_fail"],r["old_residual_recovered"],r["false_reject"],r["false_accept"]) for r in output])


if __name__=="__main__":
    main()
