"""Paired diagnostics from archived predictions. No model fitting or new model calls."""
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from itertools import cycle
from zipfile import ZipFile

import numpy as np
from audit_missing import OUT, ROOT, csv_file
from verify_originals import open_original


def csv_rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode())))


def compressed_rows(z, name):
    return [json.loads(line) for line in gzip.decompress(z.read(name)).splitlines()]


def paired_interval(clusters):
    x = np.array(list(clusters.values()), dtype=float)
    rng = np.random.default_rng(661201)
    values = []
    for _ in range(50):
        samples = x[rng.integers(0,len(x),size=(100,len(x)))].sum(axis=1)
        values.extend((samples[:,0]/samples[:,1]).tolist())
    return np.quantile(values,[.025,.975]).tolist()


def agents(z, path):
    cells = csv_rows(z,path+"agent_cells.csv")
    guards = csv_rows(z,path+"guard_replay.csv")
    by_id = {(r["mode"],r["model"],r["task"]):r for r in cells}
    groups = defaultdict(Counter)
    clusters = defaultdict(lambda: defaultdict(lambda:[0,0]))
    for g in guards:
        mode, model, task = g["mode"], g["model"], g["task"]
        c = by_id[mode,model,task]
        pre, post = int(g["original"]), int(g["guarded"])
        before = int(c["commits"])
        unauthorized = int(g["unsupported_before"])
        assert pre == int(c["strict"]) and unauthorized == int(c["unsupported_commits"])
        for dimension, value in (("all","all"),("model",model),("expected",c["expected"]),
                                 ("selector",c["family"]),("correct_target",c["target"])):
            groups[mode,dimension,value].update(
                n=1, target_correct=int(c["target"]), before=pre, after=post, gains=post>pre,
                losses=post<pre, supported_before=before-unauthorized, supported_after=int(g["writes_after"])-int(g["unsupported_after"]),
                unsupported_before=unauthorized, unsupported_after=int(g["unsupported_after"]), blocked=int(g["blocked"]))
        clusters[mode][task][0] += post-pre
        clusters[mode][task][1] += 1
    rows = [dict(mode=m,dimension=d,slice=v,**c) for (m,d,v),c in sorted(groups.items())]
    csv_file("agent_slices.csv",rows)
    assert groups["resolved","all","all"]["after"] == 142
    return {mode: dict(**groups[mode,"all","all"], tasks=len(c), delta_ci95_by_task=paired_interval(c))
            for mode,c in clusters.items()}


def audit_selection(z,path):
    evidence = {r["test"]:set(r["hits"]) for r in compressed_rows(z,path+"external_fault_evidence.jsonl.gz")}
    ranks = {r["method"]:r["order"] for r in compressed_rows(z,path+"external_selection_orders.jsonl.gz")
             if r["rep"] == 0 and r["method"] in ("paired","mutation")}
    families = {r["id"]:r["family"] for r in csv_rows(z,path+"external_hidden_faults.csv")}
    # Exploratory 1:1 interleaving of the two existing individual-case rankings; one label per unique input.
    # A pair can be cut by the budget. The hybrid is not a complete-pair selection protocol.
    streams = [iter(ranks["mutation"]),iter(ranks["paired"])]
    mixed, seen = [], set()
    for stream in cycle(streams):
        item = next((k for k in stream if k not in seen),None)
        if item is not None:
            mixed.append(item)
            seen.add(item)
        if len(mixed) == 100:
            break
        if item is None and len(mixed)<100:
            raise ValueError("A base ranking was exhausted early")
    ranks["alternate"]=mixed
    rows, summary = [], {}
    for budget in (25,50,100):
        hits={k:set().union(*(evidence.get(i,set()) for i in v[:budget])) for k,v in ranks.items()}
        m,p=hits["mutation"],hits["paired"]
        for family in sorted(set(families.values())):
            rows.append(dict(budget=budget,family=family,**{k:sum(families[j]==family for j in s) for k,s in hits.items()}))
        summary[budget]=dict(unique={k:len(s) for k,s in hits.items()},families={k:len({families[j] for j in s}) for k,s in hits.items()},
                             both=len(m&p), mutation_only=len(m-p), paired_only=len(p-m), union_faults=len(m|p),
                             union_input_cost=len(set(ranks["mutation"][:budget])|set(ranks["paired"][:budget])))
    csv_file("external_method_by_family.csv",rows)
    assert summary[100]["unique"]["mutation"] == 67 and summary[100]["unique"]["paired"] == 64
    return summary


def dialogue(z,path):
    a=csv_rows(z,path+"sgd_flight_predictions.csv")
    routing=defaultdict(Counter)
    for r in a:
        gold, model, lex=(int(r[s]) for s in ("call","model","lexical"))
        for dimension,value in (("all","all"),("act",r["acts"])):
            c=routing[dimension,value]
            c.update(n=1,positives=gold, model_fp=model>gold, model_fn=model<gold,
                     lexical_fp=lex>gold,lexical_fn=lex<gold,agreement=lex==model,
                     agreement_fp=model==lex==1 and not gold, agreement_fn=model==lex==0 and gold,
                     positive_deferred=model!=lex and gold,negative_deferred=model!=lex and not gold)
    csv_file("sgd_agreement.csv",[dict(dimension=d,slice=s,**c) for (d,s),c in sorted(routing.items())])
    by_id=defaultdict(dict)
    for r in csv_rows(z,path+"trajerr_airline_ranks.csv"):
        by_id[r["id"]][r["method"]]=r
    groups=defaultdict(Counter)
    for methods in by_id.values():
        r=methods["policy_cues"]
        steps=int(r["n_steps"])
        scores={m:int(x["rank"])<=3 for m,x in methods.items()}
        p,l,w=(scores[k] for k in ("policy_cues","last","first_write"))
        length="1-10" if steps<=10 else "11-20" if steps<=20 else "21+"
        for dim,size in (("all","all"),("steps",length),("type",r["type"])):
            groups[dim,size].update(n=1,policy_top3=p,last_top3=l,first_write_top3=w,
                                    both_policy_last=p and l,policy_only_vs_last=p and not l,
                                    last_only_vs_policy=l and not p, all_three_miss=not any(scores.values()))
    csv_file("trajectory_slices.csv",[dict(dimension=d,slice=s,**c) for (d,s),c in sorted(groups.items())])
    assert groups["all","all"]["policy_top3"]==114 and len(by_id)==220
    return dict(sgd=dict(routing["all","all"]),trajectory=dict(groups["all","all"]))


def main():
    OUT.mkdir(exist_ok=True)
    with ZipFile(ROOT/"originals/Benchmark_v3_Reproducibility.zip") as z:
        p="benchmark_v3/results/"
        data=dict(agent=agents(z,p), external=audit_selection(z,p), dialogue=dialogue(z,p))
        raw=json.loads(z.read(p+"order_summary.json"))["cost"]["fresh"]["means"]
        calls=raw["fixed_individual_calls"]-raw["fixed_compact_calls"]
        reads=raw["fixed_compact_reads"]-raw["fixed_individual_reads"]
        data["transport_breakeven"]=dict(requests_saved=calls,extra_source_reads=reads,
                    bytes_saved=raw["fixed_individual_bytes"]-raw["fixed_compact_bytes"],
                    min_request_to_read_unit_cost_if_bytes_free=reads/calls)
    with open_original("Benchmark_v2_Experiment_Results.zip") as source, ZipFile(source) as z:
        slices=csv_rows(z,"benchmark_v2/results/slices.csv")
        paired=defaultdict(dict)
        for r in slices:
            if r["method"] in ("fixed","two"):
                paired[(r["slice"],r["value"])][r["method"]]=(int(r["n"]),float(r["cost"]))
        cost_rows=[]
        for (dim,value), pairs in sorted(paired.items()):
            if len(pairs)==2:
                n,f=pairs["fixed"]; other,t=pairs["two"];assert other==n
                cost_rows.append(dict(dimension=dim,slice=value,n=n,fixed=f,two=t,
                                      extra_reads=t-f,relative_extra=(t-f)/f if f else ""))
        csv_file("v2_cost_slices.csv",cost_rows)
    (OUT/"table_audit.json").write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    print(json.dumps(data,sort_keys=True))


if __name__=="__main__":
    main()
