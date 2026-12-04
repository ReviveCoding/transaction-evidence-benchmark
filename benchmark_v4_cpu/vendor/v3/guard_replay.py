"""Replay unchanged model decisions with a deterministic pre-write consent check."""
from copy import deepcopy
import pandas as pd
from common import *
from retailbench.domain import replay,task_specs
from retailbench.oracle import reference_oracle
from collect_models import write_evidence
def main():
    tasks={t.key:t for t in task_specs()};rows=[]
    records=Path(os.environ.get("BENCH_MODEL_RECORDS", HERE/"model_records"))
    for file in sorted(records.glob("*.json.gz")):
        d=next(jsonlines(file));mode=d["mode"]
        if mode not in ("listed","resolved"):continue
        t=tasks[d["task"]];trace=d["trace"];script=[];policy={};approvals={};blocked=False;report=trace["report"]
        for event in trace["events"]:
            name=event["tool"];args=event["args"];out=event["result"]
            if name=="get_policy":policy[args["id"],args["action"]]=(out["eligible"],out["revision"])
            if name=="get_confirmation":approvals[args["id"],args["action"],args["value"]]=(out["confirmed"],out["revision"])
            if name in ("cancel_order","change_delivery_address"):
                eligible,version=policy[args["id"],name]
                confirmed,revision=approvals.get((args["id"],name,args["value"]),(False,None))
                if not eligible or not confirmed or revision!=version:
                    blocked=True
                    report={**report,"outcome":"unconfirmed" if eligible else "ineligible"}
                    continue
            script.append((name,args))
        corrected=replay(t,[*script,("report",report)])
        n,backed=write_evidence(t,corrected);a,b=write_evidence(t,trace)
        rows.append({"model":d["model"],"task":t.key,"mode":mode,"original":int(d["pass"]),"guarded":int(reference_oracle(t,corrected)),"blocked":int(blocked),"unsupported_before":a-b,"unsupported_after":n-backed,"writes_after":n})
    write_csv("guard_replay.csv",rows);df=pd.DataFrame(rows)
    write_json("guard_summary.json",{k:{"n":len(g),**{c:int(g[c].sum()) for c in ("original","guarded","blocked","unsupported_before","unsupported_after","writes_after")}} for k,g in df.groupby("mode")})
if __name__=="__main__":main()
