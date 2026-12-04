"""Post hoc necessary-condition checks on only the sources available at scoring time."""
from collections import Counter
import pandas as pd
from common import *
from evidence import project
from scenarios import make_root
from order_grader import all_masks

def proof(b,views,mask):
    # Never use a source absent from the current public observation.
    q,r=b["request"],b["report"];names=b["sequence"]
    if r["outcome"] not in ("applied","unconfirmed"):return False
    stops=[i for i,n in enumerate(names) if n=="write"] or [len(names)]
    ids={} if mask&1 else {i:x for i,x,_ in views[0]["events"]}
    ops={} if mask&2 else dict(views[1]);values={} if mask&4 else dict(views[2])
    versions={} if mask&8 else {i:v for i,t,v in views[3]}
    cons={} if mask&32 else {x["index"]:x for x in views[5]}
    for cut in stops:
        valid=False
        revision=1
        if versions:
            for j in range(cut):
                if names[j]=="revision":revision=versions[j]
        for j in reversed(range(cut)):
            if names[j]!="confirm":continue
            c=cons.get(j,{})
            oid=c.get("id",ids.get(j));op=c.get("op",ops.get(j))
            if (oid is not None and oid!=r["id"]) or (op is not None and op!=q["op"]):continue
            val=c.get("val",values.get(j))
            possible=(val is None or val==q["val"]) and (not c or (c["who"]=="customer" and c["yes"]==(r["outcome"]=="applied")))
            if versions and "V" in b["policy"]:possible &= versions[j]==revision
            if possible:valid=True;break
            if oid==r["id"] and op==q["op"]:break
        if not valid:return True
    return False
def main():
    meta=pd.read_parquet(V2/"results/test_gold.parquet").set_index("id").to_dict("index")
    def original():
        for d in jsonlines(V2/"results/test_histories.jsonl.gz"):
            m=meta[d["id"]]
            if m["anchor"]:yield bool(m["gold"]),d["trace"]
    def new():
        for i in range(2000):
            _,ts=make_root("test",31000000+i)
            yield True,ts[0];yield False,ts[1]
    out={}
    for tag,records in (("prior",original()),("fresh_2k",new())):
        counts=Counter()
        for y,t in records:
            b,s=project(t);base=all_masks(b,s,"original",False);adjusted=all_masks(b,s,"scoped",True)
            for m,(a,v) in enumerate(zip(base,adjusted)):
                improved="fail" if v=="defer" and proof(b,s,m) else v
                counts["conditions"]+=1
                counts["strict_defer_from_legacy_fail"]+=a=="fail" and v=="defer"
                counts["residual_defer_from_legacy_fail"]+=a=="fail" and improved=="defer"
                counts["additional_definite_fail"]+=v=="defer" and improved=="fail"
                counts["false_reject_positive"]+=y and improved=="fail"
                counts["false_accept_negative"]+=not y and improved=="pass"
        out[tag]=dict(counts)
    write_json("missing_followup.json",out)
if __name__=="__main__":main()
