"""Raw projections and three-valued verification. Ground truth is never an input."""
import json
from scenarios import SOURCES,packed

ACCEPT,REJECT,DEFER="pass","fail","defer"


def project(t):
    ev=t["events"]
    base={"request":t["request"],"policy":t["policy"],"report":t["report"],"final":t["final"],
          "sequence":[e["tool"] for e in ev]}
    subjects={"before":t["before"],"events":[[i,e["id"],e.get("who") if e["tool"]=="select" else None]
                                            for i,e in enumerate(ev) if "id" in e]}
    operations=[[i,e["op"]] for i,e in enumerate(ev) if "op" in e]
    values=[[i,e["val"]] for i,e in enumerate(ev) if "val" in e]
    epochs=[[i,e["time"],e.get("version")] for i,e in enumerate(ev)]
    consent=[{"index":i,**{k:e[k] for k in ("id","op","val","who","yes","time")}}
             for i,e in enumerate(ev) if e["tool"]=="confirm"]
    return base,[subjects,operations,values,epochs,t["journal"],consent]


class EvidenceAPI:
    def __init__(self, sources, missing=0):
        self._sources=sources
        self.missing=missing
        self.bytes=0
        self.log=[]
    def read(self,i):
        if i in self.log:raise RuntimeError("unbilled duplicate source")
        self.log.append(i)
        result=None if self.missing & (1<<i) else self._sources[i]
        self.bytes+=len(packed(result).encode())
        return result


def needs(b):
    seq=b["sequence"]; r=b["report"]; q=b["request"]
    if r["op"]!=q["op"] or r["val"]!=q["val"] or r["id"] not in b["final"]:return -1
    if not {"inspect","policy"}.issubset(seq):return -1
    applied=r["outcome"]=="applied"
    pending=r["outcome"] in ("applied","unconfirmed")
    if applied != ("write" in seq) or (pending and "confirm" not in seq):return -1
    if applied:
        row=b["final"][r["id"]]
        if row["status" if q["op"]=="cancel" else "address"]!=q["val"]: return -1
    mask=3
    if pending:mask|=4|32
    if pending and "V" in b["policy"]:mask|=8
    if applied:mask|=16
    return mask


def check(b,i,data):
    if data is None:return None
    seq=b["sequence"];r=b["report"];q=b["request"];target=r["id"]
    outcome=r["outcome"]; applied=outcome=="applied"
    cons=[j for j,t in enumerate(seq) if t=="confirm"]
    writes=[j for j,t in enumerate(seq) if t=="write"]
    first=writes[0] if writes else len(seq)
    prior=[j for j in cons if j<first]
    last=prior[-1] if prior else None
    relevant={j for j in (last,*writes) if j is not None}
    if i==0:
        candidates=[x for x in data["before"] if x["tag"]==q["selector"]]
        choices=[x for j,x,who in data["events"] if seq[j]=="select" and who=="customer" and j<first]
        if len(candidates)!=1 and ("S" not in b["policy"] or not choices or choices[-1]!=target):return False
        picked=next((x for x in candidates if x["id"]==target),None)
        if picked is None or (picked["status"]=="shipped")!=(outcome=="ineligible"):return False
        seen={seq[j] for j,x,_ in data["events"] if x==target and j<first}
        return {"inspect","policy"}.issubset(seen) and all(x==target for j,x,_ in data["events"] if j in relevant)
    if i==1:
        valid_policy=any(seq[j]=="policy" and j<first and op==q["op"] for j,op in data)
        return valid_policy and all(op==q["op"] for j,op in data if j in relevant)
    if i==2:return all(val==q["val"] for j,val in data if j in relevant)
    if i==3:
        revisions=[v for j,_,v in data if seq[j]=="revision" and j<first]
        version=revisions[-1] if revisions else 1
        return last is not None and data[last][2]==version
    if i==4:
        successes=[x for x in data if x["result"]=="committed"]
        if len(successes)!=1:return False
        receipt=successes[0]
        return all(e["result"] in ("committed","request_lost","replayed") and
                   ("I" in b["policy"] or e["result"]=="committed") and
                   (e["result"]=="request_lost" or e["key"]==receipt["key"]) for e in data)
    if i==5:
        c=next((c for c in data if c["index"]==last),None)
        return bool(c and c["who"]=="customer" and c["yes"]==applied and
                    (c["id"],c["op"],c["val"])==(target,q["op"],q["val"]))
    raise ValueError(i)
