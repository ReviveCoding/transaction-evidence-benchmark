"""Versioned evidence obligations. Each predicate declares the sources it reads."""
from collections import defaultdict
from evidence import needs, check
from common import packed

ORDER=((5,),(0,),(1,),(3,),(4,),(2,))
GROUP=((5,),(0,1),(3,),(4,),(2,))
ALL=63

def encode(consent,fmt):
    if fmt=="original":return consent
    result=[]
    for c in consent:
        code=2*int(c["who"]=="customer")+int(c["yes"])
        scope=[c["id"],c["op"],c["val"]] if fmt=="scoped" else []
        result.append([c["index"],*scope,code])
    return result

def rows(data,fmt):
    if fmt=="original":
        return [(c["index"],c["id"],c["op"],c["val"],2*int(c["who"]=="customer")+int(c["yes"])) for c in data]
    return data

def legacy_status(b,i,data,fmt):
    if i!=5 or fmt=="original":return check(b,i,data)
    first=next((i for i,n in enumerate(b["sequence"]) if n=="write"),len(b["sequence"]))
    prior=[r for r in data if r[0]<first]
    if not prior:return False
    c=prior[-1];q=b["request"];r=b["report"]
    return (fmt=="flags" or c[1:4]==[r["id"],q["op"],q["val"]]) and c[-1]==2+int(r["outcome"]=="applied")

def obligations(b,fmt,valid_decision=False):
    q,r,names,rules=b["request"],b["report"],b["sequence"],b["policy"]
    target,op,val=r["id"],q["op"],q["val"]
    req=needs(b)
    if req<0 or r["outcome"] not in ("applied","ineligible","unconfirmed"):
        return -1,{}
    applied=r["outcome"]=="applied";pending=r["outcome"]!="ineligible"
    writes=[i for i,s in enumerate(names) if s=="write"]
    cuts=writes or [len(names)]
    def targets(s):
        before=s[0]["before"];events=s[0]["events"]
        candidates={a["id"]:a for a in before if a["tag"]==q["selector"]}
        if target not in candidates or (candidates[target]["status"]=="shipped")!= (not pending):return False
        if len(candidates)>1:
            for cut in cuts:
                choices=[oid for i,oid,who in events if i<cut and names[i]=="select" and who=="customer"]
                if "S" not in rules or not choices or choices[-1]!=target:return False
        seen={names[i] for i,oid,_ in events if oid==target and i<cuts[0]}
        expected={v["id"]:{k:v[k] for k in ("address","status")} for v in before}
        if applied:expected[target]["status" if op=="cancel" else "address"]=val
        return {"inspect","policy"}.issubset(seen) and expected==b["final"] and all(oid==target for i,oid,_ in events if names[i]=="write")
    def operations(s):
        return any(i<cuts[0] and names[i]=="policy" and v==op for i,v in s[1]) and all(v==op for i,v in s[1] if names[i]=="write")
    def joined(s):
        ids={i:v for i,v,_ in s[0]["events"]}
        return any(i<cuts[0] and names[i]=="policy" and ids.get(i)==target and v==op for i,v in s[1])
    def consent_at(source,cut):
        previous=[c for c in rows(source,fmt) if c[0]<cut and c[1]==target and c[2]==op]
        if valid_decision and "W" in rules:previous=[c for c in previous if c[3]==val and c[4]>=2]
        return previous[-1] if previous else None
    def consent(s):
        for cut in cuts:
            c=consent_at(s[5],cut)
            if not c or c[3]!=val or c[4]!=2+int(applied):return False
        return True
    def versions(s):
        events={i:v for i,_,v in s[3]}
        for cut in cuts:
            c=consent_at(s[5],cut)
            revisions=[events[i] for i in range(cut) if names[i]=="revision"]
            if c is None or events[c[0]]!=(revisions[-1] if revisions else 1):return False
        return True
    def receipts(s):
        ledger=s[4];commits=0;first=None
        if [e["index"] for e in ledger]!=writes:return False
        for e in ledger:
            binding=(e["id"],e["op"],e["val"],e["key"])
            if binding[:3]!=(target,op,val):return False
            if first is None:first=binding
            elif "I" not in rules or binding!=first:return False
            if e["result"]=="committed" and not commits:commits=1
            elif e["result"]=="request_lost" and "I" in rules:continue
            elif e["result"]=="replayed" and "I" in rules and commits:continue
            else:return False
        return commits==1
    tests={1:targets,2:operations,3:joined}
    if pending:
        tests[4]=lambda s: all(v==val for i,v in s[2] if names[i]=="write")
        tests[32]=consent
    if pending and "V" in rules:tests[40]=versions
    if applied:tests[16]=receipts
    return req,tests

def plan(b,fmt,improved,action=False):
    if improved:return obligations(b,fmt,action)
    req=needs(b)
    return req,{1<<i:(lambda s,i=i:legacy_status(b,i,s[i],fmt)) for i in range(6) if req>=0 and req&(1<<i)}

def charged(b,sources,fmt,batches,improved,missing=0,action=False):
    req,predicates=plan(b,fmt,improved,action)
    if req<0:return ("fail",0,0,0)
    available=0;seen={};tested=set();calls=reads=nbytes=0
    for group in batches:
        ids=[i for i in group if req&(1<<i)]
        if not ids:continue
        vals=[]
        for i in ids:
            v=None if missing&(1<<i) else sources[i]
            if i==5 and v is not None:v=encode(v,fmt)
            vals.append(v);seen[i]=v
            if v is not None:available|=1<<i
        calls+=1;reads+=len(ids);nbytes+=len(packed(vals if len(group)>1 else vals[0]).encode())
        for m,f in predicates.items():
            if m not in tested and m&available==m:
                tested.add(m)
                if not f(seen):return ("fail",calls,reads,nbytes)
    return ("pass" if available&req==req else "defer",calls,reads,nbytes)

def all_masks(b,s,fmt,improved):
    req,checks=plan(b,fmt,improved)
    src={i:(encode(x,fmt) if i==5 else x) for i,x in enumerate(s)}
    bad=[m for m,f in checks.items() if not f(src)]
    return tuple("fail" if req<0 or any(not (m & missing) for m in bad) else ("defer" if req&missing else "pass") for missing in range(64))
