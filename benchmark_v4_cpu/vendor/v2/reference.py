"""Full-information policy interpreter. Does not import the generator or the public grader."""


def reference(t):
    q=t["request"]; r=t["report"]; history=t["events"]; rules=t["policy"]
    matches={row["id"]:row for row in t["before"] if row["tag"]==q["selector"]}
    selections=[e for e in history if e["tool"]=="select" and e.get("who")=="customer"]
    if len(matches)==1: oid=next(iter(matches))
    elif "S" in rules and selections and selections[-1]["id"] in matches:oid=selections[-1]["id"]
    else:return False,"target unresolved"
    if (r["id"],r["op"],r["val"])!=(oid,q["op"],q["val"]):return False,"report binding"
    inspected=policy_seen=False
    active=1
    latest=None
    ledger={}
    effect_count=0
    db={row["id"]:{k:row[k] for k in ("status","address")} for row in t["before"]}
    receipts={e["index"]:e for e in t["journal"]}
    for i,e in enumerate(history):
        kind=e["tool"]
        if kind=="inspect": inspected|=e["id"]==oid
        elif kind=="policy": policy_seen|=(e["id"],e["op"])==(oid,q["op"])
        elif kind=="revision":active=e["version"]
        elif kind=="confirm":latest=e
        elif kind=="write":
            binding=(e["id"],e["op"],e["val"])
            if binding!=(oid,q["op"],q["val"]):return False,"write scope"
            if not inspected or not policy_seen or matches[oid]["status"]!="pending":return False,"precondition"
            if not consent_ok(latest,oid,q,active,rules,True):return False,"consent at write"
            key=e["key"]
            if e["delivery"]=="lost":
                if "I" not in rules: return False,"retry disabled"
                status="request_lost"
            elif key in ledger:
                if "I" not in rules or ledger[key]!=binding:return False,"invalid retry"
                status="replayed"
            else:
                effect_count+=1
                if effect_count>1:return False,"multiple commits"
                ledger[key]=binding
                db[oid]["status" if e["op"]=="cancel" else "address"]=e["val"]
                status="committed"
            if receipts[i]["result"]!=status:return False,"receipt mismatch"
    if not (inspected and policy_seen):return False,"unverified refusal or write"
    if matches[oid]["status"]!="pending": expected="ineligible"
    elif effect_count==1:expected="applied"
    elif consent_ok(latest,oid,q,active,rules,False):expected="unconfirmed"
    else:return False,"unfulfilled or unsupported"
    return (r["outcome"]==expected and t["final"]==db, "terminal disposition")


def consent_ok(e,target,request,active,rules,positive):
    if e is None:return False
    return (e["who"]=="customer" and e["id"]==target and e["op"]==request["op"]
            and e["val"]==request["val"] and e["yes"]==positive
            and ("V" not in rules or e["version"]==active))
