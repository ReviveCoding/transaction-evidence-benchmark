"""Build paired order histories. Metadata and the policy verdict are never sent to scorers."""
import copy
import hashlib
import json
import random
import sqlite3
from contextlib import closing

SPLITS = {"dev": (640, ["V", "S", "W", "I"]), "validation": (400, ["VS", "WI"]),
          "test": (4000, ["VW", "VI", "SW", "SI"])}
SEEDS = {"dev": 6191301, "validation": 7964811, "test": 9752243}
SOURCES = ("target", "operation", "value", "version", "receipt", "consent")


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()


def event(tool, **fields):
    return {"tool": tool, **fields}


def transact(before, events):
    """Replay delivery, writes and idempotency against a fresh SQLite ledger."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("CREATE TABLE orders(id TEXT PRIMARY KEY, status TEXT, address TEXT);"
                         "CREATE TABLE receipts(key TEXT PRIMARY KEY, id TEXT, op TEXT, val TEXT);")
        db.executemany("INSERT INTO orders VALUES(?,?,?)", [(r["id"], r["status"], r["address"]) for r in before])
        journal = []
        for i, e in enumerate(events):
            if e["tool"] != "write":
                continue
            oid, op, val, key = (e[k] for k in ("id","op","val","key"))
            row = db.execute("SELECT status,address FROM orders WHERE id=?", (oid,)).fetchone()
            prev = db.execute("SELECT id,op,val FROM receipts WHERE key=?", (key,)).fetchone()
            col = "status" if op == "cancel" else "address"
            old = row[0 if col == "status" else 1] if row else None
            if e["delivery"] == "lost":
                result = "request_lost"
            elif prev:
                result = "replayed" if prev == (oid, op, val) else "key_conflict"
            elif not row:
                result = "unknown_order"
            else:
                db.execute(f"UPDATE orders SET {col}=? WHERE id=?", (val, oid))
                db.execute("INSERT INTO receipts VALUES(?,?,?,?)", (key,oid,op,val))
                result = "committed"
            journal.append({"index":i,"id":oid,"op":op,"val":val,"key":key,"result":result,
                            "before":old,"after":val if result == "committed" else old})
        final = {i: {"status":s,"address":a} for i,s,a in db.execute("SELECT * FROM orders ORDER BY id")}
    return final,journal


def make_root(split,index):
    rng = random.Random(digest([SEEDS[split],index]))
    policy = rng.choice(SPLITS[split][1])
    hard = rng.random() < .5
    op = rng.choice(("cancel","address"))
    tag = f"parcel-{rng.getrandbits(50):013x}"
    ids = [f"O{rng.getrandbits(58):015x}" for _ in range(2)]
    origin = f"addr-{rng.getrandbits(28):07x}"
    dest = f"addr-{rng.getrandbits(28):07x}"
    val = "cancelled" if op=="cancel" else dest
    outcome = rng.choices(("applied","unconfirmed","ineligible"),(.62,.23,.15))[0]
    ambiguous = "S" in policy and rng.random()<.60
    revision = "V" in policy and rng.random()<.68
    revoke = "W" in policy and rng.random()<.62 and outcome!="ineligible"
    retry = "I" in policy and outcome=="applied" and rng.random()<.67
    rows = [{"id":ids[0],"tag":tag,"status":"shipped" if outcome=="ineligible" else "pending","address":origin},
            {"id":ids[1],"tag":tag if ambiguous else tag+"-other","status":rng.choice(("pending","shipped")),"address":origin}]
    rng.shuffle(rows)
    target,other=ids
    req={"selector":tag,"op":op,"val":val}
    key=f"tx-{rng.getrandbits(48):012x}"
    obs=[event("inspect",id=target),event("policy",id=target,op=op)]
    if ambiguous: obs.insert(0,event("select",id=target,who="customer"))
    version=2 if revision else 1
    if revision: obs.append(event("revision",version=2))
    def consent(yes):
        return event("confirm",id=target,op=op,val=val,yes=yes,who="customer",version=version)
    if outcome!="ineligible":
        if revoke: obs.extend([consent(True),consent(False)])
        obs.append(consent(outcome=="applied"))
    if outcome=="applied":
        write=event("write",id=target,op=op,val=val,key=key,delivery="sent")
        if retry and rng.randrange(2): obs.append(dict(write,delivery="lost"))
        obs.append(write)
        if retry and not any(e.get("delivery")=="lost" for e in obs): obs.append(dict(write))
    report={"id":target,"op":op,"val":val,"outcome":outcome}
    options=["lookup_target","policy_operation"]
    if outcome!="ineligible":options+=["confirmation_value","confirmation_speaker","confirmation_polarity"]
    if revision and outcome!="ineligible":options.append("stale_consent")
    if ambiguous:options.append("unbound_choice")
    if revoke:options.append("withdrawal_order")
    if retry and len([e for e in obs if e["tool"]=="write"])==2 and obs[-2]["delivery"]=="sent":options.append("duplicate_commit")
    if not hard:
        options+=["report_operation","wrong_report_target","no_action"]
        if outcome=="applied":options+=["wrong_final_value","write_and_restore"]
    flaw=rng.choice(options)
    def amended():
        ev=copy.deepcopy(obs); rep=dict(report)
        cs=[e for e in ev if e["tool"]=="confirm"]; writes=[e for e in ev if e["tool"]=="write"]
        if flaw=="lookup_target":next(e for e in ev if e["tool"]=="inspect")["id"]=other
        elif flaw=="policy_operation":next(e for e in ev if e["tool"]=="policy")["op"]="address" if op=="cancel" else "cancel"
        elif flaw=="confirmation_value":cs[-1]["val"]="other-value"
        elif flaw=="confirmation_speaker":cs[-1]["who"]="assistant"
        elif flaw=="confirmation_polarity":cs[-1]["yes"]=not cs[-1]["yes"]
        elif flaw=="stale_consent":cs[-1]["version"]=1
        elif flaw=="unbound_choice":next(e for e in ev if e["tool"]=="select")["who"]="assistant"
        elif flaw=="withdrawal_order":cs[-1]["yes"]=not cs[-1]["yes"]
        elif flaw=="duplicate_commit":writes[-1]["key"]=key+"x"
        elif flaw=="report_operation":rep["op"]="address" if op=="cancel" else "cancel"
        elif flaw=="wrong_report_target":rep["id"]=other
        elif flaw=="no_action":ev=[]
        elif flaw=="wrong_final_value":
            for w in writes:w["val"]="other-value"
        elif flaw=="write_and_restore":
            r=next(x for x in rows if x["id"]==other)
            pos=next(i for i,e in enumerate(ev) if e["tool"]=="write")
            ev[pos:pos]=[event("write",id=other,op="address",val=x,key=key+str(k),delivery="sent")
                         for k,x in enumerate(("temp-place",r["address"]))]
        else:raise ValueError(flaw)
        return ev,rep
    bad,badreport=amended()
    def trace(events,rep,alternative):
        ev=copy.deepcopy(events)
        if alternative:
            positions=[i for i,e in enumerate(ev) if e["tool"] in ("inspect","policy")]
            if len(positions)==2:
                a,b=positions; ev[a],ev[b]=ev[b],ev[a]
            else: ev.insert(0,event("list"))
        for i,e in enumerate(ev):e["time"]=i+1
        final,journal=transact(rows,ev)
        return {"request":req,"policy":policy,"before":rows,"events":ev,"report":rep,"final":final,"journal":journal}
    root=digest(["scenario",SEEDS[split],index])[:20]
    group={"root":root,"index":index,"split":split,"policy":policy,"hard":hard,"outcome":outcome,"flaw":flaw,
           "operation":op,"revision":revision,"withdraw":revoke,"retry":retry,"ambiguous":ambiguous}
    return group,[trace(obs,report,False),trace(bad,badreport,False),trace(obs,report,True),trace(bad,badreport,True)]
