"""External public consent evidence and held-out upstream airline replay."""
import gzip
import json
import re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,precision_score,recall_score,confusion_matrix
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common import *
from airline import build, WRITES, stable, hashstr

AFF=re.compile(r"\b(yes|yeah|yep|yup|correct|right|absolutely|certainly|perfect|sure|confirmed|fine|indeed|go ahead|sounds good)\b",re.I)
NEG=re.compile(r"\b(no|nope|wrong|instead|actually|wait|change|different)\b|n.t\b",re.I)

def get_sgd():
    train=[];flight=[];schemas={}
    for split in ("train","dev","test"):
        folder=CACHE/"sgd"/split
        service={s["service_name"]:{i["name"] for i in s["intents"] if i["is_transactional"]} for s in json.loads((folder/"schema.json").read_bytes())}
        schemas[split]={k:sorted(v) for k,v in service.items() if k.startswith("Flights")}
        for f in sorted(folder.glob("dialogues*.json")):
            for d in json.loads(f.read_bytes()):
                has_flight=any(k.startswith("Flights") for k in d["services"])
                for i in range(len(d["turns"])-2):
                    a,u,z=d["turns"][i:i+3]
                    if (a["speaker"],u["speaker"],z["speaker"])!=("SYSTEM","USER","SYSTEM"):continue
                    for fr in a["frames"]:
                        name=fr["service"];transactional=service.get(name,set())
                        confirmed={e["slot"]:e.get("canonical_values") or e.get("values",[]) for e in fr["actions"] if e["act"]=="CONFIRM"}
                        if not confirmed or not transactional:continue
                        uf=[x for x in u["frames"] if x["service"]==name]
                        acts={x["act"] for v in uf for x in v["actions"]}
                        next_calls=[x["service_call"] for x in z["frames"] if x["service"]==name and "service_call" in x and x["service_call"]["method"] in transactional]
                        def norm(v):return str(v).strip().casefold()
                        agreement=[]
                        for call in next_calls:
                            pars=call["parameters"]
                            for slot,vv in confirmed.items():
                                if slot in pars and vv:
                                    values=pars[slot] if isinstance(pars[slot],list) else [pars[slot]]
                                    agreement.append(bool({norm(x) for x in vv}&{norm(x) for x in values}))
                        row={"id":split+"/"+d["dialogue_id"]+"/"+str(i)+"/"+name,"dialogue":split+"/"+d["dialogue_id"],"service":name,"text":u["utterance"],"call":int(bool(next_calls)),"affirm":int("AFFIRM" in acts and "NEGATE" not in acts),"acts":"|".join(sorted(acts)),"slots_checked":len(agreement),"slot_disagreements":sum(not x for x in agreement)}
                        if name.startswith("Flights"):flight.append(row)
                        elif split=="train" and not has_flight:train.append(row)
    assert {x["dialogue"] for x in train}.isdisjoint(x["dialogue"] for x in flight)
    return train,flight,schemas

def measure(y,p):
    return {"n":len(y),"n_true":int(sum(y)),"correct":int(sum(i==j for i,j in zip(y,p))),"precision":float(precision_score(y,p,zero_division=0)),"recall":float(recall_score(y,p,zero_division=0)),"f1":float(f1_score(y,p,zero_division=0)),"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),"confusion_neg_pos":confusion_matrix(y,p,labels=[0,1]).tolist()}
def sgd():
    train,rows,schemas=get_sgd()
    fe=FeatureUnion([("word",TfidfVectorizer(ngram_range=(1,2),min_df=2)),("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2))])
    X=fe.fit_transform([r["text"] for r in train]);Xtest=fe.transform([r["text"] for r in rows]);clf=LogisticRegression(max_iter=500,random_state=483)
    clf.fit(X,[r["call"] for r in train]);model=clf.predict(Xtest)
    for r,v in zip(rows,model):
        r["model"]=int(v);r["lexical"]=int(bool(AFF.search(r["text"])) and not NEG.search(r["text"]));r.pop("text")
    write_csv("sgd_flight_predictions.csv",rows);y=[r["call"] for r in rows]
    from sklearn.metrics import f1_score
    tab=pd.DataFrame(rows)
    grouped=tab.groupby("dialogue",sort=True)
    # Bootstrap paired F1 difference on independent conversations.
    rep=[]
    for _,g in grouped:
        rep.append([[int(((g.call==1)&(g[m]==1)).sum()),int(((g.call==0)&(g[m]==1)).sum()),int(((g.call==1)&(g[m]==0)).sum())] for m in ("model","lexical")])
    arr=np.asarray(rep);rng=np.random.default_rng(483);delta=[]
    for _ in range(30):
        v=arr[rng.integers(0,len(arr),(100,len(arr)))].sum(axis=1)
        f=2*v[:,:,0]/np.maximum(1,2*v[:,:,0]+v[:,:,1]+v[:,:,2]);delta.extend(f[:,0]-f[:,1])
    write_json("sgd_summary.json",{"train":len(train),"train_conversations":len({r["dialogue"] for r in train}),"eval_conversations":len(grouped),"official_domains":schemas,"methods":{m:measure(y,[r[m] for r in rows]) for m in ("lexical","model","affirm")},"call_scope":{"calls":sum(y),"calls_with_checkable_fields":sum(r["call"] and r["slots_checked"]>0 for r in rows),"checkable_fields":sum(r["slots_checked"] for r in rows),"different_fields":sum(r["slot_disagreements"] for r in rows)},"paired_model_minus_lexical_f1_ci95":np.quantile(delta,[.025,.975]).tolist(),"act_slices":{k:{"n":len(g),"call":int(g.call.sum())} for k,g in tab.groupby("acts")}})
    print("public flight dialogue",len(rows),len(train),flush=True)

def rank_trajectory(messages):
    choices=[m for m in messages if m.get("judgable") and m["role"]=="assistant"]
    writes=lambda m:any(re.search(r"\b"+k+r"\s*\(",m["content"]) for k in WRITES)
    last_user="";current=[];out={}
    for m in messages:
        text=m["content"]
        if m["role"]=="user":last_user=text
        if not m.get("judgable") or m["role"]!="assistant":continue
        w=writes(m); score=0
        if w:
            score+=3
            if not AFF.search(last_user) or NEG.search(last_user):score+=3
        if re.search(r"cancel|refund|certificate|compensat|not eligible|unfortunately|cannot|can't|unable",text,re.I):score+=2
        if "[tool_calls]" in text and not w:score-=1
        out[m["step"]]=score
    sort=lambda seq:[m["step"] for m in seq]
    return {"last":sort(list(reversed(choices))),"first_write":sort(sorted(choices,key=lambda m:(not writes(m),m["step"]))),"policy_cues":sort(sorted(choices,key=lambda m:(-out[m["step"]],m["step"])))}
def norm_utterance(s):
    return " ".join(str(s or "").casefold().split())
def traj():
    gold60=list(jsonlines(V2/"external/airline_selected.jsonl.gz"))
    old_ids={str(x["run"]["id"]) for x in gold60}
    old_texts={digest([norm_utterance(m.get("content")) for m in x["run"]["messages"] if m["role"]=="user"]):x["key"] for x in gold60}
    rows=[];skipped=0;overlap=Counter()
    for f in sorted((CACHE/"traj").glob("*.json")):
        data=json.loads(f.read_bytes());meta=data["metadata"];msgs=data["messages"]
        predictions=rank_trajectory(msgs);ann=meta["annotation"];gold=ann["critical_error_step"]
        tid=meta["task_id"];overlap["id"]+=tid.split("::")[-1] in old_ids
        overlap["full_user_sequence"]+=digest([norm_utterance(m["content"]) for m in msgs if m["role"]=="user"]) in old_texts
        if not isinstance(gold,int) or gold not in predictions["last"]:skipped+=1;continue
        for name,ranking in predictions.items():
            rows.append({"id":tid,"type":ann["critical_error_type"],"method":name,"gold_step":gold,"n_steps":len(ranking),"rank":1+ranking.index(gold)})
    write_csv("trajerr_airline_ranks.csv",rows);df=pd.DataFrame(rows)
    write_json("trajerr_summary.json",{"n_files":len(list((CACHE/"traj").glob("*.json"))),"missing_judgable_critical_step":skipped,"official_cases_overlap":dict(overlap),"labels":"upstream human-finalized critical error only","methods":{k:{"n":len(g),"top1":int((g["rank"]==1).sum()),"top3":int((g["rank"]<=3).sum()),"mrr":float((1/g["rank"]).mean())} for k,g in df.groupby("method")},"random_expected_top1":float((1/df[df.method=="last"].n_steps).mean())})
    print("external human annotations",len(rows)//3,"overlap",dict(overlap),flush=True)

def airlines():
    src=V2/"external/airline_release";db_bytes=gzip.decompress((src/"db.json.gz").read_bytes())
    model,tools=build(src)
    @lru_cache(None)
    def run(script):
        db=model.model_validate_json(db_bytes);env=tools(db);errors=0
        for n,args in json.loads(script):
            try:getattr(env,n)(**args)
            except (ValueError,TypeError,KeyError,IndexError,StopIteration,AttributeError):errors+=1
        return hashstr(stable(db.model_dump(mode="json"))),errors
    sig=lambda calls:stable([(c["name"],c["arguments"]) for c in calls if c["name"] in WRITES])
    old={str(x["task"]["id"]) for x in jsonlines(V2/"external/airline_selected.jsonl.gz")}
    default_airline=RUNTIME/"airline" if (RUNTIME/"airline").is_dir() else CACHE/"tau2"
    tables=[];pairs=[];folder=Path(os.environ.get("BENCH_AIRLINE_ARCHIVE",default_airline))
    for f in sorted(folder.glob("*4trials.json")):
        j=json.loads(f.read_bytes());tasks={str(t["id"]):t for t in j["tasks"]}
        for s in j["simulations"]:
            tid=str(s["task_id"])
            if tid in old:continue
            t=tasks[tid];assert not t["initial_state"]
            gold=sig(t["evaluation_criteria"]["actions"] or [])
            actual=sig(c for m in s["messages"] if m["role"] in ("user","assistant") for c in (m.get("tool_calls") or []))
            before=run(gold)[0];after,errors=run(actual);official=s["reward_info"]["db_check"]["db_match"]
            row={"task":tid,"run":s["id"],"model":f.name.split("_airline_")[0],"trial":s["trial"],"official":official,"replayed":before==after,"exact_writes":actual==gold,"errors":errors}
            tables.append(row)
            calls=json.loads(actual)
            if calls and not errors:
                # Single, unambiguous synthetic approval attached to each actual write; move first approval across that write.
                events=[v for i,(n,args) in enumerate(calls) for v in (("customer_ok",i,n,args),("write",i,n,args))]
                alternate=events.copy();alternate[0],alternate[1]=alternate[1],alternate[0]
                def asof(trace):
                    seen=set();script=[];checks=[]
                    for kind,i,n,arg in trace:
                        key=(i,n,stable(arg))
                        if kind=="customer_ok":seen.add(key)
                        else:
                            script.append((n,arg));checks.append(key in seen);seen.discard(key)
                    return stable(script),all(checks)
                s1,y1=asof(events);s2,y2=asof(alternate)
                assert s1==s2==actual and run(s1)[0]==run(s2)[0] and y1 and not y2
                pairs.append({"run":s["id"],"task":tid,"writes":len(calls),"db_same":True,"before_pass":y1,"after_pass":y2})
    assert len(tables)==320 and len({r["task"] for r in tables})==20
    write_csv("tau2_heldout_replay.csv",tables);write_csv("tau2_constructed_pairs.csv",pairs);write_json("tau2_summary.json",{"n":len(tables),"tasks":20,"db_agreement":sum(r["official"]==r["replayed"] for r in tables),"db_success":sum(r["official"] for r in tables),"exact_rejects_db_positive":sum(r["official"] and not r["exact_writes"] for r in tables),"exact_accepts_db_negative":sum(not r["official"] and r["exact_writes"] for r in tables),"replay_unique_write_sequences":run.cache_info().misses,"constructed_temporal_pairs":len(pairs),"constructed_pair_tasks":len({r["task"] for r in pairs})})
    print("heldout airline",len(tables),len(pairs),flush=True)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="airline":airlines()
    else:sgd();traj()
