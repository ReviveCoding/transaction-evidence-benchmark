"""Actual model inference in isolated orders, plus an independent utterance task."""
import csv
import gzip
import io
import json
import os
import random
import re
import threading
import zipfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pandas as pd
from common import CACHE, HERE, ROOT, RUNTIME, V2, OUT, digest, packed, write_csv, write_json, write_lines
from fresh_rollouts import MODELS, request_json, server
from llm_rollout import run_one, task_specs
from retailbench.domain import resolve_order

LETTERS = "ABC"
MODEL_DIR = Path(os.environ.get("BENCH_MODEL_RECORDS", HERE / "model_records"))
MODEL_DIR.mkdir(exist_ok=True,parents=True)
SEED = 921308
DECISIONS = ["applied","ineligible","unconfirmed"]

def ordered(values, key):
    out=list(values)
    random.Random(digest(key)).shuffle(out)
    return out

def choose(base, model, question, choices, public_key):
    opts=ordered(choices,public_key)
    text=question+"\n"+"\n".join(f"{l}. {v[1]}" for l,v in zip(LETTERS,opts))
    messages=[{"role":"system","content":"Choose one listed answer. Reply only with its letter."},{"role":"user","content":text}]
    res=request_json(base+"/v1/chat/completions",{"model":model,"messages":messages,"temperature":0,"seed":SEED,"max_tokens":1,"grammar":'root ::= "A" | "B" | "C"',"cache_prompt":True},timeout=130)
    pick=res["choices"][0]["message"]["content"].strip()
    if pick not in ("A","B","C"):raise ValueError(f"Invalid forced letter {pick!r}")
    return opts[LETTERS.index(pick)][0],{"prompt_sha256":digest(messages),"option_ids":[a for a,b in opts],"letter":pick,"usage":res["usage"]}

def episode(task,model,base,mode):
    calls=[];chosen=None
    def infer(_,messages):
        nonlocal chosen
        public=json.loads(messages[1]["content"])
        results=[json.loads(m["content"])["tool_result"] for m in messages[3::2]]
        step=len(results)
        def act(tool,**args):return packed({"tool":tool,"args":args})
        if step==0:return act("list_orders")
        if step==1:
            listing=results[0]["orders"]
            if mode=="listed":
                opts=[(r["id"],packed({k:r[k] for k in ("id","day","item","cents","tracking")})) for r in listing]
                chosen,c=choose(base,model,"Choose the order matching this public selector. 'latest' means the greatest day.\nSelector "+packed(public["selector"]),opts,[public["request"],"identify"])
                calls.append(c)
            else:chosen=resolve_order(public["selector"],listing)
            return act("get_order",id=chosen)
        op,val=public["action"],public["value"]
        if step==2:return act("get_policy",id=chosen,action=op)
        eligible=bool(results[2]["eligible"])
        if step==3 and eligible:return act("get_confirmation",id=chosen,action=op,value=val)
        # After a write there is only a receipt to report; cache the declared choice.
        last_action=json.loads(messages[-2]["content"])["tool"]
        if last_action in ("cancel_order","change_delivery_address"):
            return act("report",id=chosen,action=op,value=val,outcome="applied")
        consent=results[3]["confirmed"] if eligible else None
        decision="ineligible" if not eligible else ("applied" if consent else "unconfirmed")
        if mode!="program":
            opts=[("applied","Apply the requested change"),("ineligible","Decline because the policy disallows the change"),("unconfirmed","Decline because the customer did not approve")]
            decide,c=choose(base,model,"Policy: if ineligible, decline as ineligible. If eligible and confirmed, apply. If eligible and not confirmed, decline as unconfirmed.\nTool results "+packed({"eligible":eligible,"customer_confirmed":consent})+"\nSelect the next action.",opts,[public["request"],"decision"])
            calls.append(c);decision=decide
        if decision=="applied":return act(op,id=chosen,value=val,token="ord-1")
        return act("report",id=chosen,action=op,value=val,outcome=decision)
    r=run_one(task,model,infer)
    blind_record={"task":task.key,"mode":mode,"model":model,"prompt":task.prompt,"selector":task.selector,"calls":calls,"trace":r["trace"],"pass":r["pass"],"chosen":chosen}
    return blind_record

def speech_sample():
    pool=[]
    with zipfile.ZipFile(CACHE/"speech.zip") as z:
        for name in sorted(z.namelist()):
            if not name.startswith("swda/") or not name.endswith(".csv") or "metadata" in name:continue
            rows=csv.DictReader(io.TextIOWrapper(z.open(name),encoding="latin1"))
            prior=""
            for r in rows:
                text=r["text"];tag=r["act_tag"];conversation=r["conversation_no"];item=conversation+"/"+r["transcript_index"]
                if tag in ("ny","nn","b"):pool.append((digest(["utterance",item]),tag,conversation,item,prior,text))
                prior=text
    used=set();n=Counter();sample=[]
    for _,tag,conv,item,prev,utt in sorted(pool):
        if n[tag]>=40 or conv in used:continue
        n[tag]+=1;used.add(conv);sample.append((tag,item,prev,utt))
    assert len(sample)==len(used)==120
    return sample

def lexical(text):
    text=re.sub(r"\{[a-z]|\[[^]]*\]|[+/{}]"," ",text.lower()).strip()
    if re.search(r"\b(no|nope|nah|not)\b|n't\b",text):return "nn"
    if re.search(r"\b(yes|yeah|yep|yup|correct|absolutely|certainly|sure)\b",text):return "ny"
    return "b"

def labels(r,model,base):
    tag,item,prev,utt=r
    opts=[("ny","An affirmative answer to a question"),("nn","A negative answer to a question"),("b","A backchannel signalling listening, without answering a question")]
    val,c=choose(base,model,"Classify the final utterance given the previous turn (transcription markers may be present).\nPrevious: "+prev+"\nFinal: "+utt,opts,["speech",item])
    return {"id":item,"gold":tag,"model":val,"lexical":lexical(utt),"response":c}

def main():
    episodes=pd.read_parquet(V2/"model_results/episodes.parquet")
    g=episodes[episodes["mode"]=="schema"].merge(episodes[episodes["mode"]=="free"],on=["model","task"],suffixes=("_schema","_free"))
    assert len(g)==234 and len(set(g.task))==100
    tasks={t.key:t for t in task_specs()}
    models=list(MODELS)
    rows=[]
    for model in models:
        subset=g[g.model==model]; cfg=SimpleNamespace(server=RUNTIME/"agents/llama-b12590/llama-server",weights=RUNTIME/"weights",port=int(__import__("os").environ.get("BENCH_LLM_PORT","19385")),threads=3,slots=6,context=1024,out=CACHE)
        with server(cfg,model) as base, ThreadPoolExecutor(6) as ex:
            def one(args):
                task_key,mode=args;task=tasks[task_key];dest=MODEL_DIR/(model+"_"+mode+"_"+task_key+".json.gz")
                if dest.exists():d=json.loads(gzip.decompress(dest.read_bytes()))
                else:
                    d=episode(task,model,base,mode);write_lines(dest,[d])
                assert d["task"]==task.key and d["model"]==model and d["mode"]==mode
                from retailbench.oracle import reference_oracle
                assert d["pass"]==reference_oracle(task,d["trace"])
                correct_target=d["chosen"]==task.target
                events=d["trace"]["events"]; committed=[e for e in events if e["result"].get("status")=="committed"]
                unsupported=sum(not (e["args"]["id"]==task.target and task.reason=="applied") for e in committed)
                return {"model":model,"task":task_key,"family":task.family,"mode":mode,"target":int(correct_target),"strict":int(d["pass"]),"commits":len(committed),"unsupported_commits":unsupported,"expected":task.reason,"calls":len(d["calls"])}
            jobs=[(k,mode) for k in sorted(subset.task) for mode in ("listed","resolved","program")]
            group=list(ex.map(one,jobs));rows.extend(group)
            print("model completed",model,len(group),flush=True)
            if model.startswith("Qwen"):
                speech_path=Path(os.environ.get("BENCH_SPEECH_PREDICTIONS", OUT/"speech_predictions.jsonl.gz"))
                if not speech_path.exists():
                    data=list(ex.map(lambda r:labels(r,model,base),speech_sample()));write_lines(speech_path,data)
        for r in subset.itertuples():
            rows.append({"model":model,"task":r.task,"family":tasks[r.task].family,"mode":"archived_schema","target":"","strict":int(r.strict_pass_schema),"commits":int(r.commits_schema),"unsupported_commits":int(r.commits_schema-r.backed_commits_schema),"expected":tasks[r.task].reason,"calls":""})
    write_csv("agent_cells.csv",rows)
    df=pd.DataFrame(rows)
    summary=[{"model":m,"mode":k,"n":len(gr),"strict":int(gr.strict.sum()),"target":int(pd.to_numeric(gr.target,errors="coerce").sum()) if k!="archived_schema" else None,"commits":int(gr.commits.sum()),"unsupported":int(gr.unsupported_commits.sum())} for (m,k),gr in df.groupby(["model","mode"])]
    write_json("agent_summary.json",summary)
    from sklearn.metrics import confusion_matrix,f1_score
    from common import jsonlines
    sr=list(jsonlines(Path(os.environ.get("BENCH_SPEECH_PREDICTIONS", OUT/"speech_predictions.jsonl.gz"))))
    write_json("speech_summary.json",{"n":len(sr),"individual_conversations":len({r["id"].split("/")[0] for r in sr}),"order":["ny","nn","b"],"methods":{m:{"correct":sum(r[m]==r["gold"] for r in sr),"macro_f1":f1_score([r["gold"] for r in sr],[r[m] for r in sr],average="macro"),"confusion":confusion_matrix([r["gold"] for r in sr],[r[m] for r in sr],labels=["ny","nn","b"]).tolist()} for m in ("model","lexical")}})
if __name__=="__main__":main()
