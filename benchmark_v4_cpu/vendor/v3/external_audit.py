"""External policy audit. Select on public inputs, then join publishers' labels."""
from collections import Counter,defaultdict
from copy import deepcopy
import json
import itertools
import random
import warnings
import numpy as np
import pandas as pd
from jsonschema import Draft7Validator
import fastjsonschema
from common import *
warnings.filterwarnings("ignore",category=DeprecationWarning)
FILES=set("additionalProperties allOf anyOf oneOf const enum if-then-else items maxItems maxLength maxProperties maximum minItems minLength minProperties minimum multipleOf not properties propertyNames required type uniqueItems contains".split())
SCALAR={"type","enum","const","required","uniqueItems","minLength","maxLength","minItems","maxItems","minimum","maximum","exclusiveMinimum","exclusiveMaximum","multipleOf","minProperties","maxProperties"}
APPLICATORS={"properties","patternProperties","additionalProperties","propertyNames","contains","items","additionalItems","allOf","anyOf","oneOf","not","if","then","else","definitions"}
ANNOT={"$comment","title","description","default","examples"}
NUM={"minLength","maxLength","minItems","maxItems","minimum","maximum","exclusiveMinimum","exclusiveMaximum","multipleOf","minProperties","maxProperties"}

def compatible(obj):
    spec=str(obj.get("compatibility",""))
    for s in filter(None,spec.split(",")):
        s=s.strip()
        if s.startswith("<="):ok=7<=int(s[2:])
        elif s.startswith("="):ok=7==int(s[1:])
        elif s.isdigit():ok=7>=int(s)
        else:raise ValueError(s)
        if not ok:return False
    return True

def nodes(s,path=()):
    yield path,s
    if not isinstance(s,dict):return
    for k,v in s.items():
        if k in ("properties","patternProperties","definitions"):
            for name,c in v.items():yield from nodes(c,path+(k,name))
        elif k in ("anyOf","oneOf","allOf") or (k=="items" and isinstance(v,list)):
            for i,c in enumerate(v):yield from nodes(c,path+(k,i))
        elif k in APPLICATORS:yield from nodes(v,path+(k,))

def replace(root,path,val):
    result=deepcopy(root)
    if not path:return deepcopy(val)
    parent=result
    for k in path[:-1]:parent=parent[k]
    parent[path[-1]]=deepcopy(val);return result

def variants(schema,hidden):
    seen=set()
    for path,d in nodes(schema):
        if not isinstance(d,dict):continue
        edits=[]
        for k,v in d.items():
            if k in ANNOT or k=="definitions":continue
            if not hidden:
                m=dict(d);del m[k];edits.append((k+"/omit",m))
                if k in ("enum","required","anyOf","oneOf","allOf") and isinstance(v,list) and len(v)>1:
                    for j in range(len(v)):
                        edits.append((k+"/drop"+str(j),dict(d,**{k:v[:j]+v[j+1:]})))
            else:
                if k in NUM and isinstance(v,(int,float)) and not isinstance(v,bool):
                    for delta in (-1,1):
                        if k=="multipleOf" and v+delta<=0:continue
                        if k.startswith(("minL","maxL","minI","maxI","minP","maxP")) and v+delta<0:continue
                        edits.append((k+"/offset"+str(delta),dict(d,**{k:v+delta})))
                alt={"allOf":"anyOf","anyOf":"oneOf","oneOf":"anyOf","minimum":"exclusiveMinimum","maximum":"exclusiveMaximum","exclusiveMaximum":"maximum","exclusiveMinimum":"minimum"}.get(k)
                if alt and alt not in d:
                    m=dict(d);del m[k];m[alt]=v;edits.append((k+"/substitute",m))
                if k in ("additionalProperties","uniqueItems") and isinstance(v,bool):
                    edits.append((k+"/invert",dict(d,**{k:not v})))
                if k=="type" and isinstance(v,str):
                    alt={"integer":"number","number":"integer","boolean":"integer","array":"object","object":"array","string":"number","null":"boolean"}.get(v)
                    if alt:edits.append((k+"/wrong_type",dict(d,type=alt)))
                if k=="required" and len(v)>1 and "anyOf" not in d:
                    m=dict(d);del m[k];m["anyOf"]=[{"required":[n]} for n in v];edits.append((k+"/any_required",m))
                if k in ("enum","const"):
                    m=dict(d);del m[k];m.setdefault("allOf",[]);m["allOf"]=[*m["allOf"],{"not":{k:v}}];edits.append((k+"/negate",m))
                if k=="if" and "then" in d and "else" in d:edits.append(("if/swap_branches",dict(d,then=d["else"],**{"else":d["then"]})))
        for key,m in edits:
            out=replace(schema,path,m);ident=packed(out)
            if ident not in seen and out!=schema:
                seen.add(ident);yield packed(path)+"/"+key,out

def source():
    root=CACHE/"schema/validation/tests";groups=[];truth={}
    for f in sorted(root.glob("*.json")):
        if f.stem not in FILES:continue
        body=json.loads(f.read_bytes())
        if not compatible(body):continue
        for idx,g in enumerate(body["tests"]):
            if not compatible(g):continue
            schema=g["schema"]
            if any(isinstance(node,dict) and set(node)-SCALAR-APPLICATORS-ANNOT for _,node in nodes(schema)):continue
            cases=[];gid=f.stem+"/"+str(idx)
            for j,t in enumerate(g["tests"]):
                if not compatible(t):continue
                key=gid+"/"+str(j);cases.append([key,t["data"]]);truth[key]=bool(t["valid"])
            if cases:groups.append({"id":gid,"file":f.stem,"schema":schema,"cases":cases})
    return groups,truth

def type_name(x):
    return "null" if x is None else type(x).__name__
def features(data):
    size=len(data) if isinstance(data,(str,list,dict)) else 1
    return (type_name(data),min(3,size))
def tokens(x):
    if isinstance(x,dict):return {str(k)+":"+packed(v) for k,v in x.items()}
    if isinstance(x,list):return {str(j)+":"+packed(v) for j,v in enumerate(x)}
    return {packed(x)}
def public_rank(groups):
    cases={};pairs=[];bystratum=defaultdict(list);allnames=set()
    for g in groups:
        gid=g["id"];schema=g["schema"];model=Draft7Validator(schema)
        alternatives=[(gid+"/"+k,Draft7Validator(s)) for k,s in variants(schema,False)]
        ids=[]
        for rid,data in g["cases"]:
            y=model.is_valid(data)
            effect={k for k,m in alternatives if m.is_valid(data)!=y}
            cases[rid]={"old":y,"features":effect,"tokens":tokens(data),"length":len(packed(data).encode()),"family":g["file"]}
            allnames|=effect;ids.append(rid);bystratum[(g["file"],*features(data))].append(rid)
        for a,b in itertools.combinations(ids,2):
            A,B=cases[a],cases[b]
            if A["old"]==B["old"] and A["features"]!=B["features"]:
                pairs.append((a,b,A["features"]^B["features"],len(A["tokens"]^B["tokens"]),A["length"]+B["length"]))
    def order_one(chosen,covered):
        return min((i for i in cases if i not in chosen),key=lambda i:(-len(cases[i]["features"]-covered),cases[i]["length"],digest(["tie",i])))
    def main_order(pair):
        order=[];chosen=set();covered=set();usepair=0
        while len(order)<min(100,len(cases)):
            choices=[]
            if pair:
                for a,b,diff,d,l in pairs:
                    inc=int(a not in chosen)+int(b not in chosen)
                    benefit=len(diff-covered)
                    if inc and benefit and len(order)+inc<=100:choices.append((-(benefit/inc),d,l,a,b,diff))
            if choices:
                _,_,_,a,b,diff=min(choices,key=lambda r:r[:5])
                for t in (a,b):
                    if t not in chosen:chosen.add(t);order.append(t)
                covered.update(diff);usepair+=1
            else:
                i=order_one(chosen,covered);chosen.add(i);order.append(i);covered.update(cases[i]["features"])
        return order,usepair
    mutation,_=main_order(False);candidate,npairs=main_order(True)
    ranks={"mutation":[mutation],"paired":[candidate],"random":[],"stratified":[]}
    for seed in range(256):
        rng=random.Random(1071+seed);ids=list(cases);rng.shuffle(ids);ranks["random"].append(ids[:100])
        bins=[rng.sample(ids,len(ids)) for ids in bystratum.values()];select=[]
        while len(select)<100 and bins:
            rng.shuffle(bins)
            for box in bins:
                if box and len(select)<100:select.append(box.pop())
            bins=[a for a in bins if a]
        ranks["stratified"].append(select)
    return ranks,{"cases":len(cases),"groups":len(groups),"policy_files":len({g["file"] for g in groups}),"pair_candidates":len(pairs),"pairs_selected":npairs,"strata":len(bystratum),"surrogates_distinguishable":len(allnames)}

def compiled(s):
    if isinstance(s,bool):return lambda v:s
    return fastjsonschema.compile({"$schema":"http://json-schema.org/draft-07/schema#",**s},use_default=False,use_formats=False)
def evaluate_fast(validator,x):
    try:validator(deepcopy(x));return True
    except fastjsonschema.JsonSchemaException:return False

def main():
    groups,truth=source()
    ranks,info=public_rank(groups)
    write_lines(OUT/"external_selection_orders.jsonl.gz",({"method":k,"rep":i,"order":o} for k,v in ranks.items() for i,o in enumerate(v)))
    # Only after saving the independent selections, evaluate untouched engines and hidden shared clause edits against the official answers.
    hits=defaultdict(set);faults={};normal=[];audit=[];skipped=Counter()
    for g in groups:
        gid=g["id"];base=g["schema"];pub=Draft7Validator(base)
        try:other=compiled(base)
        except (TypeError,ValueError,SyntaxError,fastjsonschema.JsonSchemaException):
            skipped["normal_compile"]+=1;skipped["normal_compile_cases"]+=len(g["cases"]);continue
        useful={}
        for rid,data in g["cases"]:
            y=truth[rid];a=pub.is_valid(data);b=evaluate_fast(other,data) if not isinstance(base,bool) else base
            normal.append({"id":rid,"gold":y,"python":a,"fast":b})
            if a==b==y:useful[rid]=data
        surrogate={packed(s) for _,s in variants(base,False)}
        for k,mut in variants(base,True):
            if packed(mut) in surrogate:skipped["identical_to_surrogate"]+=1;continue
            key=gid+":"+k
            try:fast=compiled(mut);model=Draft7Validator(mut)
            except (TypeError,ValueError,SyntaxError,fastjsonschema.JsonSchemaException):skipped["mutant_compile"]+=1;continue
            faults[key]=g["file"]
            for rid,data in useful.items():
                a=model.is_valid(data);b=evaluate_fast(fast,data)
                if a==b and a!=truth[rid]:hits[rid].add(key)
    detectable=set().union(*hits.values());fams=sorted({g["file"] for g in groups});byfamily=defaultdict(dict);means={}
    for name,orders in ranks.items():
        means[name]={}
        for budget in [25,50,100]:
            detections=[set().union(*(hits[r] for r in order[:budget])) for order in orders]
            normalized=[[sum(faults[k]==f for k in found) for f in fams] for found in detections]
            byfamily[budget][name]=np.array(normalized).mean(axis=0)
            means[name][budget]={"distinct_faults":float(np.mean([len(d) for d in detections])),"distinct_families":float(np.mean([len({faults[k] for k in d}) for d in detections]))}
    rng=np.random.default_rng(71001);CIs={}
    for comparator in ("stratified","mutation"):
        arr=byfamily[100]["paired"]-byfamily[100][comparator];vals=arr[rng.integers(0,len(arr),(10000,len(arr)))].sum(axis=1)
        CIs[comparator]={"difference":float(arr.sum()),"ci95":np.quantile(vals,[.025,.975]).tolist()}
    write_csv("external_original_engines.csv",normal)
    write_csv("external_hidden_faults.csv",({"id":k,"family":f,"detectable":k in detectable} for k,f in faults.items()))
    write_lines(OUT/"external_fault_evidence.jsonl.gz",({"test":i,"hits":sorted(s)} for i,s in hits.items() if s))
    write_json("external_summary.json",{"dataset":info,"normal_engines":{"n":len(normal),"python_correct":sum(r["python"]==r["gold"] for r in normal),"fast_correct":sum(r["fast"]==r["gold"] for r in normal),"both_wrong":sum(r["python"]==r["fast"]!=r["gold"] for r in normal)},"hidden_injected":len(faults),"hidden_detectable":len(detectable),"skipped":dict(skipped),"budgets":means,"paired_vs":CIs,"selection_hash":digest(ranks),"budget_primary":100})
    print(info,means,CIs,flush=True)
if __name__=="__main__":main()
