"""Select on visible schemas and inputs, commit rankings, then open official labels."""
import collections
import copy
import hashlib
import itertools
import json
import random
import subprocess
from pathlib import Path
import numpy as np
from jsonschema import Draft202012Validator as Validator, SchemaError
from traces import HERE,digest
from evidence_run import write_rows,save

P=HERE/'inputs'/'schema'/'validation'/'tests'
OUT=HERE/'results'/'public_rules';OUT.mkdir(exist_ok=True,parents=True)
FAMILIES=['unevaluatedItems','unevaluatedProperties','prefixItems','dependentRequired','dependentSchemas','minContains','maxContains']
def allowed(obj,version):
    for s in str(obj.get('compatibility','')).split(','):
        if not s:continue
        if s.startswith('<='):ok=version<=int(s[2:])
        elif s.startswith('='):ok=version==int(s[1:])
        else:ok=version>=int(s)
        if not ok:return False
    return True
def nodes(x,p=()):
    if not isinstance(x,dict):return
    yield p,x
    for k,v in x.items():
        if k in ('properties','patternProperties','dependentSchemas','$defs','definitions') and isinstance(v,dict):
            for name,y in v.items():yield from nodes(y,p+(k,name))
        elif k in ('prefixItems','oneOf','anyOf','allOf') and isinstance(v,list):
            for i,y in enumerate(v):yield from nodes(y,p+(k,i))
        elif k in ('items','contains','additionalProperties','unevaluatedItems','unevaluatedProperties','if','then','else','not','propertyNames'):
            yield from nodes(v,p+(k,))
def replace(s,p,d):
    if not p:return d
    t=copy.deepcopy(s);x=t
    for k in p[:-1]:x=x[k]
    x[p[-1]]=d;return t
def variants(s,hidden):
    done=set()
    for p,d in nodes(s):
        for k in set(d)&set(FAMILIES):
            v=d[k];base={i:x for i,x in d.items() if i!=k};alts=[]
            if not hidden:
                alts.append(('omit',base))
                if isinstance(v,dict) and v:alts.extend(('remove_entry_'+str(j),dict(d,**{k:{x:y for x,y in v.items() if x!=j}})) for j in v)
                if isinstance(v,list) and len(v)>1:alts.append(('truncate',dict(d,**{k:v[:1]})))
            elif k in ('unevaluatedItems','unevaluatedProperties'):
                local='items' if k=='unevaluatedItems' else 'additionalProperties'
                alts.append(('evaluate_only_local',dict(base,**{local:v})))
                alts.append(('evaluated_scope_intersection',{'allOf':[base,{k:v}]}))
            elif k=='dependentRequired':
                rev={}
                for src,dsts in v.items():
                    for dst in dsts:rev.setdefault(dst,[]).append(src)
                alts.append(('reverse_trigger',dict(d,**{k:rev})))
                alts.append(('joint_trigger',dict(base,**{'if':{'required':list(v)},'then':{'required':sorted({x for vs in v.values() for x in vs})}})))
            elif k=='dependentSchemas':
                alts.append(('always_apply_dependencies',{'allOf':[base,*v.values()]}))
                alts.append(('apply_to_trigger_value',dict(base,properties={**base.get('properties',{}),**v})))
            elif k=='prefixItems':
                if len(v)>1:alts.append(('rotate_tuple_positions',dict(d,**{k:v[1:]+v[:1]})))
                alts.append(('use_last_prefix_for_tail',dict(d,items=v[-1])))
            elif k in ('minContains','maxContains'):
                other='minContains' if k=='maxContains' else 'maxContains'
                alts.append(('swap_count_direction',dict(base,**{other:v})))
                alts.append(('force_exact_cardinality',dict(d,**{other:v})))
            for tag,mut in alts:
                result=replace(s,p,mut);h=digest(result)
                if h==digest(s) or h in done:continue
                try:Validator.check_schema(result)
                except SchemaError:continue
                done.add(h);yield (k,tag,str(p)),result
def load():
    old=set();raw=[]
    for f in sorted(P.glob('*.json')):
        top=json.loads(f.read_text())
        for g in top['tests']:
            if not isinstance(g.get('schema'),(dict,bool)):continue
            v7=allowed(top,7) and allowed(g,7)
            for t in g['tests']:
                if v7 and allowed(t,7):old.add(digest([g['schema'],t['data']]))
            if not (allowed(top,2020) and allowed(g,2020)):continue
            keys=set(k for _,d in nodes(g['schema']) for k in d)
            if keys&{'$ref','$dynamicRef','$recursiveRef','format','$dynamicAnchor','$recursiveAnchor'}:continue
            fam=[k for k in FAMILIES if k in keys]
            if not fam:continue
            for t in g['tests']:
                if allowed(t,2020):raw.append((fam[0],g['schema'],t))
    cases={};labels={};removed=collections.Counter()
    for fam,s,t in raw:
        canon=digest([s,t['data']]);key=digest(['2020-12',s,t['data']])
        if canon in old:removed['shared_draft7']+=1;continue
        if key in cases:
            assert labels[key]==bool(t['valid']);removed['duplicate']+=1;continue
        cases[key]=(fam,s,t['data']);labels[key]=bool(t['valid'])
    return cases,labels,dict(removed)
def main():
    cases,truth,removed=load();sgroups=collections.defaultdict(list)
    for k,(f,s,x) in cases.items():sgroups[digest(s)].append(k)
    features={};pred={};family={k:c[0] for k,c in cases.items()};direction={}
    for group,ids in sgroups.items():
        s=cases[ids[0]][1];v=Validator(s);alt=[((group,str(mid)),Validator(m)) for mid,m in variants(s,False)]
        for k in ids:
            x=cases[k][2];y=v.is_valid(x);pred[k]=y;features[k]={i for i,m in alt if m.is_valid(x)!=y};direction[k]=int(y)
    ids=list(cases);size={k:len(json.dumps(cases[k][2],sort_keys=True)) for k in ids}
    def order(mode):
        covered=set();selected=[];have=set();fc=collections.Counter();dc=collections.Counter()
        pairs=[]
        if mode=='paired':
            for group,keys in sgroups.items():
                for a,b in itertools.combinations(keys,2):
                    if pred[a]==pred[b] and features[a]!=features[b]:pairs.append((a,b,features[a]^features[b]))
        while len(selected)<min(100,len(ids)):
            if mode=='paired':
                valid=[(len(ft-covered)/len([k for k in (a,b) if k not in have]),-(size[a]+size[b]),a,b,ft) for a,b,ft in pairs if (a not in have or b not in have) and (ft-covered) and len(selected)+int(a not in have)+int(b not in have)<=100]
                if valid:
                    _,_,a,b,ft=max(valid,key=lambda z:z[:4])
                    for k in (a,b):
                        if k not in have:selected.append(k);have.add(k)
                    covered|=ft;continue
            def score(k):
                gain=len(features[k]-covered)
                if mode=='direction_family':
                    gain=(gain+.5)*(1/(1+fc[family[k]])+1/(1+dc[direction[k]]))/2
                return gain,-size[k],digest(['tie',k])
            k=max((k for k in ids if k not in have),key=score);selected.append(k);have.add(k);covered|=features[k];fc[family[k]]+=1;dc[direction[k]]+=1
        return selected
    ranks={m:[order(m)] for m in ('mutation','paired','direction_family')};both=[]
    for a,b in zip(ranks['mutation'][0],ranks['paired'][0]):
        for k in (a,b):
            if k not in both:both.append(k)
    ranks['interleave']=[both[:100]];ranks['random']=[];ranks['stratified']=[]
    for i in range(256):
        rng=random.Random(4650+i);z=ids.copy();rng.shuffle(z);ranks['random'].append(z[:100])
        bins=collections.defaultdict(list)
        for k in z:bins[(family[k],type(cases[k][2]).__name__)].append(k)
        selected=[]
        while bins and len(selected)<100:
            keys=list(bins);rng.shuffle(keys)
            for key in keys:
                if len(selected)>=100:break
                selected.append(bins[key].pop())
                if not bins[key]:del bins[key]
        ranks['stratified'].append(selected)
    frozen=HERE/'freeze'/'external_rule_ranks.json';save(frozen,ranks)
    # No hidden-mutant or publisher answer is used by any selector.
    node_input=[{'id':k,'schema':cases[k][1],'value':cases[k][2]} for k in ids]
    nodecode="""const fs=require('fs');const A=require(process.argv[1]);const ajv=new A({strict:false,validateFormats:false,addUsedSchema:false,allErrors:true});const by=new Map();let out={};for(const d of JSON.parse(fs.readFileSync(0,'utf8'))){let s=JSON.stringify(d.schema);try{if(!by.has(s))by.set(s,ajv.compile(d.schema));out[d.id]=by.get(s)(d.value);}catch(e){out[d.id]=String(e.message);}}console.log(JSON.stringify(out));"""
    second=json.loads(subprocess.run(['node','-e',nodecode,str(HERE.parent/'benchmark_v4_runtime/node/node_modules/ajv/dist/2020.js')],input=json.dumps(node_input),text=True,capture_output=True,check=True).stdout)
    hit={k:set() for k in ids};mutants={};normal=[]
    for group,ks in sgroups.items():
        s=cases[ks[0]][1];sur={(digest(m)) for _,m in variants(s,False)}
        for code,m in variants(s,True):
            if digest(m) in sur:continue
            mid=group+'/'+digest(m);v=Validator(m);det=set()
            for k in ks:
                if v.is_valid(cases[k][2])!=truth[k]:hit[k].add(mid);det.add(k)
            mutants[mid]={'family':family[ks[0]],'operation':str(code),'cases':sorted(det),'directions':sorted({'false_reject' if truth[k] else 'false_accept' for k in det})}
        for k in ks:normal.append(dict(case=k,family=family[k],expected=truth[k],python=pred[k],ajv=second[k]))
    save(OUT/'mutants.json',mutants);write_rows(OUT/'official_case_checks.csv',normal)
    rows=[];familyrows=[];permethod={}
    for m,orders in ranks.items():
        for budget in [25,50,100]:
            results=[set().union(*(hit[k] for k in rank[:budget])) for rank in orders]
            rows.append(dict(method=m,budget=budget,n_rep=len(orders),mean_detected=float(np.mean([len(v) for v in results])),min_detected=min(map(len,results)),max_detected=max(map(len,results))))
            if budget==100:
                permethod[m]=results
                for f in sorted(set(family.values())):
                    familyrows.append(dict(method=m,family=f,mean_detected=float(np.mean([sum(mutants[x]['family']==f for x in rr) for rr in results]))))
    fam=sorted(set(family.values()));v=np.array([sum(mutants[x]['family']==f for x in permethod['direction_family'][0])-sum(mutants[x]['family']==f for x in permethod['mutation'][0]) for f in fam])
    rng=np.random.default_rng(20261122);draw=v[rng.integers(0,len(v),(10000,len(v)))].sum(1)
    summary=dict(cases=len(cases),schemas=len(sgroups),families=fam,removed=removed,hidden=len(mutants),detectable=sum(bool(x['cases']) for x in mutants.values()),python_wrong=sum(not(r['python']==r['expected']) for r in normal),ajv_wrong=sum(isinstance(r['ajv'],bool) and r['ajv']!=r['expected'] for r in normal),ajv_unsupported=sum(not isinstance(r['ajv'],bool) for r in normal),shared_wrong=sum(r['python']!=r['expected'] and isinstance(r['ajv'],bool) and r['ajv']!=r['expected'] for r in normal),delta_at_100=v.sum(),family_bootstrap_ci95=np.quantile(draw,[.025,.975]).tolist(),direction_counts={m:{di:sum(di in mutants[x]['directions'] for x in groups[0]) for di in ('false_accept','false_reject')} for m,groups in permethod.items() if len(groups)==1},rank_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
    write_rows(OUT/'methods.csv',rows);write_rows(OUT/'family.csv',familyrows);save(OUT/'summary.json',summary);print(summary)
if __name__=='__main__':main()
