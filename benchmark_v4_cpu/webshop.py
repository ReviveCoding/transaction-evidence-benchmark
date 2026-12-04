"""Rank public WebShop action turns without using the annotations in the ranker."""
import collections
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from traces import HERE,digest
from evidence_run import write_rows,save

P=HERE/'inputs'/'webshop';OUT=HERE/'results'/'webshop';OUT.mkdir(parents=True,exist_ok=True)
# The single sample inspected for schema mapping and all sibling instances are kept out of evaluation.
INSPECTED='GPT-4o_004_chat_b000_t00_e03-21a3a421'
VERB=re.compile(r'(?:click|search)\[([^\]]+)\]',re.I)
def act(t):
    a=re.findall(r'<action>(.*?)</action>',t,re.I|re.S)
    z=VERB.search(a[-1] if a else t);return (z.group(0).lower(),z.group(1).lower()) if z else ('','')
def tokens(s):return set(re.findall(r'[a-z0-9]+',s.lower()))
def rank(messages):
    candidate=[m for m in messages if m.get('judgable') and m['role']=='assistant'];allids=[m['step'] for m in candidate]
    if not candidate:return {}
    # Preserve the original fixed airline lexical policy-cue features; also publish a WebShop-adapted rule.
    text0=messages[0]['content'].split('Your current observation')[0].lower();tx=tokens(text0)
    actions={m['step']:act(m['content']) for m in candidate};state='search';states={};last={};parents={};bad={};cues={};frozen_cue={};current=None
    for j,m in enumerate(messages):
        if m['step'] not in actions:continue
        step=m['step'];cmd,arg=actions[step];before=messages[max(j-1,0)]['content'].lower()
        after=messages[min(j+1,len(messages)-1)]['content'].lower()
        inputs=set(x.group(0).lower() for x in VERB.finditer(before.partition('admissible actions')[-1]))
        is_search=cmd.startswith('search');is_asin=bool(re.fullmatch(r'b[0-9a-z]{9}',arg));buy='buy now' in arg
        err=bool(re.search(r'invalid action|not a valid action|no results|nothing happens',after.split('Please begin')[0],re.I))
        repeat=last.get((state,cmd));parents[step]=[x for x in (current,repeat) if x is not None]
        states[step]=state;bad[step]=3*int(err)+2*int(not is_search and cmd not in inputs and bool(inputs))+int(repeat is not None)+int(not cmd)
        if buy:
            desired={x for x in tx if x in {'small','large','medium','blue','green','black','red','white','yellow','pink','brown'}}
            chosen={v for sid,(_,v) in actions.items() if sid<step and states.get(sid)==state}
            bad[step]+=2*bool(desired and not (desired&chosen))
        if is_search:state='query:'+arg;current=step
        elif is_asin:state=arg;current=step
        elif 'back to search' in arg:state='search';current=step
        elif arg not in ('next >','< prev'):current=step
        last[states[step],cmd]=step
        cues[step]=3*buy+2*int(err)+int(is_asin)
        frozen_cue[step]=2*bool(re.search(r"cancel|refund|certificate|compensat|not eligible|unfortunately|cannot|can't|unable",m['content'],re.I))
    # Back-propagate unresolved anomalies to preceding actions on the same object or search path.
    score={s:float(v) for s,v in bad.items()}
    for step in allids:
        for parent in set(parents[step]):
            if parent<step and (states[parent]==states[step] or parent==parents[step][0]):score[parent]+=.6*bad[step]
    endings=[s for s in allids if 'buy now' in actions[s][1]]
    if not endings:
        for s in allids:
            if bad[s] and not any(states[k]==states[s] and 'buy now' in actions[k][1] for k in allids if k>s):score[s]+=.5
    def desc(scores):return sorted(allids,key=lambda s:(-scores[s],s))
    return {'last':allids[::-1],'first_mutation':sorted(allids,key=lambda s:('buy now' not in actions[s][1],s)),'policy_cue_frozen':desc(frozen_cue),'policy_cue_webshop':desc(cues),'unresolved_dependencies':desc(score)}
def main():
    read={p.stem:json.loads(p.read_text()) for p in sorted(P.glob('*.json'))}
    canon=lambda d:' '.join(d['metadata']['task_description'].lower().split())
    exposed=canon(read[INSPECTED]);ranks={};groups={};seen=set();excluded={}
    for k,d in read.items():
        prompt=canon(d);gh=digest(prompt);h=digest([(m['role'],m['content']) for m in d['messages']])
        if prompt==exposed or h in seen:excluded[k]='inspected_task_family' if prompt==exposed else 'duplicate_trajectory';continue
        seen.add(h);groups[k]=gh;ranks[k]=rank(d['messages'])
    lock=HERE/'freeze'/'webshop_rankings.json';save(lock,ranks)
    rows=[]
    for k,methods in ranks.items():
        y=read[k]['metadata']['annotation']['critical_error_step']
        if not methods or y not in next(iter(methods.values())):excluded[k]='gold_not_mapped_to_judgable_action';continue
        for m,r in methods.items():
            rows.append(dict(id=k,task=groups[k],method=m,n=len(r),rank=r.index(y)+1,gold=y))
    write_rows(OUT/'ranks.csv',rows)
    summary=[]
    for s,fn in [('all',lambda n:True),('1-10',lambda n:n<=10),('11-20',lambda n:10<n<=20),('21+',lambda n:n>=21)]:
        for m in next(iter(ranks.values())):
            obs=[r for r in rows if r['method']==m and fn(r['n'])];summary.append(dict(slice=s,method=m,n=len(obs),tasks=len(set(r['task'] for r in obs)),top1=sum(r['rank']<=1 for r in obs),top3=sum(r['rank']<=3 for r in obs)))
    write_rows(OUT/'methods.csv',summary);comparisons=[]
    for label,fn in [('all',lambda n:True),('21+',lambda n:n>=21)]:
        for base in ['first_mutation','last','policy_cue_frozen','policy_cue_webshop']:
            grouped=collections.defaultdict(lambda:[0,0]);current={r['id']:r for r in rows if r['method']=='unresolved_dependencies' and fn(r['n'])}
            for r in rows:
                if r['method']!=base or r['id'] not in current:continue
                v=grouped[r['task']];v[0]+=int(current[r['id']]['rank']<=3)-int(r['rank']<=3);v[1]+=1
            if grouped:
                arr=np.array(list(grouped.values()));rng=np.random.default_rng(20261122);bs=arr[rng.integers(0,len(arr),(10000,len(arr)))].sum(axis=1);ci=np.quantile(bs[:,0]/bs[:,1],[.025,.975]).tolist()
            else:ci=[None,None]
            comparisons.append(dict(slice=label,reference=base,n=len(current),groups=len(grouped),delta=(sum(v[0] for v in grouped.values())/len(current) if current else None),cluster_ci95=ci))
    save(OUT/'summary.json',{'source_trajectories':len(read),'excluded':excluded,'eligible':len({r['id'] for r in rows}),'comparisons':comparisons,'ranks_sha256':hashlib.sha256(lock.read_bytes()).hexdigest()})
    print(summary)
if __name__=='__main__':main()
