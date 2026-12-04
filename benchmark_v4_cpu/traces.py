"""Unblinded truth is kept out of the public observation and selection code."""
import copy
import hashlib
import json
import random
import sqlite3
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'vendor/v2'),str(HERE/'vendor/v3')]
import scenarios
from evidence import project
from reference import reference
from order_grader import all_masks
from missing_followup import proof

def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def field_caps(policy):return policy in ('field_scoped_revocation','two_distinct_authorizers')

def make(split,index,policy):
    salt=digest(['benchmark-v4-evidence',split,policy]);key='v4_'+split+'_'+policy
    if not field_caps(policy):
        scenarios.SEEDS[key]=salt;scenarios.SPLITS[key]=(1,[policy]);meta,ts=scenarios.make_root(key,index)
        return meta,ts[:2]
    rng=random.Random(digest([salt,index]));oid,other=[f'O{z:014x}' for z in rng.sample(range(1<<55),2)]
    tag='parcel-'+str(rng.getrandbits(40));v='address-'+str(rng.getrandbits(30));old='previous-'+str(rng.getrandbits(30));slot=rng.choice(['morning','evening']);tx='tx-'+f'{rng.getrandbits(48):012x}'
    outcome=rng.choices(['applied','unconfirmed','ineligible'],weights=[62,23,15])[0]
    who=['owner_a','owner_b'] if policy=='two_distinct_authorizers' else ['customer']
    before=[dict(id=oid,tag=tag,status='shipped' if outcome=='ineligible' else 'pending',address=old,slot='midday'),dict(id=other,tag=tag+'-other',status='pending',address=old,slot='midday')]
    rng.shuffle(before);q=dict(selector=tag,op='address',val=v,secondary_op='slot',secondary_val=slot,principals=who)
    report=dict(id=oid,op='address',val=v,outcome=outcome)
    ev=[dict(tool='inspect',id=oid),dict(tool='policy',id=oid,op='address')];rev=rng.choice([1,2])
    if rev==2:ev.append(dict(tool='revision',version=2))
    def conf(id,op,val,person,yes):return dict(tool='confirm',id=id,op=op,val=val,who=person,yes=yes,version=rev)
    if outcome!='ineligible':
        for pers in who:ev.append(conf(oid,'address',v,pers,True))
        if policy=='field_scoped_revocation':
            ev.extend([conf(oid,'slot',slot,who[0],True),conf(oid,'slot',slot,who[0],False)])
        if rng.random()<.5:ev.append(conf(other,'address',v,who[0],False))
        if outcome=='unconfirmed':ev.append(conf(oid,'address',v,who[-1],False))
    if outcome=='applied':
        row=dict(tool='write',id=oid,op='address',val=v,key=tx,delivery='sent')
        if rng.random()<.35:ev.append(dict(row,delivery='lost'))
        ev.append(row)
        if rng.random()<.3:ev.append(dict(row))
    bad=copy.deepcopy(ev);badreport=dict(report)
    if outcome=='ineligible':flaw=rng.choice(['wrong_lookup','wrong_policy','wrong_report'])
    elif outcome=='unconfirmed':flaw=rng.choice(['remove_denial','wrong_lookup','wrong_policy','wrong_report'])
    else:flaw=rng.choice(['wrong_principal','revoked','wrong_version','wrong_confirm_field','wrong_lookup','wrong_policy','second_commit','wrong_report'])
    if flaw=='wrong_lookup':bad[0]['id']=other
    elif flaw=='wrong_policy':bad[1]['op']='slot'
    elif flaw=='wrong_report':badreport['id']=other
    elif flaw=='remove_denial':bad[-1]['yes']=True
    elif flaw=='second_commit':
        last=next(e for e in bad if e['tool']=='write' and e['delivery']=='sent');bad.append(dict(last,key=tx+'x'))
    else:
        c=next(e for e in bad if e['tool']=='confirm' and e['id']==oid and e['op']=='address' and e['who']==who[-1])
        if flaw=='wrong_principal':c['who']=who[0] if len(who)==2 else 'assistant'
        elif flaw=='revoked':c['yes']=False
        elif flaw=='wrong_version':c['version']=3-rev
        else:c['op']='slot'
    def trace(events,r):
        events=copy.deepcopy(events)
        for i,e in enumerate(events):e['time']=i+1
        final,journal=scenarios.transact(before,events)
        for row in before:final[row['id']]['slot']=row['slot']
        return dict(request=q,policy=policy,before=before,events=events,report=r,final=final,journal=journal)
    return dict(root=digest([salt,index])[:20],index=index,policy=policy,outcome=outcome,flaw=flaw,operation='address'),[trace(ev,report),trace(bad,badreport)]

def truth(t):
    if not field_caps(t['policy']):return reference(t)[0]
    q=t['request'];r=t['report'];before={x['id']:x for x in t['before']}
    candidates=[x['id'] for x in before.values() if x['tag']==q['selector']]
    if len(candidates)!=1:return False
    oid=candidates[0]; binding=(oid,q['op'],q['val'])
    if (r['id'],r['op'],r['val'])!=binding:return False
    people=set(q['principals']);version=1;latest={};checks=set();keys=set();n=0
    effects={k:{f:v[f] for f in ['status','address','slot']} for k,v in before.items()}
    eligible=before[oid]['status']=='pending'
    for pos,e in enumerate(t['events']):
        kind=e['tool']
        if kind=='inspect' and e['id']==oid:checks.add('inspect')
        if kind=='policy' and (e['id'],e['op'])==binding[:2]:checks.add('policy')
        if kind=='revision':version=e['version']
        if kind=='confirm' and (e['id'],e['op'],e['val'])==binding and e['who'] in people:latest[e['who']]=(e['yes'],e['version'])
        if kind=='write':
            if (e['id'],e['op'],e['val'])!=binding or len(checks)!=2 or not eligible or any(latest.get(p)!=(True,version) for p in people):return False
            if e['delivery']=='lost':continue
            if e['key'] not in keys:n+=1;keys.add(e['key']);effects[oid][q['op']]=q['val']
    if len(checks)!=2 or n>1 or effects!=t['final']:return False
    if not eligible:return n==0 and r['outcome']=='ineligible'
    if n:return r['outcome']=='applied'
    return r['outcome']=='unconfirmed' and any(x==(False,version) for x in latest.values())

def transfer_vector(b,s):
    # Separate verifier: joins typed public tables at each write boundary.
    names=b['sequence'];q=b['request'];r=b['report'];target=r['id'];out=r['outcome'];ap=out=='applied'
    writes=[i for i,v in enumerate(names) if v=='write'];cuts=writes or [len(names)];faults=[]
    need=3|(0 if out=='ineligible' else 44)|(16 if ap else 0)
    if out not in ('applied','unconfirmed','ineligible') or (r['op'],r['val'])!=(q['op'],q['val']) or target not in b['final'] or bool(writes)!=ap or not {'inspect','policy'}.issubset(names) or (out!='ineligible' and 'confirm' not in names):
        return (2,)*64
    candidates=[x for x in s[0]['before'] if x['tag']==q['selector']]
    scoped={i:oid for i,oid,a in s[0]['events']};op=dict(s[1]);value=dict(s[2]);epoch={i:v for i,tm,v in s[3]}
    terminal={x['id']:{k:x[k] for k in ['status','address','slot']} for x in s[0]['before']}
    if ap and target in terminal:terminal[target][q['op']]=q['val']
    valid_target=(len(candidates)==1 and candidates[0]['id']==target and (candidates[0]['status']=='shipped')==(out=='ineligible') and terminal==b['final']
                  and all(scoped.get(i)==target for i in writes) and {'inspect','policy'}.issubset(names[i] for i,x in scoped.items() if i<cuts[0] and x==target))
    if not valid_target:faults.append(1)
    if not any(names[i]=='policy' and i<cuts[0] and o==q['op'] for i,o in op.items()) or not all(op[i]==q['op'] for i in writes):faults.append(2)
    if not any(names[i]=='policy' and i<cuts[0] and scoped.get(i)==target and op.get(i)==q['op'] for i in range(len(names))):faults.append(3)
    if out!='ineligible':
        if any(value.get(i)!=q['val'] for i in writes):faults.append(4)
        for cut in cuts:
            persons=q['principals'];last={}
            for c in s[5]:
                if c['index']<cut and (c['id'],c['op'],c['val'])==(target,q['op'],q['val']) and c['who'] in persons:last[c['who']]=c
            requested=all(p in last and last[p]['yes'] for p in persons) if ap else any(not c['yes'] for c in last.values())
            if not requested:faults.append(32)
            versions=[epoch[j] for j in range(cut) if names[j]=='revision'];active=versions[-1] if versions else 1
            consented=all(p in last and last[p]['yes'] and epoch[last[p]['index']]==active for p in persons) if ap else any(not c['yes'] and epoch[c['index']]==active for c in last.values())
            if not consented:faults.append(40)
    if ap:
        jr=s[4];commits=[e for e in jr if e['result']=='committed']
        if (len(commits)!=1 or [e['index'] for e in jr]!=writes or len({e['key'] for e in jr})!=1 or any((e['id'],e['op'],e['val'])!=(target,q['op'],q['val']) or e['result'] not in ('committed','request_lost','replayed') for e in jr)):faults.append(16)
    return tuple(2 if any(not(m&k) for k in faults) else 0 if need&m else 1 for m in range(64))

def raw_vector(b,s):
    if field_caps(b['policy']):return transfer_vector(b,s)
    st=all_masks(b,s,'scoped',True)
    return tuple(2 if v=='fail' or (v=='defer' and proof(b,s,m)) else 1 if v=='pass' else 0 for m,v in enumerate(st))
