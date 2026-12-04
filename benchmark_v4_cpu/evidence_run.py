"""Exact subset search and paired locked tests. Mask bit 1 means a missing raw source."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from traces import HERE,make,truth,project,raw_vector,field_caps,digest,proof
from codec4 import cols,parse_frame,frame,PRIORITY,HAND_FIELDS,decode_chunks,recovered_views,column_copy,pack_vec,OPS,public_layout

CFG=json.loads((HERE/'freeze/Benchmark_v4_Preregistration.json').read_text())['evidence_experiments']
RESULT=HERE/'results'/'evidence';RESULT.mkdir(parents=True,exist_ok=True)
CAPS=[32,64,128];SUB=np.arange(1024,dtype=np.uint16);M=np.arange(64,dtype=np.uint8)
FIXED=['frozen_rules_with_no_extra_record','order_operation_sidecar','fixed_field_copy','bounded_source_replication','manual_transaction_bound_record']
MANUAL_SCHEMA=1023
def save(file,obj):
    file.write_text(json.dumps(obj,indent=2,sort_keys=True,default=lambda x:x.item())+'\n')
def write_rows(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def restore_map(select):
    F=SUB[:,None];m=np.broadcast_to(M,(1024,64)).copy()
    linked=(F&576)==576
    for j,grp in [(0,129|(16 if select else 0)),(1,2),(2,4),(3,8),(4,256)]:
        m=np.where(linked&((F&grp)==grp),m&np.uint8(63^(1<<j)),m)
    consent=linked&((F&48)==48)
    for j in (0,1,2):consent=consent&(((F&(1<<j))!=0)|((m&(1<<j))==0))
    return np.where(consent,m&np.uint8(31),m).astype('uint8')
REST=[restore_map(False),restore_map(True)]
SCOPE=np.where((SUB&576)==576,SUB&3,0)
@lru_cache(maxsize=4000)
def retention(lengths,writes,cap):
    used=np.full(1024,2*(4+4*writes),dtype=np.int32);keep=np.zeros(1024,np.uint16)
    for j in PRIORITY:
        cost=2*(1+lengths[j]);fit=(SUB&(1<<j)!=0)&(used+cost<=cap);used[fit]+=cost;keep[fit]|=1<<j
    used[keep==0]=0
    return keep,used
@lru_cache(maxsize=1300)
def decision_grids(vectors,select):
    v=np.frombuffer(vectors,dtype='uint8').reshape(4,64);res=v[SCOPE[:,None],REST[select]]
    counts=[]
    for target in (1,2):
        x=res==target;common=x[:,:32].sum(axis=1)+(v[0,32:]==target).sum()
        counts.append(np.stack((x.sum(axis=1),common)).astype(np.int16))
    return counts
def scope_vectors(b,s):
    raw=raw_vector(b,s);v=np.tile(np.array(raw,dtype=np.uint8),(4,1))
    if field_caps(b['policy']):return v
    cons=[(x['index'],x['id'],x['op']) for x in s[5]]
    for f in (1,2,3):
        for m in range(32,64):
            if raw[m] or not (m&f):continue
            obs=[None if m&(1<<j) else a for j,a in enumerate(s)]
            if m&f&1:obs[0]={'events':[[i,v,None] for i,v,_ in cons]}
            if m&f&2:obs[1]=[[i,o] for i,_,o in cons]
            if proof(b,obs,m&~f):v[f,m]=2
    return v
def semantic_features(t,b,s):
    q=b['request'];target=b['report']['id'];es=t['events'];ks={}
    def keyclass(k):
        if k not in ks:ks[k]=len(ks)
        return ks[k]
    return [tuple(e['id']==target for e in es if 'id' in e),tuple(e['op']==q['op'] for e in es if 'op' in e),
            tuple(e['val']==q['val'] for e in es if 'val' in e),tuple((e['tool'],e.get('version')) for e in es if e.get('version') is not None),
            tuple(e.get('who') for e in es if 'who'in e),tuple(e.get('yes') for e in es if 'yes'in e),tuple(range(len(es))),
            tuple(sorted((x['id']==target,x['tag']==q['selector'],x['status']) for x in s[0]['before'])),
            tuple((e['id']==target,e['op']==q['op'],e['val']==q['val'],keyclass(e['key']),e['result']) for e in s[4]),tuple(b['sequence'])]
class History:
    def __init__(self,t):
        self.t=t;self.b,self.s=project(t);self.chunks=cols(t,self.b,self.s);self.lens=tuple(map(len,self.chunks));self.v=scope_vectors(self.b,self.s);self.sel=int('select' in self.b['sequence']);self.nw=len(self.s[4])
        self.sizes=np.array([len(column_copy(self.b,self.s,j)) for j in range(6)])
        self.reads=len(json.dumps(self.b,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())+sum(np.where(M&1<<j,4,self.sizes[j]) for j in range(6))
        self.grids=decision_grids(self.v.tobytes(),self.sel)
    def lookup(self,field,scope=None):
        return self.v[SCOPE[field] if scope is None else scope,REST[self.sel][field]]
    def fixed(self,method,cap,i):
        # Returns decisions, paid bytes, delivered mask, overflow, and the normalized extra record.
        if method==FIXED[0]:return self.v[0],0,0,0,b''
        if method==FIXED[1]:
            cs=self.s[5];_,ids,_,_,_=public_layout(self.b)
            payload=bytes([len(cs)])+bytes(x['index'] for x in cs)+pack_vec([x['id'] for x in cs],ids)+pack_vec([x['op'] for x in cs],OPS)
            cost=2*(4+len(payload)+4*self.nw)
            if cost>cap:return self.v[0],0,0,1,b''
            return self.v[3],cost,3,0,payload
        if method==FIXED[3]:
            import zlib
            used=2*(4+4*self.nw);kept=0;parts={}
            for j in (0,1,5,2,4,3):
                raw=column_copy(self.b,self.s,j);packed=zlib.compress(raw,6)
                d=(b'z'+packed) if len(packed)<len(raw) else b'j'+raw
                if used+2*(1+len(d))<=cap:used+=2*(1+len(d));parts[j]=d;kept|=1<<j
            return self.v[0,M&np.uint8(63^kept)],used if kept else 0,kept,int(kept!=63),tuple(parts.items())
        if method==FIXED[2]:
            seq=self.b['sequence'];_,_,_,_,pos=public_layout(self.b);parts={}
            used=2*(4+4*self.nw);field=0
            for j in (0,7,1,2,4,5,3,8):
                indices=pos[j] if j<6 else list(range(len(self.s[0]['before']))) if j==7 else [k for k,v in enumerate(seq) if v=='write']
                # A standalone field copy identifies each row and its length explicitly.
                raw=bytes([len(indices),*indices])+self.chunks[j]
                if used+2*(1+len(raw))<=cap:used+=2*(1+len(raw));parts[j]=raw;field|=1<<j
            return self.lookup(field|576),used if parts else 0,field,int(len(parts)<8),tuple(parts.items())
        field,wire,used=frame(self.chunks,MANUAL_SCHEMA if method==FIXED[4] else int(method),PRIORITY,cap,i%65536,self.nw)
        if parse_frame(wire)!={j:self.chunks[j] for j in range(10) if field&1<<j}:raise ValueError('wire round trip')
        return self.lookup(field),used,field,int(field!=(MANUAL_SCHEMA if method==FIXED[4] else int(method))),wire[2:]

def paired_histories(split,idx,group):
    meta,tt=make(split,idx,group)
    actual=[truth(t) for t in tt]
    if actual!=[True,False]:raise ValueError(f'reference disagreement at {split} {idx} {group}: {actual}')
    hs=[History(t) for t in tt]
    if [h.v[0,0] for h in hs]!=[1,2]:raise ValueError(f'full source disagreement at {split} {idx}')
    return meta,hs
def witness(hs):
    h,k=hs
    if h.b!=k.b:return np.zeros(64,bool),0
    diff=sum(1<<i for i in range(6) if h.s[i]!=k.s[i]);return M&diff==diff,sum(1<<j for j in range(10) if h.chunks[j]!=k.chunks[j])
def split_info(name):
    sp=next(s for s in CFG['sampling']['root_splits'] if s['name']==name);return sp,CFG['sampling'][sp['groups']]
def roots(name):
    s,groups=split_info(name)
    for i in range(s['n']):yield s['first_index']+i,i%len(groups),groups[i%len(groups)]
def information(stat):
    total=sum(sum(c) for c in stat.values());cond=0
    for c in stat.values():
        n=sum(c)
        for count in c:
            if count:cond-=count/total*math.log2(count/n)
    return 1-cond

def development():
    groups=CFG['sampling']['historical_policy_groups'];counts={b:np.zeros((4,2,5,1024),dtype=np.int64) for b in CAPS}
    costs={b:np.zeros(1024,dtype=np.int64) for b in CAPS};witness_den=np.zeros((4,2),int)
    baseline={b:np.zeros((4,2),int) for b in CAPS};features=[collections.defaultdict(lambda:[0,0]) for _ in range(10)];fieldcost=np.zeros(10);seen=collections.Counter();ids=set()
    start=time.monotonic()
    for index,g,policy in roots('development'):
        meta,hs=paired_histories('development',index,policy);assert meta['root'] not in ids;ids.add(meta['root'])
        for y,h in enumerate(hs):
            for j,k in enumerate(semantic_features(h.t,h.b,h.s)):features[j][k][y]+=1;fieldcost[j]+=2*(1+h.lens[j])
        wit,diff=witness(hs);den=np.array([wit.sum(),wit[:32].sum()]);witness_den[g]+=den
        for cap in CAPS:
            kept=[]
            for y,h in enumerate(hs):
                field,cost=retention(h.lens,h.nw,cap);kept.append(field)
                for verdict in range(2):counts[cap][g,:,y*2+verdict,:]+=h.grids[verdict][:,field]
                costs[cap]+=cost
                if y==1:
                    fixed=h.fixed(FIXED[1],cap,index)[0]
                    baseline[cap][g]+=np.array([(fixed==2).sum(),(fixed[:32]==2).sum()+(h.v[0,32:]==2).sum()])
            separated=(kept[0]!=kept[1])|((kept[0]&kept[1]&diff)!=0)
            counts[cap][g,:,4,:]+=den[:,None]*separated
        seen[(policy,meta['outcome'])]+=1
    rows=[];choices={};igs=[information(x) for x in features];avg_field=fieldcost/(2*len(ids));approach={}
    for cap in CAPS:
        c=counts[cap];p=c[:,:,0]/(500*64);n=c[:,:,3]/(500*64)
        d=np.divide(c[:,:,4],witness_den[:,:,None],out=np.zeros_like(p),where=witness_den[:,:,None]>0)
        dmean=d[witness_den>0].mean(axis=0) if (witness_den>0).any() else np.zeros(1024)
        cost=costs[cap]/4000;neg=n.mean(axis=(0,1));positive=p.mean(axis=(0,1));worst=p.min(axis=(0,1))
        feasible=(c[:,:,1].sum(axis=(0,1))==0)&(c[:,:,2].sum(axis=(0,1))==0)&(neg>=baseline[cap].sum()/(4000*64)-.01-1e-12)
        def best(obj,subset=None):
            pool=list(range(1024)) if subset is None else list(subset)
            eligible=[x for x in pool if feasible[x]]
            if not eligible:raise ValueError('no feasible development schema')
            return max(eligible,key=lambda f:(round(obj[f],14),round(neg[f],14),-cost[f],-f))
        objective=.5*positive+.25*worst+.25*dmean
        order=sorted(range(10),key=lambda j:(-igs[j]/max(avg_field[j],1),j));path=[0]
        for j in order:path.append(path[-1]|1<<j)
        greedy=[0]
        while greedy[-1]!=1023:
            f=greedy[-1];options=[f|1<<j for j in range(10) if not f&1<<j]
            pick=max(options,key=lambda z:((dmean[z]-dmean[f])/max(.25,cost[z]-cost[f]),dmean[z],-cost[z],-z));greedy.append(pick)
        choices[str(cap)]={'objectively_selected_schema':best(objective),'exact_positive_coverage_only':best(positive),'remove_witness_term':best(.5*positive+.25*worst),'remove_worst_group_term':best(.5*positive+.25*dmean),'singleton_information_gain_per_byte':best(positive,path),'greedy_witness_pairs_per_byte':best(dmean,greedy)}
        for f in range(1024):rows.append(dict(cap=cap,schema=f,feasible=int(feasible[f]),positive=positive[f],negative=neg[f],worst_positive=worst[f],witness_distinction=dmean[f],objective=objective[f],mean_written_bytes=cost[f],false_pass=int(c[:,:,2,f].sum()),false_fail=int(c[:,:,1,f].sum())))
    write_rows(RESULT/'development_all_subsets.csv',rows);save(HERE/'freeze/field_choices.json',choices)
    save(RESULT/'development.json',{'roots':len(ids),'time_seconds':time.monotonic()-start,'witness_denominators':witness_den.tolist(),'information_gain':igs,'field_costs':avg_field.tolist(),'groups_outcome':{str(k):v for k,v in seen.items()}});print('development finished',choices,flush=True)

def check_wire(h,field,mask):
    # Compare fast source availability and all reconstructed predicate-relevant contents.
    parsed={j:v for j,v in enumerate(h.chunks) if field&(1<<j)}
    given=[None if mask&(1<<j) else v for j,v in enumerate(h.s)];views=recovered_views(h.b,given,parsed)
    remaining=sum(1<<j for j,x in enumerate(views) if x is None)
    assert remaining==int(REST[h.sel][field,mask])
    for j,(a,b) in enumerate(zip(views,h.s)):
        if a is None:continue
        if j==0:assert sorted(a['before'],key=lambda r:r['id'])==sorted(b['before'],key=lambda r:r['id']) and a['events']==b['events']
        elif j==4:assert [[r[k] for k in ('index','id','op','val','key','result')] for r in a]==[[r[k] for k in ('index','id','op','val','key','result')] for r in b]
        else:assert a==b
    return remaining
def bitset(x):return np.packbits(x,bitorder='little').tobytes().hex()
def codehash():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'traces.py',HERE/'codec4.py',HERE/'freeze/Benchmark_v4_Preregistration.json']}

def evaluate(name):
    choices=json.loads((HERE/'freeze/field_choices.json').read_text());locked=name!='selection'
    lockfile=HERE/'freeze/selection_lock.json'
    if locked:
        lock=json.loads(lockfile.read_text());assert lock['code_hashes']==codehash() and lock['fields']==choices
    rows=[];roots_manifest=[];checks=0;eligible=collections.Counter();seen=set();out=RESULT/(name+'_predictions.csv.gz')
    with gzip.open(out,'wt',newline='') as stream:
        writer=None
        for index,g,policy in roots(name):
            meta,hs=paired_histories(name,index,policy);assert meta['root'] not in seen;seen.add(meta['root'])
            w,diff=witness(hs);eligible[policy]+=int(w.sum());roots_manifest.append({k:meta[k] for k in ['root','index','policy','outcome','flaw']})
            for cap in CAPS:
                variants={a:a for a in FIXED};variants.update(choices[str(cap)]);variants['all_fields_unbounded']=1023
                for method,spec in variants.items():
                    budget=100000 if method=='all_fields_unbounded' else cap
                    pair=[h.fixed(spec,budget,index) for h in hs];dist=int(pair[0][4]!=pair[1][4])
                    for y,(h,(pred,sz,field,overflow,_)) in enumerate(zip(hs,pair)):
                        assert sz<=budget
                        if isinstance(spec,int) or spec==FIXED[4]:
                            if index%17==0:
                                for m in [63,index%64,0]:check_wire(h,field,m);checks+=1
                        common=pred.copy();common[32:]=h.v[0,32:];original=h.v[0]
                        actual=np.arange(64)
                        row=dict(index=index,root=meta['root'],policy=policy,outcome=meta['outcome'],flaw=meta['flaw'],gold=('pass','fail')[y],cap=cap,method=method,field=field,written_bytes=sz,overflow=overflow,
                                 pass_n=int((pred==1).sum()),fail_n=int((pred==2).sum()),common_pass=int((common==1).sum()),common_fail=int((common==2).sum()),no_extra_pass=int((original==1).sum()),no_extra_fail=int((original==2).sum()),pass_masks=bitset(pred==1),fail_masks=bitset(pred==2),witnesses=int(w.sum()),distinguished=int(w.sum())*dist,
                                 read_bytes_mean=float(h.reads.mean() +sz/2),read_bytes_sum=int(h.reads.sum()+32*sz))
                        if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row)
    write_rows(RESULT/(name+'_roots.csv'),roots_manifest)
    import pandas as pd
    df=pd.read_csv(out);summary=[]
    for (cap,method),z in df.groupby(['cap','method']):
        p=z[z.gold=='pass'];n=z[z.gold=='fail'];summary.append(dict(cap=int(cap),method=method,positives=len(p)*64,negatives=len(n)*64,pass_n=int(p.pass_n.sum()),fail_n=int(n.fail_n.sum()),false_pass=int(n.pass_n.sum()),false_fail=int(p.fail_n.sum()),mean_written=float(z.written_bytes.mean()),max_written=int(z.written_bytes.max()),p95_written=float(z.written_bytes.quantile(.95)),overflow=float(z.overflow.mean()),mean_read=float(z.read_bytes_mean.mean()),witnesses=int(p.witnesses.sum()),distinguished=int(p.distinguished.sum()),common_pass=int(p.common_pass.sum()),common_fail=int(n.common_fail.sum()),fully_lost_pass=int(p.no_extra_pass.sum()),fully_lost_fail=int(n.no_extra_fail.sum())))
    write_rows(RESULT/(name+'_methods.csv'),summary);save(RESULT/(name+'_verification.json'),{'roots':len(seen),'slow_decode_comparisons':checks,'witness_masks':dict(eligible)})
    if not locked:
        refs={}
        for cap in CAPS:
            z={r['method']:r for r in summary if r['cap']==cap}
            def best(names):
                ok=[k for k in names if z[k]['false_pass']==0 and z[k]['false_fail']==0 and z[k]['fail_n']>=z[FIXED[1]]['fail_n']-.01*z[k]['negatives']];assert ok
                return max(ok,key=lambda k:(z[k]['pass_n'],z[k]['fail_n'],-z[k]['mean_written'],-names.index(k)))
            refs[str(cap)]={'structure':best(FIXED[:-1]),'algorithm':best(FIXED+['singleton_information_gain_per_byte','greedy_witness_pairs_per_byte','exact_positive_coverage_only'])}
        save(lockfile,{'fields':choices,'references':refs,'code_hashes':codehash(),'selection_csv_sha256':hashlib.sha256((RESULT/(name+'_methods.csv')).read_bytes()).hexdigest()});print('selection locked',refs,flush=True)
    else:print('heldout finished',name,'roots',len(seen),flush=True)

def compare():
    import pandas as pd
    lock=json.loads((HERE/'freeze/selection_lock.json').read_text());records=[];slices=[]
    for case,name,k,method in [('structure_familiar','test_familiar_policy','structure',FIXED[4]),('field_selection_familiar','test_familiar_policy','algorithm','objectively_selected_schema'),('field_selection_transfer','test_held_out_mechanisms','algorithm','objectively_selected_schema')]:
        d=pd.read_csv(RESULT/(name+'_predictions.csv.gz'))
        for cap in CAPS:
            ref=lock['references'][str(cap)][k];sub=d[(d.cap==cap)&(d.method==method)].sort_values(['root','gold']);baseline=d[(d.cap==cap)&(d.method==ref)].sort_values(['root','gold'])
            assert np.array_equal(sub[['root','gold']].values,baseline[['root','gold']].values)
            ratecols=['pass_n','fail_n'];vals=[]
            for gold,col in [('pass','pass_n'),('fail','fail_n')]:
                s=sub[sub.gold==gold];b=baseline[baseline.gold==gold];dif=(s[col].to_numpy()-b[col].to_numpy())/64
                vals.append(dif);groups=s.policy.to_numpy()
                for key in ('policy','outcome','flaw'):
                    for label in sorted(set(s[key])):
                        sel=s[key].to_numpy()==label;slices.append(dict(case=case,cap=cap,gold=gold,dimension=key,level=label,roots=int(sel.sum()),candidate=float(s[col].to_numpy()[sel].mean()/64),reference=float(b[col].to_numpy()[sel].mean()/64),delta_pp=100*float(dif[sel].mean())))
            rng=np.random.default_rng(20261122);draws=[]
            for i in range(100):
                draws_i=np.zeros((2,100))
                for group in sorted(set(groups)):
                    ids=np.where(groups==group)[0];sample=rng.choice(ids,size=(100,len(ids)))
                    for j in range(2):draws_i[j]+=vals[j][sample].sum(axis=1)/len(groups)
                draws.append(draws_i)
            rep=np.concatenate(draws,axis=1)*100;qs=np.quantile(rep,[.05/3,.025,.975],axis=1)
            fp=int(sub[sub.gold=='fail'].pass_n.sum());fn=int(sub[sub.gold=='pass'].fail_n.sum())
            records.append(dict(case=case,cap=cap,method=method,reference=ref,positive_delta_pp=100*np.mean(vals[0]),negative_delta_pp=100*np.mean(vals[1]),positive_adjusted_lower_pp=qs[0,0],negative_adjusted_lower_pp=qs[0,1],positive_ci95_low=qs[1,0],positive_ci95_high=qs[2,0],negative_ci95_low=qs[1,1],negative_ci95_high=qs[2,1],false_pass=fp,false_fail=fn,coverage_gate_pass=bool(qs[0,0]>0 and qs[0,1]>-1 and not(fp or fn))))
    write_rows(RESULT/'paired_comparisons.csv',records);write_rows(RESULT/'slices.csv',slices)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','selection','test_familiar_policy','test_held_out_mechanisms','compare']);s=p.parse_args().stage
    if s=='development':development()
    elif s=='compare':compare()
    else:evaluate(s)
