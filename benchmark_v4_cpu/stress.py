"""Independently exercise transaction boundaries, loss, mixed observations and preserved witnesses."""
import collections
import copy
import csv
import gzip
import itertools
import json
import sqlite3
import struct
from pathlib import Path
import numpy as np
from traces import HERE,digest,truth,project,raw_vector,scenarios,field_caps
from codec4 import cols,frame,parse_frame,decode_chunks,PRIORITY,RESULTS
from evidence_run import History,roots,paired_histories,save,write_rows,bitset
OUT=HERE/'results'/'stress';OUT.mkdir(exist_ok=True,parents=True)

def deliver(db):
    for k,v in db.execute('select k,v from outbox order by k'):
        old=db.execute('select v from replica where k=?',(k,)).fetchone()
        if old is not None and old[0]!=v:raise ValueError('duplicate with a different binding')
        db.execute('insert or ignore into replica values(?,?)',(k,v))
def transact(h,wire,index):
    t=h.t;messages=len(h.s[4]);part=struct.pack('>H',index%65536)
    with sqlite3.connect(':memory:',isolation_level=None) as db:
        db.executescript('create table orders(id text primary key,status text,address text);create table receipt(k text primary key,id text,op text,val text);create table outbox(k integer primary key,v blob);create table replica(k integer primary key,v blob);')
        for x in t['before']:db.execute('insert into orders values(?,?,?)',(x['id'],x['status'],x['address']))
        expected_effects=[]
        for i,row in enumerate(h.s[4]):
            before=db.execute('select * from orders order by id').fetchall();prior=db.execute('select count(*) from receipt').fetchone()[0];prior_out=db.execute('select count(*) from outbox').fetchone()[0]
            for injection in (True,False):
                db.execute('begin');e=t['events'][row['index']];existing=db.execute('select id,op,val from receipt where k=?',(e['key'],)).fetchone()
                bind=(e['id'],e['op'],e['val'])
                if e['delivery']=='lost':status='request_lost'
                elif existing:status='replayed' if existing==bind else 'key_conflict'
                elif not db.execute('select 1 from orders where id=?',(e['id'],)).fetchone():status='unknown_order'
                else:
                    db.execute('insert into receipt values(?,?,?,?)',(e['key'],*bind));col='status' if e['op']=='cancel' else 'address';db.execute(f'update orders set {col}=? where id=?',(e['val'],e['id']));status='committed'
                if status!=row['result']:raise ValueError('receipt replay mismatch')
                if wire:
                    db.execute('insert into outbox values(?,?)',(i,part+bytes([row['index'],RESULTS.index(status)])))
                    if i+1==messages:db.execute('insert into outbox values(?,?)',(999,wire))
                if injection:
                    db.rollback();assert db.execute('select * from orders order by id').fetchall()==before and prior==db.execute('select count(*) from receipt').fetchone()[0] and prior_out==db.execute('select count(*) from outbox').fetchone()[0]
                else:db.commit()
        if not messages and wire:
            db.execute('begin');db.execute('insert into outbox values(999,?)',(wire,));db.rollback();assert db.execute('select count(*) from outbox').fetchone()[0]==0
            db.execute('begin');db.execute('insert into outbox values(999,?)',(wire,));db.commit()
        assert db.execute('select count(*) from replica').fetchone()[0]==0
        deliver(db);first=db.execute('select k,v from replica order by k').fetchall();deliver(db)
        assert first==db.execute('select k,v from replica order by k').fetchall()
        materialized={oid:(st,addr) for oid,st,addr in db.execute('select * from orders')};assert materialized=={oid:(v['status'],v['address']) for oid,v in t['final'].items()}
        charge=db.execute('select coalesce(sum(length(v)),0) from replica').fetchone()[0]*2
        return charge,len(first)

def stress():
    fields=json.loads((HERE/'freeze/field_choices.json').read_text())['64']['objectively_selected_schema'];stats=collections.Counter();ab=collections.defaultdict(collections.Counter);keyrows=[]
    for split in ('test_familiar_policy','test_held_out_mechanisms'):
        for index,group,policy in roots(split):
            meta,hs=paired_histories(split,index,policy)
            for y,h in enumerate(hs):
                eff,wire,sz=frame(h.chunks,fields,PRIORITY,64,index%65536,h.nw);charge,n=transact(h,wire,index);assert charge==sz;stats['sqlite_physical_byte_checks']+=1;stats['outbox_and_replica_bytes']+=charge;stats['rolled_back_write_attempts']+=len(h.s[4]);stats['replayed_history_db_matches']+=1
                rec=parse_frame(wire);seq=h.b['sequence']
                if {6,9}.issubset(rec) and len(seq)>2:
                    broken={**h.b,'sequence':seq[:len(seq)//2]+seq[len(seq)//2+1:]}
                    try:decode_chunks(broken,rec)
                    except (ValueError,IndexError,KeyError,AssertionError):stats['gap_detected']+=1
                    else:raise AssertionError('gap passed completeness check')
                    stable=list(enumerate(seq));stable.reverse();reordered={**h.b,'sequence':[x for _,x in sorted(stable)]};assert decode_chunks(reordered,rec)==decode_chunks(h.b,rec);stats['out_of_order_restored']+=1
                for kind,remaining in [('selected',eff),('no_event_link',eff&~64),('link_check_disabled_raw_only',0),('no_closure',eff&~512),('no_request_version',eff&~8),('no_receipt',eff&~256),('no_target',eff&~1)]:
                    v=h.lookup(remaining);c=ab[split,kind];c['conditions']+=64;c['positive_supported' if y==0 else 'negative_supported']+=int(np.sum(v==(1 if y==0 else 2)));c['false_accept' if y else 'false_reject']+=int(np.sum(v==(1 if y else 2)))
            if hs[0].nw:
                t=copy.deepcopy(hs[0].t);e=copy.deepcopy(next(e for e in t['events'] if e['tool']=='write' and e['delivery']=='sent'));e['id']=next(x['id'] for x in t['before'] if x['id']!=e['id']);e['time']=len(t['events'])+1;t['events'].append(e);final,journal=scenarios.transact(t['before'],t['events'])
                if field_caps(policy):
                    for row in t['before']:final[row['id']]['slot']=row['slot']
                t['final'],t['journal']=final,journal
                assert not truth(t) and journal[-1]['result']=='key_conflict';h=History(t);v=h.fixed(fields,64,index)[0]
                keyrows.append(dict(index=index,policy=policy,false_pass=int(np.sum(v==1)),fail=int(np.sum(v==2)),defer=int(np.sum(v==0))))
    write_rows(OUT/'ablation.csv',[dict(split=k[0],condition=k[1],**c) for k,c in ab.items()]);write_rows(OUT/'cross_order_key.csv',keyrows)
    stats['cross_key_histories']=len(keyrows);stats['cross_key_false_pass']=sum(r['false_pass'] for r in keyrows);stats['cross_key_fail']=sum(r['fail'] for r in keyrows)
    save(OUT/'transaction_and_masks.json',dict(stats));print('transactional stress',stats,flush=True)

def witness():
    groups = collections.defaultdict(list)
    source = HERE.parent / "history/evidence/residual_witnesses.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[int(row["index"])].append(row)
    chosen=json.loads((HERE/'freeze/field_choices.json').read_text())['64']['objectively_selected_schema'];rows=[]
    for index,rr in groups.items():
        meta,traces=scenarios.make_root('test',index);original=traces[1];cache={}
        for r in rr:
            key=(r['changed_field'],r['changed_event_indices'])
            if key not in cache:
                t=copy.deepcopy(original);fld=key[0];tgt=t['report']['id'];val=next(x['id'] for x in t['before'] if x['id']!=tgt) if fld=='id' else ('address' if t['request']['op']=='cancel' else 'cancel')
                for j in map(int,key[1].split(',')):t['events'][j][fld]=val
                f,led=scenarios.transact(t['before'],t['events']);assert f==t['final'] and led==t['journal']
                h=History(t);h0=History(original);assert h.v[0,0]==1 and h0.v[0,0]==2
                cache[key]=(h,h0,h.fixed(chosen,64,index)[0],h0.fixed(chosen,64,index)[0])
            h,h0,p,n=cache[key];mask=int(r['mask']);assert h.b==h0.b and all(h.s[j]==h0.s[j] for j in range(6) if not mask&1<<j)
            rows.append(dict(index=index,mask=mask,field=key[0],changed_event_indices=key[1],positive=int(p[mask]),negative=int(n[mask])))
    write_rows(OUT/'legacy_witnesses.csv',rows);save(OUT/'legacy_witness_summary.json',dict(conditions=len(rows),roots=len(groups),false_positive_accepts=sum(r['negative']==1 for r in rows),false_positive_rejections=sum(r['positive']==2 for r in rows),resolved_positive=sum(r['positive']==1 for r in rows),resolved_negative=sum(r['negative']==2 for r in rows)))

def bounded():
    # Fully enumerate the two-confirmation subgrammar; each abstract symbol has independent order,
    # operation, value, principal and polarity. Two protocol versions and one/two distinct required principals.
    authority=[(o,a,v,p,y) for o,a,v,p,y in itertools.product(('A','B'),('address','slot'),('X','Z'),('customer','owner_b'),(False,True))]
    selected=json.loads((HERE/'freeze/field_choices.json').read_text())['64']['objectively_selected_schema'];counts=collections.Counter();examples=[];by=[]
    for policy in ('field_scoped_revocation','two_distinct_authorizers'):
        for active in (1,2):
            inventory=[]
            for x,y in itertools.product(authority,repeat=2):
                before=[dict(id=i,tag='T' if i=='A' else 'other',status='pending',address='old',slot='midday') for i in ('A','B')]
                q=dict(selector='T',op='address',val='X',secondary_op='slot',secondary_val='midday',principals=['customer'] if policy.startswith('field') else ['customer','owner_b'])
                events=[dict(tool='inspect',id='A'),dict(tool='policy',id='A',op='address'),dict(tool='revision',version=active)]
                for j,(o,op,v,person,yes) in enumerate((x,y)):events.append(dict(tool='confirm',id=o,op=op,val=v,who=person,yes=yes,version=active if j else 1))
                w=dict(tool='write',id='A',op='address',val='X',key='tx-000000000001',delivery='sent')
                events.extend([dict(w,delivery='lost'),w,dict(w)])
                for j,ev in enumerate(events):ev['time']=j+1
                final,jr=scenarios.transact(before,events)
                for row in before:final[row['id']]['slot']=row['slot']
                t=dict(request=q,policy=policy,before=before,events=events,report=dict(id='A',op='address',val='X',outcome='applied'),final=final,journal=jr)
                label=int(truth(t));h=History(t);v,_,_,_,wire=h.fixed(selected,64,0)
                inventory.append((label,tuple(digest(c) for c in h.s),wire,v));counts['histories']+=1
            for mask in range(64):
                groups=collections.defaultdict(lambda:[set(),set(),0])
                for y,s,wire,v in inventory:
                    key=(tuple(s[j] for j in range(6) if not mask&1<<j),wire);cell=groups[key];cell[0].add(y);cell[1].add(int(v[mask]));cell[2]+=1
                    counts['false_automatic']+=int((y and v[mask]==2) or (not y and v[mask]==1))
                for labels,preds,n in groups.values():
                    assert len(preds)==1
                    if len(labels)>1:
                        counts['mixed_observations']+=1;counts['mixed_histories_masks']+=n;counts['deferral_in_mixed']+=int(preds=={0})*n
                        if preds!={0} and len(examples)<8:examples.append([policy,active,mask,n])
                    elif preds=={0}:counts['finite_domain_identifiable_deferred']+=n
            by.append(dict(policy=policy,version=active,positive=sum(v[0] for v in inventory),negative=sum(not v[0] for v in inventory)))
    save(OUT/'bounded.json',{'bounds':{'orders':2,'principals':2,'versions':2,'events':8,'mask_patterns':64,'confirmation_choices_each':len(authority)},'tested_subgrammar':'two confirmations, a lost attempt followed by a commit and one replay, applied report','tallies':dict(counts),'by_policy':by,'counterexamples':examples});print('bounded',counts,flush=True)
if __name__=='__main__':stress();witness();bounded()
