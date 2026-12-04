"""Question selection from public interpretations, including order, operation and value ablations."""
import collections,gzip,itertools,json,re
from pathlib import Path
from agents_cpu import HERE,rule_read,outcome,ROLES,ARMS
from evidence_run import save,write_rows
OUT=HERE/'results'/'diagnostics';OUT.mkdir(exist_ok=True,parents=True)
QUESTION=['target_identifier','operation','requested_value']
def minimax(candidates,terminal):
    actions={terminal(x) for x in candidates}
    if len(actions)<=1:return None
    def worst(dim):
        cells=collections.defaultdict(set)
        for x in candidates:cells[x[dim]].add(terminal(x))
        return max(map(len,cells.values()))
    return min(range(3),key=lambda j:(worst(j),j))
def public_tuple(text,orders):
    c,auth=rule_read(text,orders)
    if re.search(r'\bcancel request\b',text,re.I):op='cancel';v='cancelled'
    else:
        m=re.search(r'\bchange address request to ([0-9]+ [A-Za-z ]+?)(?: for |\.)',text,re.I)
        if not m:return [],auth
        op='change address';v=m.group(1)
    return [(x,op,v) for x in c],auth
def main():
    checks=[];source=HERE/'results'/'agents'
    for split in ['development','locked']:
        tasks=[json.loads(l) for l in gzip.decompress((source/(split+'_tasks.jsonl.gz')).read_bytes()).splitlines()]
        stored={d['id']:d for l in (source/(split+'_LFM2-350M.jsonl')).read_text().splitlines() if (d:=json.loads(l))}
        for t in tasks:
            candidates,auth=public_tuple(t['text'],t['orders'])
            if not candidates:raise AssertionError('public request parse failed')
            def terminal(x):
                y=outcome(t['orders'],x[0],auth);return (y,x) if y=='apply' else (y,None)
            dim=minimax(candidates,terminal);surv=candidates
            if dim is not None:
                response=t['answers'][QUESTION[dim]];surv=[x for x in candidates if x[dim] in response]
            options={terminal(x) for x in surv};actual=options.pop() if len(options)==1 else ('defer',None)
            old=stored[t['id']]['runs'][ARMS[-1]];same=(old['result']==actual[0] and int(dim is not None)==old['question'] and old['changed_id']==(actual[1][0] if actual[1] is not None else None))
            assert same
            checks.append(dict(split=split,task=t['id'],question=QUESTION[dim] if dim is not None else 'none',full_publicly_recovered=all((x[1],x[2])==(t['intent'],t['value']) for x in candidates),same_as_locked=bool(same)))
    toy={}
    # Exhaust all nonempty subsets of a finite 2x2x2 intent space, compare with full question enumeration.
    locs=list(itertools.product(['A','B'],['address','slot'],['X','Y']));num=0
    for mask in range(1,1<<len(locs)):
        cs=[v for j,v in enumerate(locs) if mask&1<<j];best=minimax(cs,lambda x:x)
        if best is not None:
            scores=[max(sum(v[j]==key for v in cs) for key in {x[j] for x in cs}) for j in range(3)]
            assert scores[best]==min(scores);num+=1
        toy[QUESTION[best] if best is not None else 'none']=toy.get(QUESTION[best] if best is not None else 'none',0)+1
    write_rows(OUT/'public_question_cases.csv',checks);save(OUT/'public_question_check.json',dict(populations={s:{'tasks':sum(r['split']==s for r in checks),'same_as_locked':sum(r['split']==s and r['same_as_locked'] for r in checks),'public_operation_value_exact':sum(r['split']==s and r['full_publicly_recovered'] for r in checks),'question_types':dict(collections.Counter(r['question'] for r in checks if r['split']==s))} for s in ('development','locked')},finite_subsets=255,nontrivial_minimax_checks=num,finite_choices=toy))
if __name__=='__main__':main()
