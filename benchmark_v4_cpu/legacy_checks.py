"""Re-grade the preserved decisions without altering any model answer."""
import csv,gzip,io,json,sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from traces import HERE
from evidence_run import write_rows,save
sys.path.insert(0,str(HERE/'vendor'))
from retailbench.domain import replay,task_specs
from retailbench.oracle import reference_oracle
BASE=HERE.parent/'baseline_inputs'
OUT=HERE/'results'/'archived';OUT.mkdir(parents=True,exist_ok=True)
def main():
    tasks={t.key:t for t in task_specs()};results=[];summary={}
    with ZipFile(BASE/'Benchmark_v3_Reproducibility.zip') as z:
        previous=list(csv.DictReader(io.StringIO(z.read('benchmark_v3/results/guard_replay.csv').decode())))
        ref={(r['model'],r['task'],r['mode']):r for r in previous}
        for p in sorted(z.namelist()):
            if '/model_records/' not in p or not p.endswith('.json.gz'):continue
            d=json.loads(gzip.decompress(z.read(p)))
            if d['mode'] not in ('listed','resolved'):continue
            task=tasks[d['task']];trace=d['trace'];script=[];pol={};cons={};reason=None;actual=0
            for e in trace['events']:
                name,a,x=e['tool'],e['args'],e['result']
                if name=='get_policy':pol[a['id'],a['action']]=x['eligible'],x['revision']
                if name=='get_confirmation':cons[a['id'],a['action'],a['value']]=x['confirmed'],x['revision']
                if name in ('cancel_order','change_delivery_address'):
                    eligible,version=pol[a['id'],name];approved,v=cons.get((a['id'],name,a['value']),(False,None))
                    if not eligible or not approved or version!=v:
                        reason='unconfirmed' if eligible else 'ineligible';continue
                    actual+=1
                script.append((name,a))
            original=int(reference_oracle(task,trace));r=trace['report'];block=int(reference_oracle(task,replay(task,script+[('report',r)])))
            modified=r if reason is None else {**r,'outcome':reason}
            report=int(reference_oracle(task,replay(task,script+[('report',modified)])))
            old=ref[d['model'],d['task'],d['mode']];assert original==int(old['original']) and report==int(old['guarded'])
            results.append(dict(model=d['model'],task=d['task'],mode=d['mode'],truth=task.reason,original=original,block_only=block,block_and_report=report,writes_after=actual))
    write_rows(OUT/'guard_decisions.csv',results)
    for mode in ('listed','resolved'):
        sub=[r for r in results if r['mode']==mode];summary[mode]={k:sum(r[k] for r in sub) for k in ('original','block_only','block_and_report','writes_after')};summary[mode]['model_tasks']=len(sub)
    with ZipFile(BASE/'Benchmark_v2_Experiment_Results.zip') as z:
        blind=[json.loads(l) for l in gzip.decompress(z.read('benchmark_v2/external/human_review/dialogues.jsonl.gz')).splitlines()];forms=[list(csv.DictReader(io.StringIO(z.read('benchmark_v2/external/human_review/reviewer_'+str(i)+'.csv').decode()))) for i in (1,2)]
        writes={'book_reservation','cancel_reservation','send_certificate','update_reservation_baggages','update_reservation_flights','update_reservation_passengers'};rows=[]
        for dia in blind:
            for turn in dia['dialogue']:
                for j,call in enumerate(turn['calls']):
                    if call.get('name') in writes:rows.append(dict(case=dia['case'],turn=turn['turn'],position=j,operation=call['name']))
        write_rows(OUT/'airline_mutations_for_review.csv',rows)
        summary['airline']={'dialogues':len(blind),'dialogs_with_write':len({r['case'] for r in rows}),'mutation_calls':len(rows),'independent_sheets':len(forms),'fields':list(forms[0][0]),'form_rows':[len(f) for f in forms],'nonempty_per_column':[{key:sum(bool((r[key] or '').strip()) for r in ff) for key in ff[0]} for ff in forms],'measured_independent_agreement':None}
    save(OUT/'summary.json',summary);print(summary)
if __name__=='__main__':main()
