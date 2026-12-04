"""Post hoc scope diagnosis. Keep the pre-registered 60 held-out tasks and their results intact."""
import collections,gzip,hashlib,json
from pathlib import Path
from zipfile import ZipFile
import public_retail as p
from evidence_run import save,write_rows
from traces import HERE

def main():
    path=HERE/'results'/'retail_scope_replay';path.mkdir(exist_ok=True,parents=True);(path/'freeze').mkdir(exist_ok=True)
    used=set();norm=lambda x:str(x).rsplit('/',1)[-1]
    with ZipFile(HERE.parent/'baseline_inputs/Benchmark_Experiments_Code_Data_Results.zip') as z:
        for i in range(4):used|={norm(k) for k in json.loads(gzip.decompress(z.read(f'experiments/inputs/agents/model_{i}.json.gz')))['tasks']}
        used|={norm(t['source_task_id']) for t in json.loads(z.read('experiments/inputs/verifierbench/tasks.json'))}
        used|={norm(t['task_id']) for t in json.loads(z.read('benchmark_project/external/tau_components.json'))['components']}
    final=set(json.loads((HERE/'freeze/retail_tasks.json').read_text())['ids'])
    def select(tasks):
        subset=[];rows=[];supported={'modify_pending_order_address','cancel_pending_order'}
        for t in tasks:
            ops={a['name'] for a in t['evaluation_criteria'].get('actions') or []}&p.WRITES
            scope=('only_supported' if ops and ops<=supported else 'mixed' if ops&supported else 'outside_only' if ops else 'no_write')
            pop='confirmed60' if t['id'] in final else 'previously_used' if t['id'] in used else 'unselected'
            rows.append(dict(id=t['id'],population=pop,scope=scope))
            if pop=='previously_used' and scope=='only_supported':subset.append(t)
        write_rows(path/'all_public_task_scope.csv',rows)
        return subset,dict(scope='post_hoc_seen_source_tasks_fresh_interactions_only',all_source=len(tasks),previous=len(used),primary_locked=len(final),previous_wholly_supported=len(subset),remaining_previously_unused_wholly_supported=sum(r['scope']=='only_supported' and r['population']!='previously_used' for r in rows))
    p.HERE=path;p.OUT=path;p.select=select;p.run()
if __name__=='__main__':main()
