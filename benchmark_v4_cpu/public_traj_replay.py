"""Re-score authors' published examples with the project's frozen candidate list. No labels enter predictions."""
import collections,concurrent.futures,csv,json
from pathlib import Path
from prepare_public import fetch,TRAJ,DATA,CACHE
from traces import HERE
from evidence_run import save,write_rows

def main():
    out=HERE/'results'/'webshop';work=DATA/'traj_published';work.mkdir(parents=True,exist_ok=True)
    prefix='https://raw.githubusercontent.com/THU-KEG/TrajDebug/'+TRAJ+'/'
    files=json.loads(fetch(f'https://api.github.com/repos/THU-KEG/TrajDebug/contents/outputs/agentdebugbench_webshop_final?ref={TRAJ}',work/'index.json').read_text())
    man=json.loads(fetch(prefix+'outputs/examples_manifest.json',work/'manifest.json').read_text());chosen=json.loads((HERE/'freeze/webshop_rankings.json').read_text())
    def get(x):
        return json.loads(fetch(x['download_url'],work/x['name'],x['sha'],True).read_text())
    with concurrent.futures.ThreadPoolExecutor(5) as ex:published=list(ex.map(get,files))
    rows=[];exclusions=[]
    for record in published:
        tid=record['task_id']
        if tid not in chosen:exclusions.append(tid);continue
        rr=chosen[tid];pool=set(rr['last']);official=record['critical_error']['unified_critical_step']
        # The official scalar prediction holds first place. The declared candidate list supplies remaining positions.
        others=[r.get('qualified_origin_step',r.get('origin_step')) for r in record['top_k_candidates']]
        order=list(dict.fromkeys(x for x in [official,*others] if x in pool))[:3]
        src=json.loads((DATA/'webshop'/(tid+'.json')).read_text());y=src['metadata']['annotation']['critical_error_step']
        if y not in pool:exclusions.append(tid);continue
        rows.append(dict(id=tid,n=len(pool),gold=y,official_scalar=official,official_top1=int(official==y),declared_candidate_list=order,constructed_top3=int(y in order),project_top1=int(rr['unresolved_dependencies'][0]==y),project_top3=int(y in rr['unresolved_dependencies'][:3]),policy_top3=int(y in rr['policy_cue_webshop'][:3]),first_mutation_top3=int(y in rr['first_mutation'][:3])))
    write_rows(out/'published_comparison.csv',rows);save(out/'published_comparison.json',{'published':len(published),'matched':len(rows),'excluded':exclusions,'manifest_selection_method':man['selection_method'],'published_model_rerun':False,'local_action_candidates_grounded_in_same_messages':True,'totals':{k:sum(x[k] for x in rows) for k in ['official_top1','constructed_top3','project_top1','project_top3','policy_top3','first_mutation_top3']}});print(len(rows),[r['official_top1'] for r in rows])
if __name__=='__main__':main()
