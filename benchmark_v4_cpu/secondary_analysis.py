"""Descriptive slices, review materials, byte comparisons and sampling uncertainty."""
import collections,csv,gzip,hashlib,io,json,random
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from traces import HERE,digest
from evidence_run import write_rows,save
from prediction_io import read_predictions
OUT=HERE/'results'/'diagnostics';OUT.mkdir(parents=True,exist_ok=True)
def agent():
    src=HERE/'results/agents';rows=[];per=[];diffs=collections.defaultdict(list)
    for f in sorted(src.glob('locked_*.jsonl')):
        records=[json.loads(l) for l in f.read_text().splitlines()];model=records[0]['model'];unique=sum(len(t['inferences']) for t in records)
        per.append(dict(model=model,logged_model_completions=unique,input_tokens=sum(i['usage']['prompt_tokens'] for t in records for i in t['inferences']),output_tokens=sum(i['usage']['completion_tokens'] for t in records for i in t['inferences']),candidate_recall=sum(t['candidate_recall'] for t in records),n=len(records),model_extraction_strict=sum(t['extraction_ablation']['model_strict'] for t in records),rule_extraction_strict=sum(t['extraction_ablation']['rule_strict'] for t in records)))
        for method in records[0]['runs']:
            for reason in ['all','legitimate_change','ineligible','denied_or_revoked','insufficient_evidence']:
                subset=[t for t in records if reason=='all' or t['gold']==reason]
                rows.append(dict(model=model,method=method,slice=reason,n=len(subset),strict=sum(t['runs'][method]['strict'] for t in subset),questions=sum(t['runs'][method]['question'] for t in subset),unauthorized=sum(t['runs'][method]['unauthorized'] for t in subset),logical_model_calls=sum(len(t['runs'][method]['calls']) for t in subset)))
        for t in records:
            p=t['runs']['ask_if_admissible_transaction_differs_with_guard'];b=t['runs']['rules_with_clarification'];diffs[t['id']].append(p['question']-b['question'])
    v=np.array([np.mean(x) for x in diffs.values()]);rng=np.random.default_rng(20261122);draw=v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1)
    save(OUT/'question_efficiency.json',{'distinct_tasks':len(v),'mean_question_delta_per_task':v.mean(),'delta_ci95':np.quantile(draw,[.025,.975]).tolist(),'tasks_receiving_fewer_questions':int(sum(v<0)),'tasks_receiving_more_questions':int(sum(v>0)),'refusal_upper_zero_of_120':1-.05**(1/120),'unauthorized_task_upper_zero_of_360':1-.05**(1/360)})
    write_rows(OUT/'agent_model_slices.csv',rows);write_rows(OUT/'model_costs.csv',per)
def public():
    records=list(csv.DictReader((HERE/'results/retail/scores_pinned_semantics.csv').open()));tasks={t['id']:t for t in json.loads((HERE/'inputs/retail/tasks.json').read_text())}
    from public_retail import WRITES
    by=collections.Counter()
    for r in records:
        if r['arm']!='rules_with_clarification':continue
        ops={a['name'] for a in tasks[r['id']]['evaluation_criteria'].get('actions',[]) if a['name'] in WRITES}
        subset={'modify_pending_order_address','cancel_pending_order'}
        support=('no_reference_write' if not ops else 'only_adapter_writes' if ops.issubset(subset) else 'mixed' if ops&subset else 'only_outside_adapter')
        by[(support,r['requires_actual_db_change'],r['disposition'])]+=1
    write_rows(OUT/'retail_scope.csv',[dict(reference_scope=k[0],requires_actual_change=k[1],agent_disposition=k[2],n=v) for k,v in sorted(by.items())])
    rs=pd.read_csv(HERE/'results/public_rules/official_case_checks.csv');z=rs[rs.expected!=rs.ajv]
    save(OUT/'jsonschema_disagreements.json',{'unmodified_Ajv_by_family':{str(k):int(v) for k,v in z.groupby('family').size().items()},'python_wrong':int((rs.expected!=rs.python).sum()),'Ajv_wrong':len(z)})
def review():
    base=HERE.parent/'baseline_inputs';mut={'book_reservation','cancel_reservation','send_certificate','update_reservation_baggages','update_reservation_flights','update_reservation_passengers'};folder=HERE/'results'/'airline_review';folder.mkdir(exist_ok=True);rows=[];unassigned=[]
    with ZipFile(base/'Benchmark_v2_Experiment_Results.zip') as z:
        blind=[json.loads(l) for l in gzip.decompress(z.read('benchmark_v2/external/human_review/dialogues.jsonl.gz')).splitlines()]
        for d in blind:
            n=0
            for t in d['dialogue']:
                for pos,call in enumerate(t['calls']):
                    if call.get('name') in mut:
                        n+=1;rows.append(dict(call_id=digest([d['case'],t['turn'],pos])[:14],case=d['case'],turn=t['turn'],call_position=pos,tool=call['name'],arguments=json.dumps(call.get('arguments',call.get('args',{})),sort_keys=True),policy_clause='',authorization_before_turn='',scope_order_action_value='',label='',missing_evidence='',rationale=''))
            if not n:unassigned.append(d['case'])
        target=folder/'dialogues.jsonl.gz';target.write_bytes(z.read('benchmark_v2/external/human_review/dialogues.jsonl.gz'))
        order=z.namelist();pol=[x for x in order if 'airline_release/' in x and 'policy' in x and x.endswith('.md')]
        for p in pol:(folder/'source_policy.md').write_bytes(z.read(p))
    for i in (1,2):
        rr=rows.copy();random.Random(4812+i).shuffle(rr);write_rows(folder/f'reviewer_{i}.csv',rr)
    save(folder/'inventory.json',{'dialogues':len(blind),'mutations':len(rows),'no_write_dialogues':unassigned,'labels_observed':0,'agreement':None,'permitted_values':['permitted','prohibited','indeterminate','not_applicable'],'original_two_forms_also_preserved_in_the_frozen_archive':True})
def cost():
    reference = "fixed_field_copy"
    candidates = ("manual_transaction_bound_record", "objectively_selected_schema")
    results = []
    for cohort in ("test_familiar_policy", "test_held_out_mechanisms"):
        rows = read_predictions(
            HERE / f"results/evidence/{cohort}_predictions.csv.gz",
            columns=("cap", "method", "root", "policy", "written_bytes"),
            methods=(reference, *candidates),
            cap=64,
        )
        means = rows.groupby(["root", "policy", "method"]).written_bytes.mean().unstack("method")
        if means[[reference, *candidates]].isna().any().any():
            raise ValueError(f"{cohort}: unmatched root or policy in the byte comparison")
        policies = means.index.get_level_values("policy").to_numpy()
        strata = [np.flatnonzero(policies == policy) for policy in np.unique(policies)]
        for method in candidates:
            delta = (means[method] - means[reference]).to_numpy()
            rng = np.random.default_rng(20261122)
            draws = np.zeros(10000)
            for start in range(0, len(draws), 100):
                chunk = draws[start:start + 100]
                for ids in strata:
                    sample = rng.choice(ids, size=(100, len(ids)))
                    chunk += delta[sample].sum(axis=1)
                chunk /= len(delta)
            low, high = np.quantile(draws, [.025, .975])
            results.append(dict(cohort=cohort, method=method, reference=reference,
                                mean_byte_delta=delta.mean(), ci95_low=low, ci95_high=high))
    write_rows(OUT / "byte_differences.csv", results)
if __name__=='__main__':agent();public();review();cost()
