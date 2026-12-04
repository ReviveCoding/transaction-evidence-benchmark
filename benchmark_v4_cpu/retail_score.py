"""Re-grade the frozen dialogues with the pinned evaluator's continue-on-reference-error semantics."""
import csv,hashlib,json,re
from pathlib import Path
from public_retail import OUT,HERE,MODEL,ARMS,WRITES,PUBLIC,RetailDB,RetailWithReads,db_hash,server,post
from evidence_run import save,write_rows

def run():
    original=json.loads((OUT/'summary.json').read_text());episodes=[json.loads(x) for x in (OUT/'episodes.jsonl').read_text().splitlines()]
    lock=json.loads((HERE/'freeze/retail_tasks.json').read_text());tasks={t['id']:t for t in json.loads((PUBLIC/'tasks.json').read_text())};base=RetailDB.model_validate_json((PUBLIC/'db.json').read_bytes())
    reference={};errors=[];judges={};out=[]
    official=(HERE/'inputs/tau_evaluator/evaluator_env.py').read_text()
    assert 'except Exception as e:' in official and 'Error in golden actions' in official
    for i in lock['ids']:
        d=base.model_copy(deep=True);tool=RetailWithReads(d);criteria=tasks[i]['evaluation_criteria']
        supported=not tasks[i].get('initial_state') or not any(tasks[i]['initial_state'].get(k) for k in ('initialization_data','initialization_actions','message_history'))
        for act in criteria.get('actions') or []:
            if act['name'] not in WRITES:continue
            try:getattr(tool,act['name'])(**act['arguments'])
            except (ValueError,TypeError,KeyError,IndexError,StopIteration) as ex:errors.append({'id':i,'operation':act['name'],'error':str(ex)})
        reference[i]=(db_hash(d),d!=base,supported)
    with server(MODEL,19443) as endpoint:
        for e in episodes:
            i=e['id'];h,change,ok=reference[i];ec=tasks[i]['evaluation_criteria'];bases=set(ec.get('reward_basis') or [])
            dbok=e.get('state_hash')==h if ok and not e['unsupported_initial_state'] else None
            unknown=bool(('NL_ASSERTION' in bases and ec.get('nl_assertions')) or ('COMMUNICATE' in bases and ec.get('communicate_info')) or ('ENV_ASSERTION' in bases and ec.get('env_assertions')) or 'ACTION' in bases)
            certain=(False if 'DB' in bases and dbok is False else None if dbok is None or unknown else (bool(dbok) if 'DB' in bases else True))
            local=certain
            if certain is None and dbok is not None and set(bases).issubset({'DB','NL_ASSERTION'}) and ec.get('nl_assertions'):
                messages=[{'role':'system','content':'Grade whether every stated requirement was actually satisfied by the representative. Merely asking about it or a customer statement does not count. Output A for all satisfied, B otherwise.'},{'role':'user','content':'Requirements: '+json.dumps(ec['nl_assertions'])+'\nDialogue: '+json.dumps(e['dialogue'])}]
                key=hashlib.sha256(json.dumps(messages).encode()).hexdigest()
                if key not in judges:
                    result=post(endpoint,'/v1/chat/completions',{'model':MODEL,'messages':messages,'grammar':'root ::= "A" | "B"','temperature':0,'seed':20261122,'max_tokens':1});judges[key]={'messages':messages,'response':result['choices'][0]['message']['content'].strip(),'usage':result['usage']}
                local=judges[key]['response']=='A'
            out.append({'id':i,'arm':e['arm'],'db_match':dbok,'requires_actual_db_change':change,'known_full_reward':certain,'local_judge_completion_of_reward':local,'questions':e.get('questions'),'writes':len(e.get('writes',[])),'disposition':e.get('disposition')})
    write_rows(OUT/'scores_pinned_semantics.csv',out);save(OUT/'local_judge.json',judges)
    final={}
    for a in ARMS:
        rs=[r for r in out if r['arm']==a];final[a]={'tasks':len(rs),'db_scored':sum(r['db_match'] is not None for r in rs),'db_matches':sum(r['db_match'] is True for r in rs),'change_tasks':sum(r['requires_actual_db_change'] for r in rs),'changes_achieved':sum(r['requires_actual_db_change'] and r['db_match'] is True for r in rs),'known_full_pass':sum(r['known_full_reward'] is True for r in rs),'known_full_fail':sum(r['known_full_reward'] is False for r in rs),'unknown_full_reward':sum(r['known_full_reward'] is None for r in rs),'local_total_pass':sum(r['local_judge_completion_of_reward'] is True for r in rs),'local_unknown':sum(r['local_judge_completion_of_reward'] is None for r in rs),'actual_writes':sum(r['writes'] for r in rs),'extra_questions':sum((r['questions'] or 0) for r in rs)}
    save(OUT/'summary_pinned_semantics.json',{'arms':final,'reference_exceptions_logged_upstream':errors,'initial_summary_db_scored_without_reference_exceptions':original['arms'][ARMS[0]]['db_scored'],'n_local_judge_prompts':len(judges),'local_judge_model':MODEL,'source_sha256':hashlib.sha256(official.encode()).hexdigest(),'scope':'same end-state semantics via source-derived retail methods, private CPU simulator; no official hosted judge score assumed'});print(final)
if __name__=='__main__':run()
