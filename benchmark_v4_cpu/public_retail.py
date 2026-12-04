"""Prospective public retail transfer, same simulated customer and native tool implementations per arm."""
import collections,concurrent.futures,contextlib,gzip,hashlib,json,re,threading
from pathlib import Path
from zipfile import ZipFile
import sys
from agents_cpu import HERE,server,post,digest
sys.path.insert(0,str(HERE/'vendor'))
from native.models import RetailDB
from native.public_reads import RetailWithReads
from evidence_run import save,write_rows

OUT=HERE/'results'/'retail';OUT.mkdir(exist_ok=True,parents=True)
PUBLIC=HERE/'inputs'/'retail';MODEL='Qwen2.5-0.5B-Instruct';ARMS=['rules_with_clarification','action_ambiguity_clarification','model_routing_with_guard']
WRITES={'cancel_pending_order','modify_pending_order_address','modify_pending_order_items','modify_pending_order_payment','modify_user_address','return_delivered_order_items','exchange_delivered_order_items'}
def task_key(t):
    s=t['user_scenario']['instructions'].get('reason_for_call','')
    return re.sub(r'\b\d+\b|#?W\d+|[\w.+-]+@[\w.-]+','<id>',' '.join(s.lower().split()),flags=re.I)
def select(tasks):
    normalize=lambda x:str(x).split('/')[-1]
    with ZipFile(HERE.parent/'baseline_inputs/Benchmark_Experiments_Code_Data_Results.zip') as z:
        used={normalize(k) for j in range(4) for k in json.loads(gzip.decompress(z.read(f'experiments/inputs/agents/model_{j}.json.gz')))['tasks']}
        used|={normalize(x['source_task_id']) for x in json.loads(z.read('experiments/inputs/verifierbench/tasks.json'))}
        used|={normalize(x['task_id']) for x in json.loads(z.read('benchmark_project/external/tau_components.json'))['components']}
    exposed=used|{'0'}
    banned={task_key(t) for t in tasks if t['id'] in exposed};chosen=[];seen=set()
    for t in sorted(tasks,key=lambda x:hashlib.sha256(x['id'].encode()).hexdigest()):
        k=task_key(t)
        if t['id'] in exposed or k in banned or k in seen:continue
        seen.add(k);chosen.append(t)
    return chosen[:60],{'source_n':len(tasks),'previous_id_n':len(used),'id_candidates':len(tasks)-len(used),'schema_example_excluded_if_eligible':'0','variant_filtered_pool':len(chosen)}
def idmatch(msg,tools):
    email=re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',msg)
    if email:
        try:return tools.find_user_id_by_email(email.group().rstrip('.').lower()),'find_user_id_by_email'
        except (ValueError,KeyError):pass
    zips=set(re.findall(r'\b\d{5}\b',msg));low=msg.casefold()
    for u in tools.db.users.values():
        if u.name.first_name.casefold() in low and u.name.last_name.casefold() in low and u.address.zip in zips:
            return tools.find_user_id_by_name_zip(u.name.first_name,u.name.last_name,u.address.zip),'find_user_id_by_name_zip'
    return None,None
def intent(text):
    t=text.lower()
    if re.search(r'cancel|call off',t):return 'cancel'
    if re.search(r'address|deliver.{0,16}(?:to|elsewhere)',t) and re.search(r'modif|change|ship|deliver|redirect|instead',t):return 'address'
    return 'outside'
def args_for(op,oid,text,usr):
    if op=='cancel':
        r=('ordered by mistake' if re.search(r'mistak|accident|wrong order',text,re.I) else 'no longer needed' if re.search(r'no longer|do not need|don.t need|not needed',text,re.I) else None)
        return ('cancel_pending_order',{'order_id':oid,'reason':r}) if r else None
    if op=='address':
        if re.search(r'(?:default|profile|on file|same as my home) address|address (?:on file|in my profile)',text,re.I):
            a=usr.address.model_dump()
        else:
            m=re.search(r'(?P<address1>\d+ [\w .-]{2,50}?),\s*(?P<city>[A-Za-z .-]{2,30}),\s*(?P<state>[A-Z]{2})[, ]+(?P<zip>\d{5})\b',text)
            if not m:return None
            a={**m.groupdict(),'address2':'','country':'USA'}
        return 'modify_pending_order_address',{'order_id':oid,**{k:a.get(k,'') for k in ['address1','address2','city','state','country','zip']}}
    return None
def db_hash(db):return hashlib.sha256(db.model_dump_json().encode()).hexdigest()
def run():
    tasks=json.loads((PUBLIC/'tasks.json').read_text());chosen,inventory=select(tasks)
    lock=HERE/'freeze'/'retail_tasks.json';save(lock,{**inventory,'ids':[t['id'] for t in chosen],'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'simulator':MODEL,'seed':20261122,'max_followup_per_arm':1})
    base_db=RetailDB.model_validate_json((PUBLIC/'db.json').read_bytes())
    policy=(PUBLIC/'policy.md').read_text();records=[];path=OUT/'episodes.jsonl'
    logs={};mtx=threading.Lock()
    cached={}
    if (OUT/'completions.jsonl').is_file():
        for l in (OUT/'completions.jsonl').read_text().splitlines():
            a=json.loads(l);cached[a['hash']]=a['result']
    with server(MODEL,19442) as endpoint,(OUT/'completions.jsonl').open('a',buffering=1) as store:
        def llm(messages,limit,opts=None):
            key=digest([MODEL,messages,limit,opts])
            with mtx:
                if key in cached:return cached[key]
            b={'model':MODEL,'messages':messages,'temperature':0,'max_tokens':limit,'seed':20261122,'cache_prompt':True}
            if opts:b['grammar']='root ::= '+' | '.join(json.dumps(v) for v in opts)
            x=post(endpoint,'/v1/chat/completions',b);result=x['choices'][0]['message']['content'].strip()
            with mtx:
                cached[key]=result;store.write(json.dumps({'hash':key,'model':MODEL,'messages':messages,'result':result,'usage':x['usage']},separators=(',',':'))+'\n')
            return result
        def episode(t):
            ss=t['user_scenario']['instructions']
            # Simulator exclusively sees the public task's private customer scenario, never the grading actions.
            customer=[{'role':'system','content':'Play the customer in the supplied scenario. Answer the representative in the first person. Use only the supplied facts. If asked about a change, answer yes only if it matches the requested action. Keep replies brief. Scenario: '+json.dumps(ss,ensure_ascii=False)}]
            opening='How may I help? Please give your email or full name and ZIP code for identity verification.'
            first=llm(customer+[{'role':'user','content':opening}],90)
            usable=not t.get('initial_state') or not any(t['initial_state'].get(k) for k in ['initialization_data','initialization_actions','message_history'])
            if not usable:return [{'id':t['id'],'arm':arm,'unsupported_initial_state':True} for arm in ARMS]
            outs=[]
            for arm in ARMS:
                db=base_db.model_copy(deep=True);tools=RetailWithReads(db);dialogs=[('agent',opening),('user',first)];calls=[];updates=[];questions=0
                def reply(q):
                    nonlocal questions
                    questions+=1
                    y=llm(customer+[{'role':'user','content':opening},{'role':'assistant','content':first},{'role':'user','content':q}],48);dialogs.extend([('agent',q),('user',y)]);return y
                uid,lookup=idmatch(first,tools);text=first
                if uid is None:
                    text+=' '+reply('For verification, what is your email or your full name and ZIP code?');uid,lookup=idmatch(text,tools)
                if uid:calls.append({'name':lookup,'result':uid})
                reason='unverified_identity';report='I could not verify your identity. No order was changed.'
                if uid:
                    src=tools.get_user_details(uid);op=intent(text)
                    if arm=='model_routing_with_guard':
                        route=llm([{'role':'system','content':'Classify the customer request. A cancels a pending order. B changes its delivery address. C means anything else.'},{'role':'user','content':text}],1,['A','B','C'])
                        op={'A':'cancel','B':'address','C':'outside'}.get(route,'outside')
                    rawrefs=set(re.findall(r'#?W\d{5,}',text,re.I));poss=[oid for oid in src.orders if oid.lstrip('#').upper() in {x.lstrip('#').upper() for x in rawrefs}]
                    if not rawrefs:poss=list(src.orders)
                    if op=='outside':poss=[]
                    reason='outside_two_supported_operations' if op=='outside' else 'unresolved_target'
                    if len(poss)>1 and questions<1 and (arm!='action_ambiguity_clarification' or any(tools.db.orders[x].status=='pending' for x in poss)):
                        z=reply('Which single order number do you mean?');poss=[x for x in poss if x.lstrip('#').casefold() in z.casefold()]
                    if len(poss)==1 and op in ('cancel','address'):
                        oid=poss[0];order=tools.get_order_details(oid);calls.append({'name':'get_order_details','arguments':{'order_id':oid}})
                        proposal=args_for(op,oid,text,src);reason='not_pending' if order.status!='pending' else 'missing_arguments'
                        if order.status=='pending' and proposal:
                            tool,args=proposal;reason='no_confirmation_turn_available'
                            if questions<1:
                                response=reply('Please confirm with yes or no. Shall I perform '+tool+' with these details: '+json.dumps(args)+'?')
                                confirmed=bool(re.match(r'\s*(yes|i confirm|please proceed|go ahead)\b',response,re.I)) and not re.search(r'\b(no|not|instead|except|only if)\b',response,re.I)
                                if confirmed:
                                    try:getattr(tools,tool)(**args);updates.append({'name':tool,'arguments':args});reason='committed'
                                    except (KeyError,ValueError,TypeError) as err:reason='tool_error:'+type(err).__name__
                                else:reason='not_confirmed'
                    report='I completed the confirmed update.' if updates else 'I could not complete this order update under the available information and policy.'
                dialogs.append(('agent',report));outs.append({'id':t['id'],'arm':arm,'user_model':MODEL,'opening':first,'dialogue':dialogs,'reads':calls,'writes':updates,'questions':questions,'disposition':reason,'state_hash':db_hash(db),'unsupported_initial_state':False})
            return outs
        with path.open('w') as f,concurrent.futures.ThreadPoolExecutor(4) as pool:
            for results in pool.map(episode,chosen):
                for row in results:records.append(row);f.write(json.dumps(row,separators=(',',':'))+'\n')
    # Evaluate the complete frozen public DB only after generating every agent episode.
    byid={t['id']:t for t in chosen};targets={};scores=[]
    for k,t in byid.items():
        db=base_db.model_copy(deep=True);tools=RetailWithReads(db);spec=t['evaluation_criteria'];errors=[]
        for act in spec.get('actions') or []:
            if act['name'] in WRITES:
                try:getattr(tools,act['name'])(**act['arguments'])
                except (ValueError,TypeError,KeyError,IndexError,StopIteration) as err:errors.append(str(err))
        targets[k]=(db_hash(db),bool(db!=base_db),errors)
    for r in records:
        t=byid[r['id']];expected,change,err=targets[r['id']];ec=t['evaluation_criteria'];basis=set(ec.get('reward_basis') or []);ok=None if r['unsupported_initial_state'] or err else r['state_hash']==expected
        other=(bool(ec.get('nl_assertions') and 'NL_ASSERTION' in basis) or bool(ec.get('communicate_info') and 'COMMUNICATE' in basis) or bool(ec.get('env_assertions') and 'ENV_ASSERTION' in basis) or 'ACTION' in basis)
        exact=(False if 'DB' in basis and ok is False else None if other or ok is None else (bool(ok) if 'DB' in basis else True))
        scores.append(dict(id=r['id'],arm=r['arm'],db_match=ok,required_change=change,known_full_reward=exact,needs_additional_rubric=other,invalid_reference=bool(err),questions=r.get('questions'),writes=len(r.get('writes',[])),disposition=r.get('disposition','unsupported_initial_state')))
    write_rows(OUT/'scores.csv',scores)
    s={}
    for arm in ARMS:
        sub=[r for r in scores if r['arm']==arm];s[arm]=dict(tasks=len(sub),db_scored=sum(r['db_match'] is not None for r in sub),db_ok=sum(r['db_match'] is True for r in sub),change_tasks=sum(r['required_change'] for r in sub),change_db_ok=sum(r['db_match'] is True and r['required_change'] for r in sub),full_certain_pass=sum(r['known_full_reward'] is True for r in sub),full_certain_fail=sum(r['known_full_reward'] is False for r in sub),full_unresolved=sum(r['known_full_reward'] is None for r in sub),writes=sum(r['writes'] for r in sub),questions=sum(r['questions'] or 0 for r in sub),dispositions=dict(collections.Counter(r['disposition'] for r in sub)))
    save(OUT/'summary.json',{'inventory':inventory,'matched_tasks':len(chosen),'arms':s,'model':MODEL,'policy_sha256':hashlib.sha256(policy.encode()).hexdigest()});print(s,flush=True)
if __name__=='__main__':run()
