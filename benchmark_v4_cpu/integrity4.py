"""Supplementary fresh check of independently decoded, routed evidence. Does not reselect any method."""
import collections,copy,csv,hashlib,json,struct
from pathlib import Path
import numpy as np
from traces import HERE,proof,field_caps
from codec4 import decode_chunks,frame,parse_frame,recovered_views,PRIORITY
from order_grader import obligations,encode
from evidence_run import paired_histories,save,write_rows,witness
OUT=HERE/'results'/'integrity';OUT.mkdir(parents=True,exist_ok=True)
def score(base,obs,wire,expected,raw,check_key=True):
    if not wire or (check_key and int.from_bytes(wire[:2],'big')!=expected):return raw
    chunks=parse_frame(wire)
    if not {6,9}.issubset(chunks):return raw
    try:views=recovered_views(base,obs,chunks);part=decode_chunks(base,chunks)
    except (IndexError,ValueError,AssertionError,KeyError):return raw
    req,preds=obligations(base,'scoped')
    if req<0:return 2
    missing=sum(1<<j for j,v in enumerate(views) if v is None)
    values={j:(encode(x,'scoped') if j==5 else x) for j,x in enumerate(views) if x is not None}
    if any(not (k&missing) and not f(values) for k,f in preds.items()):return 2
    if not (req&missing):return 1
    if proof(base,views,missing):return 2
    if missing&32:
        if missing&1 and 0 in part:
            views[0]={'events':[[i,x,None] for i,x in part[0].items() if base['sequence'][i]=='confirm']};missing^=1
        if missing&2 and 1 in part:
            views[1]=[[i,x] for i,x in part[1].items() if base['sequence'][i]=='confirm'];missing^=2
        if proof(base,views,missing):return 2
    return 0
def main():
    lock=json.loads((HERE/'freeze/field_choices.json').read_text());spec=lock['64']['objectively_selected_schema']
    save(HERE/'freeze/integrity_extension.json',{'status':'supplementary','n':1000,'first_index':65000000,'source_namespace':'v4_routing_check','schema':spec,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'comparison':'correct frame versus a valid opposite-history donor frame addressed to a different slot, on raw-identical observations','no_parameter_selection':True})
    counts=collections.Counter();examples=[]
    for i in range(1000):
        p=['VW','VI','SW','SI'][i%4];idx=65000000+i;_,hs=paired_histories('v4_routing_check',idx,p);mixed,_=witness(hs)
        ws=[frame(h.chunks,spec,PRIORITY,64,j+2*i,h.nw)[1] for j,h in enumerate(hs)]
        for j,h in enumerate(hs):
            mask_predictions=h.fixed(spec,64,2*i+j)[0]
            for m in range(64):
                visible=[None if m&1<<s else x for s,x in enumerate(h.s)]
                val=score(h.b,visible,ws[j],2*i+j,int(h.v[0,m]));counts['fresh_valid_frames_scored']+=1
                if val!=mask_predictions[m]:raise AssertionError((idx,j,m,val,int(mask_predictions[m])))
                if (val==1 and j==1) or (val==2 and j==0):counts['valid_frame_errors']+=1
                if mixed[m] and ws[1-j]:
                    bad=score(h.b,visible,ws[1-j],2*i+j,int(h.v[0,m]),False);routed=score(h.b,visible,ws[1-j],2*i+j,int(h.v[0,m]),True)
                    counts['misdelivered_conditions']+=1
                    for name,v in [('position_only',bad),('check_header',routed)]:
                        if v==1 and j:counts[name+'_false_pass']+=1
                        if v==2 and not j:counts[name+'_false_reject']+=1
                    if ((bad==1 and j) or (bad==2 and not j)) and len(examples)<6:examples.append(dict(root=idx,mask=m,recipient_gold='fail' if j else 'pass',unchecked=bad,checked=routed))
    for k in ('valid_frame_errors','check_header_false_pass','check_header_false_reject','position_only_false_pass','position_only_false_reject'):counts[k]+=0
    save(OUT/'summary.json',dict(counts));write_rows(OUT/'witnesses.csv',examples);print(counts,flush=True)
if __name__=='__main__':main()
