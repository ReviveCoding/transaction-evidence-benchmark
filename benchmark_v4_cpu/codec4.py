"""Length-delimited, lossless column records with an independently checked event order."""
import json
import math
import struct
import zlib
from functools import lru_cache

TOOLS=('select','inspect','policy','revision','confirm','write','list')
OPS=['address','cancel','slot']
STATUS=['pending','shipped','cancelled']
RESULTS=['committed','request_lost','replayed','key_conflict','unknown_order']
# Fields are retained by this schema-independent order when a candidate overflows.
PRIORITY=(6,9,0,7,1,2,4,5,3,8)
MANUAL=(6,9,0,7,1,2,4,5,3,8)
HAND_FIELDS=sum(1<<j for j in (6,9,0,7,1,2,4,5))
MISSING=object()

def unique(xs):return list(dict.fromkeys(xs))
def pack_vec(values,domain):
    width=max(1,len(domain).bit_length());buf=0;extra=bytearray()
    for i,x in enumerate(values):
        if x in domain:code=domain.index(x)
        else:
            code=len(domain);raw=json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
            assert len(raw)<255;extra.extend(bytes([len(raw)])+raw)
        buf|=code<<(i*width)
    return buf.to_bytes((len(values)*width+7)//8,'little')+extra

def unpack_vec(raw,domain,n):
    width=max(1,len(domain).bit_length());j=(n*width+7)//8;acc=int.from_bytes(raw[:j],'little');out=[]
    for i in range(n):
        code=(acc>>(width*i))&((1<<width)-1)
        if code<len(domain):out.append(domain[code])
        elif code==len(domain):
            k=raw[j];out.append(json.loads(raw[j+1:j+1+k]));j+=k+1
        else:raise ValueError('invalid token')
    if j!=len(raw):raise ValueError('trailing bytes')
    return out

def public_layout(b):
    seq=b['sequence'];q=b['request'];r=b['report']
    ids=sorted(b['final']);vals=unique([q['val'],*([q['secondary_val']] if 'secondary_val' in q else []),r['val'],'cancelled',*(x['address'] for x in b['final'].values()),*(x['slot'] for x in b['final'].values() if 'slot' in x)])
    actors=unique(['customer','assistant',*q.get('principals',[])])
    pos=[[i for i,k in enumerate(seq) if k in kinds] for kinds in [('select','inspect','policy','confirm','write'),('policy','confirm','write'),('confirm','write'),('revision','confirm'),('select','confirm'),('confirm',)]]
    return seq,ids,vals,actors,pos

def key_pack(k):
    if k.startswith('tx-') and len(k)>=15 and all(c in '0123456789abcdef' for c in k[3:15]):
        s=k[15:].encode();return bytes([len(s)])+bytes.fromhex(k[3:15])+s
    v=k.encode();return bytes([255,len(v)])+v
def key_read(buf,j):
    n=buf[j]
    if n==255:
        n=buf[j+1];return buf[j+2:j+2+n].decode(),j+2+n
    return 'tx-'+buf[j+1:j+7].hex()+buf[j+7:j+7+n].decode(),j+7+n

def cols(t,b,s):
    seq,ids,vals,actors,pos=public_layout(b);events=t['events'];q=b['request']
    arrays=[[events[i][key] for i in ind] for key,ind in zip(['id','op','val','version','who','yes'],pos)]
    domains=[ids,OPS,vals,[1,2],actors,[False,True]]
    chunks=[pack_vec(a,d) for a,d in zip(arrays,domains)]
    # Versions include event times if logical timestamps depart from sequential numbering.
    times=[e['time'] for e in events];chunks[3]=bytes([len(chunks[3])])+chunks[3]+(b'' if times==list(range(1,len(seq)+1)) else bytes(times))
    chunks.append(bytes([len(seq),0])) # consecutive stable event references [0,n)
    rows=sorted(s[0]['before'],key=lambda x:x['id']);assert [x['id'] for x in rows]==ids
    before=[]
    for field,domain in [('tag',[q['selector'],q['selector']+'-other']),('status',STATUS),('address',vals)]+([('slot',vals)] if 'secondary_op' in q else []):
        data=pack_vec([x[field] for x in rows],domain);before.append(bytes([len(data)])+data)
    chunks.append(b''.join(before))
    receipt=bytearray()
    for row in s[4]:
        for val,dom in [(row['id'],ids),(row['op'],OPS),(row['val'],vals)]:
            data=pack_vec([val],dom);receipt.extend(bytes([len(data)])+data)
        receipt.extend(key_pack(row['key']));receipt.extend(bytes([RESULTS.index(row['result'])]))
    chunks.append(bytes(receipt))
    chunks.append(bytes([len(seq)])+pack_vec(seq,list(TOOLS))) # no hash collision can conceal a missing/reordered kind
    return tuple(chunks)

def decode_chunks(b,chunks):
    seq,ids,vals,actors,pos=public_layout(b);q=b['request'];n=len(seq)
    out={};dom=[ids,OPS,vals,[1,2],actors,[False,True]]
    for i in range(6):
        if i not in chunks:continue
        raw=chunks[i]
        if i==3:
            k=raw[0];times=list(raw[1+k:]) or list(range(1,n+1));raw=raw[1:1+k];out['times']=times
        out[i]=dict(zip(pos[i],unpack_vec(raw,dom[i],len(pos[i])),strict=True))
    if 6 in chunks and chunks[6]!=bytes([n,0]):raise ValueError('bad event reference')
    if 9 in chunks and (chunks[9][0]!=n or unpack_vec(chunks[9][1:],list(TOOLS),n)!=seq):raise ValueError('incomplete stream')
    if 7 in chunks:
        buf=chunks[7];j=0;rows={x:{'id':x} for x in ids}
        for field,domain in [('tag',[q['selector'],q['selector']+'-other']),('status',STATUS),('address',vals)]+([('slot',vals)] if 'secondary_op' in q else []):
            k=buf[j];j+=1;col=unpack_vec(buf[j:j+k],domain,len(ids));j+=k
            for x,v in zip(ids,col):rows[x][field]=v
        assert j==len(buf);out[7]=list(rows.values())
    if 8 in chunks:
        j=0;buf=chunks[8];jr=[]
        for i,name in enumerate(seq):
            if name!='write':continue
            row={'index':i}
            for key,domain in [('id',ids),('op',OPS),('val',vals)]:
                k=buf[j];j+=1;row[key]=unpack_vec(buf[j:j+k],domain,1)[0];j+=k
            row['key'],j=key_read(buf,j);row['result']=RESULTS[buf[j]];j+=1;jr.append(row)
        assert j==len(buf);out[8]=jr
    return out

def recovered_views(b,obs,chunks):
    # Rebuild only checked source fields from delivered records and genuinely visible source data.
    r=list(obs);d=decode_chunks(b,chunks);seq=b['sequence']
    if not {6,9}.issubset(chunks):return r
    if r[0] is None and 7 in d and 0 in d and ('select' not in seq or 4 in d):
        r[0]={'before':d[7],'events':[[i,oid,d.get(4,{}).get(i) if seq[i]=='select' else None] for i,oid in d[0].items()]}
    for j in (1,2):
        if r[j] is None and j in d:r[j]=[[i,v] for i,v in d[j].items()]
    if r[3] is None and 3 in d:r[3]=[[i,tm,d[3].get(i)] for i,tm in enumerate(d['times'])]
    if r[4] is None and 8 in d:r[4]=d[8]
    if r[5] is None and 4 in d and 5 in d:
        ids=d.get(0) if 0 in d else ({i:x for i,x,_ in r[0]['events']} if r[0] is not None else None)
        ops=d.get(1) if 1 in d else (dict(r[1]) if r[1] is not None else None)
        vals=d.get(2) if 2 in d else (dict(r[2]) if r[2] is not None else None)
        if all(x is not None for x in (ids,ops,vals)):
            r[5]=[dict(index=i,id=ids[i],op=ops[i],val=vals[i],who=d[4][i],yes=y,time=i+1) for i,y in d[5].items()]
    return r

def event_messages(trace):
    # Incremental outbox metadata for each attempt includes partition ref, event ordinal and status.
    return [(r['index'],bytes([r['index'],RESULTS.index(r['result'])])) for r in trace['journal']]

def frame(chunks,mask,order,cap,key,nwrites):
    overhead=2*(4+4*nwrites)
    used=overhead; delivered={};wire=bytearray()
    for j in order:
        if not mask&(1<<j):continue
        cost=2*(1+len(chunks[j]))
        if used+cost<=cap:
            delivered[j]=chunks[j];used+=cost
    if not delivered:return 0,b'',0
    fields=sum(1<<j for j in delivered);wire.extend(struct.pack('>HH',key,fields))
    for j in sorted(delivered):wire.extend(bytes([len(delivered[j])])+delivered[j])
    assert used==2*(len(wire)+4*nwrites)
    return fields,bytes(wire),used

def parse_frame(raw):
    if not raw:return {}
    _,mask=struct.unpack('>HH',raw[:4]);j=4;out={}
    for i in range(10):
        if mask&1<<i:k=raw[j];j+=1;out[i]=raw[j:j+k];j+=k
    if j!=len(raw):raise ValueError('incomplete frame')
    return out

def column_copy(b,s,j):
    return json.dumps(s[j],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
