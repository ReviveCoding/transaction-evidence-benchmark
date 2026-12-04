"""Fetch pinned inputs. Model weights and binaries are cached outside the evidence package."""
import gzip
import hashlib
import json
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'inputs'
CACHE = ROOT.parent / 'benchmark_v4_runtime'
SCHEMA = 'e2a68a15cd490750fd6b95e604e4054d7d978d1f'
TRAJ = '5b04f98b1995ec758d9aba70940d17bb7d2d169b'
TAU = 'c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4'

def fetch(url, path, wanted=None, git_blob=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    def verified(f):
        if not wanted: return f.is_file()
        if not f.is_file():return False
        h=hashlib.sha1() if git_blob else hashlib.sha256()
        if git_blob:h.update(('blob '+str(f.stat().st_size)+'\0').encode())
        with f.open('rb') as inp:
            for chunk in iter(lambda:inp.read(2**20),b''):h.update(chunk)
        return h.hexdigest()==wanted
    if verified(path):return path
    tmp=path.with_suffix(path.suffix+'.partial')
    for attempt in range(4):
        try:
            u=url + (('&' if '?' in url else '?')+'fresh='+str(int(time.time())) if attempt else '')
            with urlopen(Request(u,headers={'User-Agent':'Benchmark-research-v4'}),timeout=100) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response,out,length=2**20)
            if not verified(tmp):raise ValueError('digest mismatch '+path.name)
            tmp.replace(path); return path
        except (OSError,ValueError) as e:
            if attempt==3:raise
            time.sleep(attempt+1)

def model(entry):
    f=fetch('https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true'.format(**entry),CACHE/entry['filename'],entry['sha256'])
    assert f.stat().st_size==entry['bytes'];return f.name

def runtime():
    spec=json.loads((DATA/'runtimes.json').read_text())['agents']
    f=fetch(spec['binary_archive'],CACHE/'llama.tar.gz',spec['sha256'])
    with tarfile.open(f) as z:z.extractall(CACHE,filter='data')
    return 'runtime'

def schemas():
    f=fetch(f'https://codeload.github.com/json-schema-org/JSON-Schema-Test-Suite/tar.gz/{SCHEMA}',CACHE/'schema.tar.gz','c0356fc485d39ce8b128ad0814250a1897f0bef0cd06b4946840af56d895ef92')
    with tarfile.open(f) as z:
        for m in z:
            name=Path(*Path(m.name).parts[1:])
            if not m.isfile() or '..' in name.parts or name.suffix!='.json':continue
            if str(name).startswith(('tests/','validation/','remotes/')):
                target=DATA/'schema'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.extractfile(m).read())
    return 'schema'

def webshop():
    url=f'https://api.github.com/repos/THU-KEG/TrajDebug/contents/data/agentdebugbench/webshop?ref={TRAJ}'
    files=json.loads(fetch(url,DATA/'webshop_index.json').read_text())
    def one(d):
        if d['name'].endswith('.json'):fetch(d['download_url'],DATA/'webshop'/d['name'],d['sha'],True)
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,files))
    return 'webshop '+str(len(files))

def tau():
    base=f'https://raw.githubusercontent.com/sierra-research/tau2-bench/{TAU}/data/tau2/domains/retail/'
    for name in ('tasks.json','db.json','policy.md'):
        fetch(base+name,DATA/'retail'/name)
    return 'retail'

if __name__=='__main__':
    tasks=[runtime,schemas,webshop,tau]+[lambda e=e:model(e) for e in json.loads((DATA/'models.json').read_text())]
    with ThreadPoolExecutor(7) as ex:
        from concurrent.futures import as_completed
        futures=[ex.submit(f) for f in tasks]
        failed=[]
        for future in as_completed(futures):
            try:print(future.result(),flush=True)
            except Exception as e:print('FETCH ERROR',repr(e),flush=True);failed.append(str(e))
        if failed:raise SystemExit(1)
