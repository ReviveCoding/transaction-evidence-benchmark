"""Fetch pinned inputs. Model weights and binaries are cached outside the evidence package."""
import hashlib
import json
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'inputs'
CACHE = ROOT.parent / 'benchmark_v4_runtime'
SCHEMA = 'e2a68a15cd490750fd6b95e604e4054d7d978d1f'
TRAJ = '5b04f98b1995ec758d9aba70940d17bb7d2d169b'
TAU = 'c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4'

def file_checksum(path, git_blob):
    with path.open("rb") as stream:
        if not git_blob:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        # A Git blob ID includes the size before the first payload byte.
        hasher = hashlib.sha1(f"blob {os.fstat(stream.fileno()).st_size}\0".encode())
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
        return hasher.hexdigest()


def fetch(url, path, wanted=None, git_blob=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and (wanted is None or file_checksum(path, git_blob) == wanted):
        return path
    with TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        for attempt in range(4):
            address = url
            if attempt:
                separator = "&" if "?" in url else "?"
                address += f"{separator}fresh={int(time.time())}"
            try:
                hasher = hashlib.sha256() if wanted is not None and not git_blob else None
                request = Request(address, headers={"User-Agent": "Benchmark-research-v4"})
                with urlopen(request, timeout=100) as response, pending.open("wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        if hasher is not None:
                            hasher.update(chunk)
                if wanted is not None:
                    actual = hasher.hexdigest() if hasher is not None else file_checksum(pending, git_blob)
                    if actual != wanted:
                        raise ValueError(f"Digest mismatch for {path.name}")
                pending.replace(path)
                return path
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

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
