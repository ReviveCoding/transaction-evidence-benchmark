"""Regenerate the locked core in an empty directory and compare independently saved tables."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    compared = {}
    with tempfile.TemporaryDirectory(prefix='benchmark4-independent-') as tmp:
        clone = Path(tmp) / 'benchmark_v4_cpu'
        (clone / 'freeze').mkdir(parents=True)
        for name in ('evidence_run.py','traces.py','codec4.py'):
            shutil.copy2(ROOT / name, clone / name)
        shutil.copytree(ROOT / 'vendor', clone / 'vendor', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(ROOT / 'freeze/Benchmark_v4_Preregistration.json',clone / 'freeze')
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        for command in ['development','selection','test_familiar_policy','test_held_out_mechanisms','compare']:
            subprocess.run([sys.executable,str(clone/'evidence_run.py'),command],env=env,check=True,stdout=subprocess.DEVNULL)
        names = ['freeze/selection_lock.json','freeze/field_choices.json','results/evidence/development_all_subsets.csv','results/evidence/paired_comparisons.csv','results/evidence/slices.csv']
        for cohort in ('selection','test_familiar_policy','test_held_out_mechanisms'):
            names.extend('results/evidence/'+cohort+'_'+post for post in ['methods.csv','roots.csv','verification.json','predictions.csv.gz'])
        import gzip
        for name in names:
            if name.endswith('.gz'):
                a=hashlib.sha256(gzip.decompress((ROOT/name).read_bytes())).hexdigest()
                b=hashlib.sha256(gzip.decompress((clone/name).read_bytes())).hexdigest()
            else:
                a,b=sha(ROOT/name),sha(clone/name)
            if a!=b:raise ValueError('fresh reproduction differs at '+name)
            compared[name]=a
    destination=ROOT/'results/independent_core_reproduction.json'
    destination.write_text(json.dumps({'matched':len(compared),'tables':compared,'comparison':'uncompressed bytes for timestamped gzip files, full bytes for other files','inputs':'protocol plus source only, no search results, reference choices or test tables preloaded'},indent=2)+'\n')
    print('Fresh exact matches',len(compared))
if __name__=='__main__':
    main()
