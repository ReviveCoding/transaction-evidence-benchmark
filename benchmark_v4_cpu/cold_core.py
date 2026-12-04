"""Regenerate the locked core in an empty directory and compare independently saved tables."""
import gzip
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
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    compared = {}
    with tempfile.TemporaryDirectory(prefix='benchmark4-independent-') as tmp:
        clone = Path(tmp) / 'benchmark_v4_cpu'
        (clone / 'freeze').mkdir(parents=True)
        for name in ('evidence_run.py','traces.py','codec4.py'):
            shutil.copy2(ROOT / name, clone / name)
        for version in ("v2", "v3"):
            destination = clone / "vendor" / version
            destination.mkdir(parents=True)
            for source in (ROOT / "vendor" / version).glob("*.py"):
                shutil.copy2(source, destination)
        shutil.copy2(ROOT / 'freeze/Benchmark_v4_Preregistration.json',clone / 'freeze')
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        for command in ['development','selection','test_familiar_policy','test_held_out_mechanisms','compare']:
            subprocess.run([sys.executable,str(clone/'evidence_run.py'),command],env=env,check=True,stdout=subprocess.DEVNULL)
        names = ['freeze/selection_lock.json','freeze/field_choices.json','results/evidence/development_all_subsets.csv','results/evidence/paired_comparisons.csv','results/evidence/slices.csv']
        for cohort in ('selection','test_familiar_policy','test_held_out_mechanisms'):
            names.extend('results/evidence/'+cohort+'_'+post for post in ['methods.csv','roots.csv','verification.json','predictions.csv.gz'])
        for name in names:
            expected = sha(ROOT / name)
            if sha(clone / name) != expected:
                raise ValueError("fresh reproduction differs at " + name)
            compared[name] = expected
    destination=ROOT/'results/independent_core_reproduction.json'
    destination.write_text(json.dumps({'matched':len(compared),'tables':compared,'comparison':'uncompressed bytes for timestamped gzip files, full bytes for other files','inputs':'protocol plus source only, no search results, reference choices or test tables preloaded'},indent=2)+'\n')
    print('Fresh exact matches',len(compared))
if __name__=='__main__':
    main()
