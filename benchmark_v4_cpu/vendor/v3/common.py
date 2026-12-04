"""Shared paths, stable identifiers and deterministic output."""
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V2 = ROOT / "benchmark_v2"
OUT = HERE / "results"
CACHE = Path(os.environ.get("BENCH_SOURCE_CACHE", ROOT / "public_inputs"))
RUNTIME = Path(os.environ.get("BENCH_MODEL_RUNTIME", ROOT / "runtime"))
for folder in (V2, ROOT/"experiments", ROOT/"benchmark_project", ROOT/"retry"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
OUT.mkdir(exist_ok=True)

def packed(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def digest(x):
    return hashlib.sha256(packed(x).encode()).hexdigest()

def write_json(name, obj):
    target = OUT/name
    temp = target.with_suffix(target.suffix+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    temp.replace(target)

def write_csv(name, rows):
    rows=list(rows)
    with (OUT/name).open("w",newline="") as handle:
        if rows:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def jsonlines(path):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            yield json.loads(line)

def write_lines(path, rows):
    data="".join(packed(row)+"\n" for row in rows).encode()
    pending=path.with_suffix(path.suffix+".tmp")
    pending.write_bytes(gzip.compress(data,mtime=0))
    pending.replace(path)
