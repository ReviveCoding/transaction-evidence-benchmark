"""Run the offline audit; compare every regenerated evidence file to its released hash."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    for script in ("verify_originals.py", "audit_missing.py", "audit_witnesses.py",
                   "audit_fields.py", "audit_tables.py", "audit_scope_record.py"):
        subprocess.run([sys.executable,str(root/"analysis"/script)],cwd=root,env=env,check=True)
    inventory = json.loads((root/"preservation/evidence_sha256.json").read_text())
    observed = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/"evidence").iterdir() if p.is_file()}
    if inventory != observed:
        broken = sorted(k for k in set(inventory)|set(observed) if inventory.get(k)!=observed.get(k))
        raise ValueError(f"Evidence file mismatch: {broken}")
    print(f"Reproduced all {len(observed)} evidence files.")


if __name__ == "__main__":
    main()
