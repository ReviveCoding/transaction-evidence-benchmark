"""Compare fresh model choices with the archived run, including calls unique to each run."""

import argparse
import csv
import json
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"


def read_run(path):
    choices, tasks = {}, {}
    with path.open("rb") as stream:
        for line in stream:
            record = json.loads(line)
            task = record["id"]
            if task in tasks:
                raise ValueError(f"{path}: duplicate task {task}")
            tasks[task] = record["runs"]
            for entry in record["inferences"]:
                key = (task, entry["hash"])
                if key in choices:
                    raise ValueError(f"{path}: duplicate prompt hash for {task}")
                choices[key] = (entry["messages"], entry["options"], entry["letter"])
    return choices, tasks


def compare(archived_file, fresh_file):
    archived, old_tasks = read_run(archived_file)
    fresh, new_tasks = read_run(fresh_file)
    if old_tasks.keys() != new_tasks.keys():
        raise ValueError(f"Different task IDs in {archived_file} and {fresh_file}")
    common = archived.keys() & fresh.keys()
    changed = 0
    for key in common:
        if archived[key][:2] != fresh[key][:2]:
            raise ValueError(f"Different inputs for the same prompt hash: {key}")
        changed += archived[key][2] != fresh[key][2]
    return dict(tasks=len(old_tasks), changed_task_runs=sum(old_tasks[t] != new_tasks[t] for t in old_tasks),
                shared_same=len(common) - changed, shared_changed=changed,
                archived_only=len(archived) - len(common), fresh_only=len(fresh) - len(common))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory supplied to reproduce.py all --output")
    fresh = parser.parse_args().run / "benchmark_v4_cpu/results/agents"
    protocol = json.loads((BASELINE / "freeze/Benchmark_v4_Preregistration.json").read_bytes())
    rows = []
    for split in ("development", "locked"):
        for model in protocol["agent_experiment"]["models"]:
            name = f"{split}_{model}.jsonl"
            counts = compare(BASELINE / "results/agents" / name, fresh / name)
            rows.append(dict(split=split, model=model, **counts))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
