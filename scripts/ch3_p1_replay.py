"""Export sealed P1 labels or recompute paired results from Git files."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from agent_kv.ch3_p1 import summarize
from agent_kv.ch3_pilot import digest
from ch3_p1_inputs import PLAN, ROOT, build

MODELS = ("Qwen3-8B", "Qwen3-30B-A3B")
HEADER = ("id", "label_8b", "label_30b")


def export(directories):
    from ch3_p1_run import rows

    cohorts = []
    for model, directory in zip(MODELS, directories, strict=True):
        subprocess.run(["sha256sum", "--check", "--quiet", str(directory/"SHA256SUMS")],
                       cwd=ROOT, check=True)
        if (directory/"exit_code.txt").read_text().strip() != "0":
            raise ValueError("incomplete P1 acquisition")
        cohort = rows(directory, model)
        if summarize(cohort) != json.loads((directory/"analysis.json").read_text()):
            raise ValueError("P1 raw classification and sealed summary differ")
        cohorts.append(cohort)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    for before, after in zip(*cohorts, strict=True):
        if before["id"] != after["id"]:
            raise ValueError("model pair IDs differ")
        writer.writerow((before["id"], before["label"] or "invalid", after["label"] or "invalid"))


def replay():
    offers = build()
    plan = json.loads(PLAN.read_text())
    if plan["sha256"] != digest(offers):
        raise ValueError("P1 frozen inputs changed")
    cohorts = {m: [] for m in MODELS}
    with (ROOT/"experiments/ch3-p1-pairs.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != HEADER:
            raise ValueError("unexpected P1 CSV columns")
        for offer, record, entry in zip(offers, plan["tokens"], reader, strict=True):
            if len(entry) != len(HEADER) or not entry[0] == record[0] == offer["id"]:
                raise ValueError("unmatched observation")
            for model, label in zip(MODELS, entry[1:], strict=True):
                if label not in ("ALLOW", "DENY", "invalid"):
                    raise ValueError("unrecognized P1 label")
                cohorts[model].append(dict(
                    offer, label=None if label == "invalid" else label,
                    prompt_sha256=record[1], skill_sha256=record[2],
                    prompt_tokens=record[3], skill_tokens=record[4],
                ))
    models = {model: summarize(cohort) for model, cohort in cohorts.items()}
    statuses = [result["aggregate"]["status"] for result in models.values()]
    cross_model = ("undetermined" if "undetermined" in statuses else
                   "go" if all(s == "go" for s in statuses) else "fail")
    return dict(models=models, cross_model=cross_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, nargs=2, metavar=("8B_BATCH", "30B_BATCH"))
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
