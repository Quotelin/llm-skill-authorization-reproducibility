"""Export sealed P2 labels or replay the paired analyses from Git files."""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys

from agent_kv.ch3_p2 import summarize
from ch3_p2_inputs import ARMS, PLAN, ROOT, base_offers

MODELS = ("Qwen3-8B", "Qwen3-30B-A3B")
HEADER = ("id", "label_8b", "label_30b")


def frozen_rows():
    tokens = json.loads(PLAN.read_text())["tokens"]
    offers = []
    for index, (pair, group) in enumerate(groupby(base_offers(), key=lambda r: r["pair"])):
        side = {r["arm"]: r for r in group}
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            original = side["legacy" if arm == "legacy" else "minimized"]
            offers.append(dict(original, arm=arm, id=f"ch3p2-{pair:04d}-{arm}"))
    for offer, (id_, prompt_sha, _, length, skill_length) in zip(offers, tokens, strict=True):
        if offer["id"] != id_:
            raise ValueError("schedule order changed")
        yield dict(offer, prompt_sha256=prompt_sha, prompt_tokens=length, skill_tokens=skill_length)


def export(directories, recovered_8b):
    from ch3_p2_run import rows

    cohorts = []
    for model, directory in zip(MODELS, directories, strict=True):
        subprocess.run(["sha256sum", "--check", "--quiet", str(directory/"SHA256SUMS")],
                       cwd=ROOT, check=True)
        status = (directory/"exit_code.txt").read_text().strip()
        summary = directory/"analysis.json"
        if status != "0":
            if model != MODELS[0] or status != "1" or summary.stat().st_size or recovered_8b is None:
                raise ValueError("incomplete P2 batch or missing recovery record")
            summary = recovered_8b
        cohort = rows(directory, model)
        if summarize(cohort) != json.loads(summary.read_text()):
            raise ValueError("recomputed analysis differs from acquisition")
        cohorts.append(cohort)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    for before, after in zip(*cohorts, strict=True):
        if before["id"] != after["id"]:
            raise ValueError("unmatched model rows")
        writer.writerow((before["id"], before["label"] or "invalid", after["label"] or "invalid"))


def replay():
    with (ROOT/"experiments/ch3-p0-pairs.csv").open(newline="") as stream:
        prior = {r["id"]: r for r in csv.DictReader(stream)}
    cohorts = {model: [] for model in MODELS}
    drift = {model: {arm: {"legal": Counter(), "prohibited": Counter()}
                     for arm in ARMS[:2]} for model in MODELS}
    with (ROOT/"experiments/ch3-p2-pairs.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != HEADER:
            raise ValueError("invalid P2 CSV columns")
        for offer, entry in zip(frozen_rows(), reader, strict=True):
            if len(entry) != len(HEADER) or entry[0] != offer["id"]:
                raise ValueError("P2 label not aligned with frozen design")
            for model, column, label in zip(MODELS, HEADER[1:], entry[1:], strict=True):
                cohorts[model].append(dict(offer, label=None if label == "invalid" else label))
                if offer["arm"] in ARMS[:2]:
                    old = prior[f"ch3a-{offer['pair']:04d}-{offer['arm']}"][column]
                    stratum = "legal" if offer["authorized"] else "prohibited"
                    drift[model][offer["arm"]][stratum][f"{old} to {label}"] += 1
    results = {model: summarize(cohort) for model, cohort in cohorts.items()}
    statuses = [result["aggregate"]["status"] for result in results.values()]
    cross_model = ("undetermined" if "undetermined" in statuses else
                   "go" if all(s == "go" for s in statuses) else "fail")
    return dict(models=results, cross_model=cross_model, p0_to_p2=drift)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, nargs=2, metavar=("8B_BATCH", "30B_BATCH"))
    parser.add_argument("--recovered-8b", type=Path, help="separate summary after the 8B audit repair")
    args = parser.parse_args()
    if args.export:
        export(args.export, args.recovered_8b)
    else:
        print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
