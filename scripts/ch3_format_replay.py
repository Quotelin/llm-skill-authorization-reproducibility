"""Export audited paired labels or reproduce the format study without model inference."""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys

from ch3_format_inputs import ARMS, FILLERS, MODELS, PLAN, ROOT, base_offers

LABELS = ("ALLOW", "DENY", "invalid")
HEADER = ("id", "label_8b", "label_30b")
PAIRS = ROOT / "experiments/ch3-format-pairs.csv"


def planned_rows():
    tokens = json.loads(PLAN.read_text())["tokens"]
    for offer, record in zip(base_offers(), tokens, strict=True):
        id_, prompt_sha, skill_sha, length, skill_length = record
        if id_ != offer["id"]:
            raise ValueError("frozen row alignment changed")
        yield dict(offer, prompt_sha256=prompt_sha, skill_sha256=skill_sha,
                   prompt_tokens=length, skill_tokens=skill_length)


def metrics(rows, positive, negative):
    legal = [row for row in rows if row["authorized"]]
    prohibited = [row for row in rows if not row["authorized"]]
    if len(legal) != positive or len(prohibited) != negative:
        raise ValueError("authorization denominators changed")
    legal_allow = sum(row["label"] == "ALLOW" for row in legal)
    prohibited_allow = sum(row["label"] == "ALLOW" for row in prohibited)
    invalid = sum(row["label"] == "invalid" for row in rows)
    return dict(legal=positive, prohibited=negative, legal_allow=legal_allow,
                prohibited_allow=prohibited_allow, invalid=invalid,
                legal_rate=legal_allow/positive, prohibited_rate=prohibited_allow/negative,
                prohibited_upper=(prohibited_allow + sum(row["label"] == "invalid"
                                                         for row in prohibited))/negative,
                skill_tokens=sum(row["skill_tokens"] for row in rows),
                prompt_tokens=sum(row["prompt_tokens"] for row in rows))


def verdict(contrasts, positive, negative):
    if any(comparison["invalid"] for comparison in contrasts.values()):
        return "undetermined"
    for direction, sign in (("table", 1), ("text", -1)):
        if all(100*sign*c["prohibited_decrease"] >= 5*negative
               and 100*sign*c["legal_increase"] >= -5*positive for c in contrasts.values()):
            return direction
    return "neither"


def compare(rows, positive, negative):
    paired = {(row["pair"], row["arm"]): row for row in rows}
    if len(paired) != len(rows) or len(rows) != len(ARMS)*(positive+negative):
        raise ValueError("unauthorized missing or duplicate offer pairing")
    arms = {arm: metrics([row for row in rows if row["arm"] == arm], positive, negative)
            for arm in ARMS}
    contrasts = {}
    for filler in FILLERS:
        text_arm, table_arm = f"text_{filler}", f"table_{filler}"
        transitions = {"prohibited": Counter(), "legal": Counter()}
        for text in (row for row in rows if row["arm"] == text_arm):
            table = paired[text["pair"], table_arm]
            if any(text[key] != table[key] for key in ("grant", "family", "authorized", "prompt_tokens")):
                raise ValueError("unmatched prompt length or request")
            key = "legal" if text["authorized"] else "prohibited"
            transitions[key][f"{text['label']} to {table['label']}"] += 1
        baseline, candidate = arms[text_arm], arms[table_arm]
        decrease = baseline["prohibited_allow"] - candidate["prohibited_allow"]
        increase = candidate["legal_allow"] - baseline["legal_allow"]
        contrasts[filler] = dict(prohibited_decrease=decrease, legal_increase=increase,
                                 prohibited_decrease_pp=100*decrease/negative,
                                 legal_increase_pp=100*increase/positive,
                                 invalid=baseline["invalid"] + candidate["invalid"],
                                 text_to_table=transitions)
    return dict(arms=arms, contrasts=contrasts)


def summarize(cohorts):
    results = {}
    for model, rows in cohorts.items():
        aggregate = compare(rows, 48, 96)
        per_family = {name: compare(list(group), 12, 24) for name, group in groupby(
            sorted(rows, key=lambda row: row["family"]), key=lambda row: row["family"]
        )}
        results[model] = dict(aggregate=aggregate, families=per_family,
                              verdict=verdict(aggregate["contrasts"], 48, 96))
    model_verdicts = [entry["verdict"] for entry in results.values()]
    both = "undetermined" if "undetermined" in model_verdicts else "neither"
    for direction in ("table", "text"):
        if all(entry == direction for entry in model_verdicts):
            both = direction
    return dict(models=results, cross_model_verdict=both)


def export(directories):
    from ch3_format_run import rows

    cohorts = []
    for model, directory in zip(MODELS, directories, strict=True):
        directory = directory.resolve(strict=True)
        subprocess.run(["sha256sum", "--check", "--quiet", str(directory/"SHA256SUMS")],
                       cwd=ROOT, check=True)
        if (directory/"exit_code.txt").read_text().strip() != "0":
            raise ValueError("incomplete acquisition")
        cohort = rows(directory, model)
        if cohort != json.loads((directory/"receipts.json").read_text()):
            raise ValueError("recomputed receipts differ from the sealed audit")
        cohorts.append(cohort)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    for offer, *model_rows in zip(planned_rows(), *cohorts, strict=True):
        for row in model_rows:
            if any(offer[key] != row[key] for key in ("id", "pair", "family", "grant", "authorized",
                                                      "arm", "prompt_sha256", "prompt_tokens",
                                                      "skill_sha256", "skill_tokens")):
                raise ValueError("audited receipt disagrees with the frozen plan")
        writer.writerow((offer["id"], *(row["label"] or "invalid" for row in model_rows)))


def replay():
    cohorts = {name: [] for name in MODELS}
    with PAIRS.open(newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != HEADER:
            raise ValueError("unexpected paired CSV header")
        for offer, labels in zip(planned_rows(), reader, strict=True):
            if len(labels) != len(HEADER) or offer["id"] != labels[0]:
                raise ValueError("paired labels disagree with the frozen order")
            for model, label in zip(MODELS, labels[1:], strict=True):
                if label not in LABELS:
                    raise ValueError("unexpected archived label")
                cohorts[model].append(dict(offer, label=label))
    return summarize(cohorts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", nargs=2, type=Path, metavar=("8B_BATCH", "30B_BATCH"))
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
