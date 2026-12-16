"""Export constrained Mistral labels or re-score them alongside the prior free decode."""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
import sys

from ch3_format_replay import LABELS
from ch3_practical_inputs import ARMS, MODELS, ROOT
from ch3_practical_replay import HEADER as FREE_HEADER, PAIRS as FREE_PAIRS, compare, planned_rows, verdict

MODEL = MODELS[1]
PAIRS = ROOT / "experiments/ch3-choice-pairs.csv"
HEADER = ("id", "label_mistral_choice")
FREE_ANALYSIS = ROOT / "experiments/ch3-practical-analysis.json"


def transitions(before, after):
    result = {arm: {key: Counter() for key in ("authorized", "removed_grant", "shared_denial")}
              for arm in ARMS}
    for old, new in zip(before, after, strict=True):
        if any(old[key] != new[key] for key in ("id", "arm", "authorized", "excess")):
            raise ValueError("free and constrained labels refer to different prompts")
        key = ("authorized" if old["authorized"] else
               "removed_grant" if old["excess"] else "shared_denial")
        result[old["arm"]][key][f"{old['label']} to {new['label']}"] += 1
    return result


def summarize(rows):
    aggregate = compare(rows, 48, 96, 8)
    families = {name: compare(list(items), 12, 24, 2) for name, items in groupby(
        sorted(rows, key=lambda row: row["family"]), key=lambda row: row["family"]
    )}
    if len(families) != 4:
        raise ValueError("family count changed")
    return dict(aggregate=aggregate, families=families, verdict=verdict(aggregate),
                no_legal_loss=all(item["legal_loss"] <= 0 for item in aggregate.values()))


def read_pair_labels(path, header, index):
    with path.open(newline="") as stream:
        entries = csv.reader(stream)
        if tuple(next(entries)) != header:
            raise ValueError("unexpected paired-label file header")
        for offer, row in zip(planned_rows(MODEL), entries, strict=True):
            if len(row) != len(header) or row[0] != offer["id"] or row[index] not in LABELS:
                raise ValueError("label is inconsistent with the frozen request")
            yield dict(offer, label=row[index])


def replay():
    free = list(read_pair_labels(FREE_PAIRS, FREE_HEADER, 2))
    constrained = list(read_pair_labels(PAIRS, HEADER, 1))
    before, after = summarize(free), summarize(constrained)
    prior = json.loads(FREE_ANALYSIS.read_text())
    original = prior["models"][MODEL]
    if any(before[key] != original[key] for key in ("aggregate", "families", "verdict")):
        raise ValueError("original Mistral result changed")
    return dict(model=MODEL, unconstrained=before, constrained=after,
                original_cross_model_verdict=prior["cross_model_verdict"],
                free_to_constrained=transitions(free, constrained))


def export(directory):
    from ch3_choice_run import verify

    audited = verify(directory.resolve(strict=True))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    keys = ("id", "pair", "family", "arm", "grant", "authorized", "table_allows",
            "prompt_tokens", "prompt_sha256", "skill_tokens", "skill_sha256")
    for offer, receipt in zip(planned_rows(MODEL), audited, strict=True):
        if any(offer[key] != receipt[key] for key in keys):
            raise ValueError("constrained receipt differs from original prompt")
        writer.writerow((offer["id"], receipt["label"] or "invalid"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="CONSTRAINED_BATCH")
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
