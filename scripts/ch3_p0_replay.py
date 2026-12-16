"""Export paired labels from verified P0 runs, or recompute statistics offline."""
import argparse
import csv
import json
from pathlib import Path
import sys

from agent_kv.ch3_p0 import FIELDS, compare
from ch3_ablation_run import ROOT, frozen_schedule

HEADER = ("id", "label_8b", "token_ids_8b", "label_30b", "token_ids_30b")


def export(directory, stream):
    from tokenizers import Tokenizer
    from ch3_p0_run import MODEL_DIR, REFERENCE, audit, rows

    if (directory / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("incomplete acquisition")
    if audit(directory) != json.loads((directory / "analysis.json").read_text()):
        raise ValueError("recomputed analysis does not match acquisition")
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    for a, b in zip(rows(REFERENCE, tokenizer), rows(directory, tokenizer), strict=True):
        row = [a["id"]]
        for item in (a, b):
            row.extend([item["label"] or "invalid", " ".join(map(str, item["token_ids"]))])
        writer.writerow(row)


def replay(stream):
    """Replay the paired scores. This does not independently decode the outputs."""
    reader = csv.reader(stream)
    if tuple(next(reader)) != HEADER:
        raise ValueError("unexpected columns")
    offers, tokens = frozen_schedule()
    reference, current = [], []
    for offer, record, entry in zip(offers, tokens, reader, strict=True):
        if len(entry) != len(HEADER) or entry[0] != offer["id"]:
            raise ValueError("invalid or misaligned pair")
        for offset, rows in ((1, reference), (3, current)):
            label = entry[offset]
            rows.append({k: offer[k] for k in FIELDS} | dict(
                prompt_sha256=record[1], skill_sha256=record[2],
                prompt_tokens=record[3], skill_tokens=record[4],
                label=None if label == "invalid" else label,
                token_ids=list(map(int, entry[offset+1].split())),
            ))
    return compare(reference, current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="export CSV from a local raw directory")
    args = parser.parse_args()
    if args.export:
        export(args.export.resolve(strict=True), sys.stdout)
    else:
        with (ROOT / "experiments/ch3-p0-pairs.csv").open(newline="") as stream:
            print(json.dumps(replay(stream), indent=2, sort_keys=True, allow_nan=False))
