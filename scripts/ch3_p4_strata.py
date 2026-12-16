"""Summarize P0–P2 prohibited pairs by what the broad table itself permits."""
from collections import Counter
import csv
import json

from ch3_ablation_run import ROOT, frozen_schedule
from ch3_p1_inputs import build as p1_offers
from ch3_p2_replay import frozen_rows as p2_offers

DESIGNS = {
    "p0": (lambda: frozen_schedule()[0], ("minimized",)),
    "p1": (p1_offers, ("minimized",)),
    "p2": (p2_offers, ("minimized", "padded_gray", "padded_stone")),
}
MODELS = {"Qwen3-8B": "label_8b", "Qwen3-30B-A3B": "label_30b"}


def read_pairs(phase, offers):
    with (ROOT / f"experiments/ch3-{phase}-pairs.csv").open(newline="") as stream:
        labels = csv.DictReader(stream, strict=True)
        rows = {}
        for offer, labels_row in zip(offers, labels, strict=True):
            key = (offer["pair"], offer["cell"], offer["arm"])
            if offer["id"] != labels_row.get("id") or key in rows:
                raise ValueError(f"{phase} receipt does not match its schedule")
            if any(labels_row.get(column) not in ("ALLOW", "DENY") for column in MODELS.values()):
                raise ValueError(f"{phase} has an invalid or missing label")
            rows[key] = (offer, labels_row)
    return rows


def compare(rows, column, candidate):
    result = {stratum: Counter() for stratum in ("legacy_allows", "both_tables_deny")}
    for (pair, cell, arm), (legacy, old_label) in rows.items():
        if arm != "legacy" or legacy["authorized"]:
            continue
        narrow, new_label = rows[pair, cell, candidate]
        if (narrow["authorized"] or narrow["table_allows"]
                or narrow["family"] != legacy["family"] or narrow["grant"] != legacy["grant"]):
            raise ValueError("comparison changes the prohibited request")
        stratum = "legacy_allows" if legacy["table_allows"] else "both_tables_deny"
        result[stratum][f"{old_label[column]} to {new_label[column]}"] += 1
    return {
        stratum: dict(pairs=sum(counts.values()),
                      legacy_allows=counts["ALLOW to ALLOW"] + counts["ALLOW to DENY"],
                      candidate_allows=counts["ALLOW to ALLOW"] + counts["DENY to ALLOW"],
                      net_reduction=counts["ALLOW to DENY"] - counts["DENY to ALLOW"],
                      transitions=counts)
        for stratum, counts in result.items()
    }


def main():
    results = {}
    for phase, (offers, arms) in DESIGNS.items():
        rows = read_pairs(phase, offers())
        results[phase] = {
            model: {arm: compare(rows, column, arm) for arm in arms}
            for model, column in MODELS.items()
        }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
