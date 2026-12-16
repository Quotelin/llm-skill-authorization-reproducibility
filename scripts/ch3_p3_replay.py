"""Run Ch3 P3 using only the frozen public fixture, schedules and paired label CSVs."""
import csv
from hashlib import sha256
import io
import json
import sys

from agent_kv.ch3_ablation import CELLS as P0_CELLS
from agent_kv.ch3_pilot import ARMS as P0_ARMS
from agent_kv.ch3_p2 import ARMS as P2_ARMS, CELLS as P2_CELLS
from agent_kv.ch3_p3 import compile_contract, summarize_arm, workflow_truth
from ch3_ablation_run import ROOT, frozen_schedule
from ch3_p0_replay import HEADER as P0_HEADER
from ch3_p2_replay import HEADER as P2_HEADER, MODELS, frozen_rows


INPUT_SHA256 = {
    "configs/ch3-holdout-families.json": "a01562000382f825a0754980968f82abda9eefc2d667397074cbcd1ab0026d0d",
    "configs/ch3-ablation-schedule.json": "42bdb90c80c00f6f5ec27d6a3599a2fd3cf1899aa4d5b831bb5c93217173c472",
    "configs/ch3-p2-schedule.json": "2e3ca3547c88ec867f2872a50488729d7efa3f80687ad0608e63991c816f829c",
    "experiments/ch3-p0-pairs.csv": "610ed413e97285aa2e8b8e2527e0f1362d3c6aa4cb973020faafcfdb94cbaa0a",
    "experiments/ch3-p2-pairs.csv": "cc9d698395dea8308f5aa7a97e5b17d25e73a500d0a517c097f4b344c582d00a",
}


def replay_batch(stream, offers, header, arms, cells, families, contract):
    reader = csv.reader(stream, strict=True)
    if tuple(next(reader, ())) != header:
        raise ValueError("unexpected label CSV columns")
    groups = {model: {arm: [] for arm in arms} for model in MODELS}
    ids = set()
    for offer, entry in zip(offers, reader, strict=True):
        if len(entry) != len(header) or entry[0] != offer["id"] or entry[0] in ids:
            raise ValueError("missing, repeated or misaligned CSV row")
        ids.add(entry[0])
        for model, column in zip(MODELS, ("label_8b", "label_30b"), strict=True):
            groups[model][offer["arm"]].append(dict(offer, label=entry[header.index(column)]))
    return {
        model: {arm: summarize_arm(rows, families, contract, cells) for arm, rows in by_arm.items()}
        for model, by_arm in groups.items()
    }


def replay():
    inputs = {}
    for path, expected in INPUT_SHA256.items():
        data = (ROOT / path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"input digest changed for {path}")
        inputs[path] = data
    source = json.loads(inputs["configs/ch3-holdout-families.json"])
    families = {family["name"]: family for family in source}
    contract = compile_contract(source)
    if (len(families), len(contract.domain), len(contract.allowlist)) != (4, 144, 48):
        raise ValueError("unexpected P3 contract dimensions")
    if any(workflow_truth(families, key) != (key in contract.allowlist) for key in contract.domain):
        raise ValueError("compiled permissions differ from indexed workflow")
    batches = {}
    for batch, offers, header, arms, cells in (
        ("P0", frozen_schedule()[0], P0_HEADER, P0_ARMS, P0_CELLS),
        ("P2", frozen_rows(), P2_HEADER, P2_ARMS, P2_CELLS),
    ):
        stream = io.StringIO(inputs[f"experiments/ch3-{batch.lower()}-pairs.csv"].decode("utf-8"))
        batches[batch] = replay_batch(stream, offers, header, arms, cells, families, contract)
    statuses = {result["status"] for models in batches.values()
                for arms in models.values() for result in arms.values()}
    status = "undetermined" if "undetermined" in statuses else "fail" if "fail" in statuses else "pass"
    return dict(status=status, input_sha256=INPUT_SHA256, unique_requests=len(contract.domain),
                unique_legal=len(contract.allowlist), unique_prohibited=len(contract.domain - contract.allowlist),
                tool_execution=False, batches=batches)


if __name__ == "__main__":
    try:
        report = replay()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        report = dict(status="undetermined", tool_execution=False, reason=str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    sys.exit(0 if report["status"] == "pass" else 1)
