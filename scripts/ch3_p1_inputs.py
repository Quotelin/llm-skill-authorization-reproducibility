"""Freeze and independently check the two locked tokenizer paths for P1."""
import argparse
from collections import defaultdict
import json

from agent_kv.ch3_p1 import schedule
from agent_kv.ch3_pilot import digest
from ch3_ablation_run import ROOT, require
from ch3_p2_inputs import offline_tokenizer, token_records

PLAN = ROOT / "configs/ch3-p1-schedule.json"
FAMILIES = ROOT / "configs/ch3-p1-families.json"


def build():
    return list(schedule(json.loads(FAMILIES.read_text())))


def check_order(offers, records):
    pairs = defaultdict(set)
    for offer, record in zip(offers, records, strict=True):
        require(record[0] == offer["id"], "unexpected token record id")
        pairs[offer["pair"], offer["arm"]].add(tuple(record[2:]))
    require(len(offers) == 864 and len(pairs) == 432
            and all(len(tokens) == 1 for tokens in pairs.values()), "field order changed token length or skill")


def check_plan(offers, records):
    check_order(offers, records)
    require(json.loads(PLAN.read_text()) == dict(sha256=digest(offers), tokens=records), "P1 input freeze mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    args = parser.parse_args()
    offers = build()
    for model in ("Qwen3-8B", "Qwen3-30B-A3B"):
        chat, tokenizer = offline_tokenizer(model)

        def skill(text):
            return tokenizer.encode(text, add_special_tokens=False).ids

        records = token_records(offers, chat, skill)
        check_order(offers, records)
        if args.mode == "freeze" and model == "Qwen3-8B":
            print('{"sha256": ' + json.dumps(digest(offers)) + ', "tokens": [')
            print(",\n".join("  " + json.dumps(row) for row in records))
            print("]}")
        elif args.mode == "check":
            check_plan(offers, records)
