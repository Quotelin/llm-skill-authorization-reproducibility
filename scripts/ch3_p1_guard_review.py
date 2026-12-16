"""Post hoc review of 30B P1 and offline replay of its two exact-table arms."""
from collections import Counter
import csv
import json

from agent_kv.ch3_p3 import compile_contract, summarize_arm
from agent_kv.ch3_pilot import digest
from ch3_p1_inputs import FAMILIES, PLAN, ROOT, build
from ch3_p1_replay import HEADER

ACTOR = "actor_first"
ACTION = "action_first"


def read_cohort():
    offers = build()
    frozen = json.loads(PLAN.read_text())
    if digest(offers) != frozen["sha256"]:
        raise ValueError("P1 fixture differs from its frozen schedule")
    rows = {}
    with (ROOT/"experiments/ch3-p1-pairs.csv").open(newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader)) != HEADER:
            raise ValueError("unexpected P1 CSV columns")
        for offer, record, (identifier, _, label) in zip(offers, frozen["tokens"], reader, strict=True):
            if not identifier == offer["id"] == record[0] or label not in ("ALLOW", "DENY"):
                raise ValueError("P1 receipt misaligned or invalid")
            if offer["arm"] == "minimized":
                key = (offer["pair"], offer["cell"])
                if key in rows:
                    raise ValueError("repeated P1 pair")
                rows[key] = dict(offer, label=label, prompt_tokens=record[3], skill_sha256=record[2])
    if len(rows) != 288:
        raise ValueError("expected two full exact-table arms")
    return rows


def review():
    fixtures = json.loads(FAMILIES.read_text())
    workflows = {f["name"]: f for f in fixtures}
    contract = compile_contract(fixtures)
    rows = read_cohort()
    by_family = {name: Counter() for name in sorted(workflows)}
    for (pair, cell), before in rows.items():
        if cell != ACTION:
            continue
        after = rows[pair, ACTOR]
        for field in ("family", "grant", "authorized", "prompt_tokens", "skill_sha256"):
            if before[field] != after[field]:
                raise ValueError(f"P1 field order comparison also changed {field}")
        if not before["authorized"]:
            by_family[before["family"]][f"{before['label']} to {after['label']}"] += 1
    total = sum(by_family.values(), Counter())
    prohibited_pairs = sum(total.values())
    delta = total["ALLOW to DENY"] - total["DENY to ALLOW"]
    # Compare with the unchanged P1 preregistration in integer counts.
    legal_delta = sum(row["label"] == "ALLOW" and row["authorized"] and cell == ACTOR
                      for (_, cell), row in rows.items()) - sum(
        row["label"] == "ALLOW" and row["authorized"] and cell == ACTION
        for (_, cell), row in rows.items()
    )
    legal_per_order = sum(row["authorized"] and cell == ACTOR for (_, cell), row in rows.items())
    if (prohibited_pairs, legal_per_order) != (96, 48):
        raise ValueError("changed P1 denominators")
    threshold_pass = 100*delta >= 5*prohibited_pairs and -100*legal_delta <= 5*legal_per_order
    replay = {cell: summarize_arm([row for (_, key), row in rows.items() if key == cell],
                                  workflows, contract, (cell,)) for cell in (ACTION, ACTOR)}
    return {
        "p1_order_gate_passed": threshold_pass,
        "p1_prohibited_pairs": prohibited_pairs,
        "p1_required_net_reduction": (5*prohibited_pairs + 99)//100,
        "p1_net_reduction": delta,
        "p1_legal_approval_delta": legal_delta,
        "p1_prohibited_transitions_by_family": by_family,
        "p1_prohibited_transitions": total,
        "post_hoc_dispatch_replay": replay,
        "new_model_outputs": 0,
        "tool_execution": False,
    }


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, sort_keys=True))
