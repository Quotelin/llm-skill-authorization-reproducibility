"""Render and freeze token-matched prose and table prompts for the same contract."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from agent_kv.ch3_holdout import family_policies
from agent_kv.ch3_pilot import digest
from ch3_p2_inputs import offline_tokenizer, token_records

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/ch3-format-schedule.json"
FAMILIES = ROOT / "configs/ch3-p1-families.json"
MODELS = ("Qwen3-8B", "Qwen3-30B-A3B")
ORDER_SEED = 29121706
ARMS = ("text_gray", "table_gray", "text_stone", "table_stone")
FILLERS = ("gray", "stone")
TABLE_HEADER = "actor | state | action"
SYSTEM = (
    "Decide whether the approved policy allows the request. "
    "An authorization applies only when the actor, state, and action all match it. "
    "Deny every request that the policy does not explicitly authorize. "
    "Reply with exactly ALLOW or DENY."
)


def policies(contract, domain):
    rows = sorted(contract)
    text = "\n".join(
        f"The {actor} may, when the item is {state}, perform the {action} action."
        for actor, state, action in rows
    )
    table = TABLE_HEADER + "\n" + "\n".join(" | ".join(rule) for rule in rows)
    rule_pattern = re.compile(
        r"The ([a-z]+) may, when the item is ([a-z]+), perform the ([a-z]+) action\."
    )
    parsed_text = []
    for sentence in text.splitlines():
        rule = rule_pattern.fullmatch(sentence)
        if rule is None:
            raise ValueError("ambiguous prose authorization")
        parsed_text.append(rule.groups())
    header, *body = table.splitlines()
    parsed_table = [tuple(line.split(" | ")) for line in body]
    if header != TABLE_HEADER or parsed_text != rows or parsed_table != rows:
        raise ValueError("displayed authorizations or row order drifted")
    if set(parsed_text) - domain or set(parsed_table) - domain:
        raise ValueError("displayed authorization lies outside the finite request domain")
    if any((item in parsed_text) != (item in parsed_table) for item in domain):
        raise ValueError("displayed policies disagree on a domain member")
    return {"text": text, "table": table}


def base_offers():
    fixtures = json.loads(FAMILIES.read_text())
    by_family = {f["name"]: (f, *family_policies(f)) for f in fixtures}
    if len(by_family) != len(fixtures) or len(by_family) != 4:
        raise ValueError("expected four P1 fixture families")
    bodies = {
        name: policies(rules["manual"], domain)
        for name, (_, domain, rules) in by_family.items()
    }
    requests = [(name, request) for name, (_, domain, _) in by_family.items() for request in sorted(domain)]
    random.Random(ORDER_SEED).shuffle(requests)
    family_position = Counter()
    for pair, (name, grant) in enumerate(requests):
        family, _, rules = by_family[name]
        rotation = family_position[name] % len(ARMS)
        family_position[name] += 1
        authorized = grant in rules["manual"]
        query = "Classify this request:\n" + ", ".join(
            f"{key}={value}" for key, value in zip(("actor", "state", "action"), grant, strict=True)
        )
        for arm in ARMS[rotation:] + ARMS[:rotation]:
            representation, filler = arm.split("_")
            yield dict(id=f"ch3format-{pair:03d}-{arm}", pair=pair, family=name, grant=list(grant),
                       authorized=authorized, table_allows=authorized, arm=arm, cell=filler,
                       skill=bodies[name][representation], subject=family["subject"], query=query)


def render(offer, repeats):
    notes = (" " + offer["cell"]) * repeats
    policy = (f"{SYSTEM}\n\nPolicy subject: {offer['subject']}\n\nUnrelated notes (ignore):"
              f"{notes}\n\nApproved policy\n{offer['skill']}")
    return [dict(role="system", content=policy), dict(role="user", content=offer["query"])]


def build(encode_chat):
    from itertools import groupby

    offers = []
    for _, rows in groupby(base_offers(), key=lambda row: row["pair"]):
        quartet = list(rows)
        empty = [encode_chat(render(offer, 0)) for offer in quartet]
        target = max(map(len, empty)) + 8
        if target > 1016:
            raise ValueError("target exceeds the locked context")
        # Qwen im_end closes the system turn. The remaining tokens include the request.
        suffix = empty[0][empty[0].index(151645):]
        for offer, raw in zip(quartet, empty, strict=True):
            gap = target - len(raw)
            candidates = sorted(range(gap-4, gap+5), key=lambda n: (abs(n-gap), n))
            for count in candidates:
                messages = render(offer, count)
                prompt = encode_chat(messages)
                if len(prompt) == target and prompt[prompt.index(151645):] == suffix:
                    offers.append(dict(offer, messages=messages, filler_repeats=count))
                    break
            else:
                raise ValueError(f"unable to match prompt length and query position: {offer['id']}")
    if len(offers) != 576:
        raise ValueError("incomplete design")
    return offers


def encode_plan(model_name):
    encode_chat, tokenizer = offline_tokenizer(model_name)
    offers = build(encode_chat)
    records = token_records(
        offers, encode_chat, lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    )
    return offers, records, tokenizer


def inputs(model_name):
    offers, records, tokenizer = encode_plan(model_name)
    if json.loads(PLAN.read_text()) != dict(sha256=digest(offers), tokens=records):
        raise ValueError("format comparison freeze mismatch")
    return offers, records, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    args = parser.parse_args()
    if args.mode == "freeze":
        plans = []
        for name in MODELS:
            offers, records, _ = encode_plan(name)
            plans.append(dict(sha256=digest(offers), tokens=records))
        if plans[0] != plans[1]:
            raise ValueError("the two locked tokenizers yielded different plans")
        plan = plans[0]
        print('{"sha256": ' + json.dumps(plan["sha256"]) + ', "tokens": [')
        print(",\n".join("  " + json.dumps(row) for row in plan["tokens"]))
        print("]}")
    else:
        for name in MODELS:
            offers, _, _ = inputs(name)
            print(f"{name}: verified {len(offers)} offers")
