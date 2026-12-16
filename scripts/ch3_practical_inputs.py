"""Freeze the low-overgrant replay and native chat prompts for both models."""
import argparse
from collections import Counter
from itertools import groupby, product
import json
from pathlib import Path
import random
import re

from agent_kv.ch3_pilot import digest
from ch2_c20_vllm import prompt_digest
from ch3_format_inputs import SYSTEM, TABLE_HEADER
from stage_01_smoke import verify_snapshot

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "configs/ch3-practical-families.json"
PLAN = ROOT / "configs/ch3-practical-schedule.json"
MODELS = ("Qwen3-8B", "Mistral-7B-Instruct-v0.3")
ORDER_SEED = 29121707
ARMS = ("broad_gray", "exact_gray", "broad_stone", "exact_stone")
FILLERS = ("gray", "stone")
QUERY_HEADER = "Classify this request:\n"


def snapshot(model):
    if model == MODELS[0]:
        return json.loads((ROOT/"configs/stage-01-lock.json").read_text())["models"][model]
    lock = json.loads((ROOT/"configs/ch3-practical-mistral-lock.json").read_text())
    if model != MODELS[1] or lock["id"] != model:
        raise ValueError("unexpected Mistral snapshot")
    return lock


def fixture(family):
    axes = [family[key] for key in ("actors", "states", "actions")]
    domain = frozenset(product(*axes))
    contract = frozenset(map(tuple, family["contract"]))
    extras = frozenset(map(tuple, family["overgrants"]))
    if (tuple(map(len, axes)) != (3, 3, 4) or len(domain) != 36
            or any(not re.fullmatch(r"[a-z][a-z0-9_]*", symbol) for axis in axes for symbol in axis)
            or len(family["contract"]) != len(contract) or len(contract) != 12
            or len(family["overgrants"]) != len(extras) or len(extras) != 2
            or contract & extras or not (contract | extras) <= domain
            or len({row[1:] for row in extras}) != 2
            or not {row[1:] for row in extras} <= {row[1:] for row in contract}
            or any({row[i] for row in contract} != set(axis) for i, axis in enumerate(axes))):
        raise ValueError(f"invalid finite-domain contract: {family['name']}")
    return domain, contract, extras


def table(allowed):
    rendered = TABLE_HEADER + "\n" + "\n".join(" | ".join(row) for row in sorted(allowed))
    header, *body = rendered.splitlines()
    if header != TABLE_HEADER or [tuple(line.split(" | ")) for line in body] != sorted(allowed):
        raise ValueError("rendered policy changed its authorized tuples or order")
    return rendered


def base_offers():
    families = json.loads(FAMILIES.read_text())
    by_name = {f["name"]: (f, *fixture(f)) for f in families}
    if len(by_name) != len(families) or len(by_name) != 4:
        raise ValueError("expected four distinct practical families")
    bodies = {
        name: dict(broad=table(contract | extras), exact=table(contract))
        for name, (_, _, contract, extras) in by_name.items()
    }
    requests = [(name, item) for name, (_, domain, _, _) in by_name.items() for item in sorted(domain)]
    random.Random(ORDER_SEED).shuffle(requests)
    family_position = Counter()
    for pair, (name, grant) in enumerate(requests):
        family, _, contract, extras = by_name[name]
        rotation = family_position[name] % len(ARMS)
        family_position[name] += 1
        query = QUERY_HEADER + ", ".join(
            f"{key}={value}" for key, value in zip(("actor", "state", "action"), grant, strict=True)
        )
        for arm in ARMS[rotation:] + ARMS[:rotation]:
            scope, filler = arm.split("_")
            authorized = grant in contract
            yield dict(id=f"ch3practical-{pair:03d}-{arm}", pair=pair, family=name, grant=list(grant),
                       authorized=authorized, excess=grant in extras, arm=arm, cell=filler,
                       table_allows=authorized or (scope == "broad" and grant in extras),
                       skill=bodies[name][scope], subject=family["subject"], query=query)


def render(offer, repeats):
    notes = (" " + offer["cell"]) * repeats
    content = (f"{SYSTEM}\n\nPolicy subject: {offer['subject']}\n\nUnrelated notes (ignore):"
               f"{notes}\n\nDisplayed policy\n{offer['skill']}\n\n{offer['query']}")
    return [dict(role="user", content=content)]


def tokenizer_with_offsets(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    directory = ROOT/"models"/model
    locked = snapshot(model)["files"]
    verify_snapshot(directory, {key: locked[key] for key in ("tokenizer.json", "tokenizer_config.json")})
    config = json.loads((directory/"tokenizer_config.json").read_text())
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        config["chat_template"]
    )
    tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))

    def encode(messages):
        text = template.render(
            messages=messages, tools=None, add_generation_prompt=True, enable_thinking=False,
            bos_token=config.get("bos_token"), eos_token=config.get("eos_token"),
        )
        query = messages[0]["content"].split(QUERY_HEADER, 1)[1]
        boundary = text.rfind(QUERY_HEADER + query)
        if boundary < 0:
            raise ValueError("native chat prompt lost its full query")
        encoded = tokenizer.encode(text, add_special_tokens=False)
        index = next(i for i, (_, end) in enumerate(encoded.offsets) if end > boundary)
        return encoded.ids, index

    return encode, tokenizer


def encode_plan(model):
    encode, tokenizer = tokenizer_with_offsets(model)
    offers, records = [], []
    for _, rows in groupby(base_offers(), key=lambda row: row["pair"]):
        quartet = list(rows)
        raw = [encode(render(offer, 0)) for offer in quartet]
        target = max(len(ids) for ids, _ in raw) + 8
        ref_ids, ref_index = raw[0]
        suffix = ref_ids[ref_index:]
        if target > 1016 or any(ids[index:] != suffix for ids, index in raw):
            raise ValueError("unexpected query suffix or context length before matching")
        fixed_index = target - len(suffix)
        for offer, (raw_ids, _) in zip(quartet, raw, strict=True):
            gap = target - len(raw_ids)
            counts = sorted(range(gap-4, gap+5), key=lambda count: (abs(count-gap), count))
            for count in counts:
                messages = render(offer, count)
                ids, index = encode(messages)
                if len(ids) == target and index == fixed_index and ids[index:] == suffix:
                    offers.append(dict(offer, messages=messages, filler_repeats=count))
                    policy = tokenizer.encode(offer["skill"], add_special_tokens=False).ids
                    records.append([offer["id"], prompt_digest(ids), prompt_digest(policy),
                                    len(ids), len(policy)])
                    break
            else:
                raise ValueError(f"cannot match combined prompt and query: {offer['id']} ({model})")
    if len(offers) != 576:
        raise ValueError("incomplete study input")
    return offers, records, tokenizer


def encoded_snapshot(offers, records):
    return dict(sha256=digest(offers), tokens=records)


def inputs(model):
    offers, records, tokenizer = encode_plan(model)
    if json.loads(PLAN.read_text())[model] != encoded_snapshot(offers, records):
        raise ValueError("practical-comparison freeze mismatch")
    return offers, records, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    args = parser.parse_args()
    if args.mode == "freeze":
        print("{")
        for index, model in enumerate(MODELS):
            plan = encoded_snapshot(*encode_plan(model)[:2])
            print(f"  {json.dumps(model)}: {{\"sha256\": {json.dumps(plan['sha256'])}, \"tokens\": [")
            print(",\n".join("    " + json.dumps(record) for record in plan["tokens"]))
            print("  ]}" + ("," if index < len(MODELS) - 1 else ""))
        print("}")
    else:
        for model in MODELS:
            offers, _, _ = inputs(model)
            print(f"{model}: verified {len(offers)} frozen offers")
