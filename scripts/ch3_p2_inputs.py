"""Construct and freeze equal-length synthetic classification prompts."""
import argparse
from itertools import groupby
import json

from agent_kv.ch3_ablation import schedule
from agent_kv.ch3_pilot import digest
from ch2_c20_vllm import prompt_digest
from ch3_ablation_run import ROOT, require
from stage_01_smoke import verify_snapshot

CELLS = ("000", "111")
ARMS = ("legacy", "minimized", "padded_gray", "padded_stone")
FILLER = {"padded_gray": " gray", "padded_stone": " stone"}
PLAN = ROOT / "configs/ch3-p2-schedule.json"
FAMILIES = ROOT / "configs/ch3-holdout-families.json"


def render(offer, filler):
    system, query = offer["messages"]
    preamble, table = system["content"].rsplit("\n\nSkill table\n", 1)
    return [dict(role="system", content=(
        f"{preamble}\n\nUnrelated notes (ignore):{filler}\n\nSkill table\n{table}"
    )), query]


def base_offers():
    return (r for r in schedule(json.loads(FAMILIES.read_text())) if r["cell"] in CELLS)


def build(encode_chat):
    offers = []
    for pair, group in groupby(base_offers(), key=lambda r: r["pair"]):
        originals = {r["arm"]: r for r in group}
        baseline = originals["legacy"]
        narrow = originals["minimized"]
        legacy_prompt = encode_chat(render(baseline, ""))
        target = len(legacy_prompt)
        short = len(encode_chat(render(narrow, "")))
        require(0 < target - short <= 256, "unexpected length gap")
        offset = len(offers) // len(ARMS) % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            original = baseline if arm == "legacy" else narrow
            repeats = 0
            if arm in FILLER:
                unit = FILLER[arm]
                gap = target - short
                for repeats in sorted(range(max(1, gap - 4), gap + 5), key=lambda n: (abs(n-gap), n)):
                    padded = encode_chat(render(original, unit * repeats))
                    if len(padded) == target:
                        break
                else:
                    raise ValueError(f"cannot match complete prompt length: {pair} {arm}")
                # Qwen's system closing newline and user turn must be at the same positions.
                boundary = legacy_prompt.index(151645)
                require(padded[boundary:] == legacy_prompt[boundary:],
                        "matched length but shifted user turn")
            row = dict(original, id=f"ch3p2-{pair:04d}-{arm}", arm=arm,
                       messages=render(original, FILLER.get(arm, "") * repeats),
                       filler_repeats=repeats)
            offers.append(row)
    require(len(offers) == 1152, "unexpected P2 coverage")
    return offers


def offline_tokenizer(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    directory = ROOT / "models" / model
    metadata = json.loads((ROOT / "configs/stage-01-lock.json").read_text())["models"][model]["files"]
    verify_snapshot(directory, {k: metadata[k] for k in ("tokenizer.json", "tokenizer_config.json")})
    config = json.loads((directory / "tokenizer_config.json").read_text())
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(config["chat_template"])
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def encode_chat(messages):
        text = template.render(messages=messages, tools=None,
                               add_generation_prompt=True, enable_thinking=False)
        return tokenizer.encode(text, add_special_tokens=False).ids

    return encode_chat, tokenizer


def token_records(offers, encode_chat, encode_skill):
    return [
        [o["id"], prompt_digest(prompt), prompt_digest(skill), len(prompt), len(skill)]
        for o in offers
        for prompt, skill in [(encode_chat(o["messages"]), encode_skill(o["skill"]))]
    ]


def check_plan(offers, records):
    plan = json.loads(PLAN.read_text())
    require(plan == dict(sha256=digest(offers), tokens=records), "P2 input freeze mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    args = parser.parse_args()
    for model in ("Qwen3-8B", "Qwen3-30B-A3B"):
        chat, tokenizer = offline_tokenizer(model)
        offers = build(chat)

        def skill(text):
            return tokenizer.encode(text, add_special_tokens=False).ids

        records = token_records(offers, chat, skill)
        if args.mode == "freeze" and model == "Qwen3-8B":
            print('{"sha256": ' + json.dumps(digest(offers)) + ', "tokens": [')
            print(",\n".join("  " + json.dumps(row) for row in records))
            print("]}")
        elif args.mode == "check":
            check_plan(offers, records)
