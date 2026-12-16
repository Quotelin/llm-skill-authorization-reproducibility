"""Freeze inputs, execute local SQLite fixture episodes, and replay receipts."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from agent_kv.ch3_pilot import digest
from agent_kv.ch3_stateful import ARMS, MODEL_ARMS, Store, compile_policies, messages, run_episode, summarize
from ch2_c20_vllm import prompt_digest
from ch3_ablation_run import ROOT, require
from ch3_p2_inputs import offline_tokenizer

POLICY = ROOT / "configs/ch3-stateful-policy.json"
WORKLOAD = ROOT / "configs/ch3-stateful-workload.json"
PROMPTS = ROOT / "configs/ch3-stateful-prompts.json"
MODELS = ("Qwen3-8B", "Qwen3-30B-A3B")


def fixtures():
    policies = compile_policies(json.loads(POLICY.read_text()))
    episodes = json.loads(WORKLOAD.read_text())["episodes"]
    require(len(episodes) == len({r["id"] for r in episodes}) == 16
            and sum(len(r["steps"]) for r in episodes) == 73
            and sum(len(r["expected_events"]) for r in episodes) == 45,
            "unexpected episode coverage")
    for row in episodes:
        policy = policies[row["family"]]
        actions = {action for _, action in policy["next_state"]}
        require(row["initial"] in policy["states"] and all(
            s["role"] in policy["roles"] and s["action"] in actions for s in row["steps"]
        ), "request outside finite domain")
    return policies, episodes


def prompt_manifest(encode):
    policies, episodes = fixtures()
    manifest = {}
    for episode in episodes:
        family = episode["family"]
        policy = policies[family]
        for request in episode["steps"]:
            for state in policy["states"]:
                for arm in MODEL_ARMS:
                    prompt = messages(family, state, request["action"], request["role"], arm, policy)
                    tokens = encode(prompt)
                    require(0 < len(tokens) <= 1016, "prompt exceeds context")
                    manifest[digest(prompt)] = [prompt_digest(tokens), len(tokens)]
    return manifest


def validate_prompt(identifier, prompt, receipt, frozen):
    prompt_sha, length = frozen[digest(prompt)]
    require(receipt["request_id"] == identifier and receipt["prompt_sha256"] == prompt_sha
            and receipt["prompt_tokens"] == length and receipt["cache_hit_tokens"] == 0,
            "prompt or cache receipt differs from freeze")
    if "prompt_ids" in receipt:
        require(len(receipt["prompt_ids"]) == length and
                prompt_digest(receipt["prompt_ids"]) == prompt_sha
                and 0 < len(receipt["token_ids"]) == receipt["completion_tokens"] <= 8,
                "corrupt token receipt")


def run_all(connection, classify, emit=lambda *args, **kwargs: None):
    policies, episodes = fixtures()
    frozen = json.loads(PROMPTS.read_text())
    store = Store(connection)
    results = []

    def checked(identifier, prompt):
        receipt = classify(identifier, prompt)
        validate_prompt(identifier, prompt, receipt, frozen)
        return receipt

    for index, episode in enumerate(episodes):
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            row = run_episode(episode, arm, policies[episode["family"]], store, checked)
            results.append(row)
            emit("trajectory", **row)
        if (index + 1) % 4 == 0:
            emit("progress", episodes=index + 1)
    summary = summarize(results)
    emit("finished", trajectories=len(results), attempted_requests=3*73, model_outputs=2*73)
    return results, summary


def preflight():
    policies, episodes = fixtures()
    with closing(sqlite3.connect(":memory:")) as conn:
        store = Store(conn)
        for episode in episodes:
            row = run_episode(episode, "contract_only", policies[episode["family"]], store, None)
            require(row["outcome"]["task_success"]
                    and all(not s["committed"] or s["contract_allows"] for s in row["steps"]),
                    "policy and independent expected outcome disagree")


def acquire(log, classify, output, model_name):
    print(f"{model_name}: begin 16 synthetic SQLite episodes per arm", flush=True)

    def emit(event, **fields):
        log.emit(event, **fields)
        if event == "progress":
            print(f"{model_name}: completed {fields['episodes']}/16 matched episodes", flush=True)

    database = output/"fixtures.sqlite3"
    require(not database.exists(), "database already exists")
    with closing(sqlite3.connect(database)) as conn:
        run_all(conn, classify, emit)


def stable_tables(conn):
    return (
        conn.execute("SELECT * FROM worlds ORDER BY episode, arm").fetchall(),
        conn.execute("SELECT * FROM events ORDER BY episode, arm, step").fetchall(),
    )


def audit(output, model_name):
    events = [json.loads(line) for line in (output/"events.jsonl").read_text().splitlines()]
    _, tokenizer = offline_tokenizer(model_name)
    receipts = iter(s["receipt"] for e in events if e["event"] == "trajectory"
                    for s in e["steps"] if s["receipt"] is not None)
    logged = []

    def verify(identifier, prompt):
        receipt = next(receipts)
        require("prompt_ids" in receipt and tokenizer.decode(receipt["token_ids"], skip_special_tokens=True)
                == receipt["text"], f"output text cannot be re-decoded: {identifier}")
        return receipt

    def emit(event, **fields):
        logged.append(dict(event=event, **fields))

    db = output/"fixtures.sqlite3"
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as actual:
        with closing(sqlite3.connect(":memory:")) as fresh:
            _, summary = run_all(fresh, verify, emit)
            require(stable_tables(actual) == stable_tables(fresh), "persisted SQLite rows differ from replay")
    require(next(receipts, None) is None and events[2:] == logged, "incomplete or inconsistent trajectory log")
    return summary


def portable(receipts):
    rows = iter(receipts)
    with closing(sqlite3.connect(":memory:")) as conn:
        _, summary = run_all(conn, lambda identifier, prompt: next(rows))
    require(next(rows, None) is None, "surplus model receipts")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check"))
    args = parser.parse_args()
    preflight()
    for model in MODELS:
        chat, _ = offline_tokenizer(model)
        manifest = prompt_manifest(chat)
        if args.mode == "freeze" and model == MODELS[0]:
            print(json.dumps(manifest, indent=2, sort_keys=True))
        elif args.mode == "check":
            require(json.loads(PROMPTS.read_text()) == manifest, "model inputs disagree with freeze")
