"""Run the frozen Ch3 synthetic formatting ablation or verify its receipts."""
import argparse
from datetime import datetime
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import subprocess

from agent_kv.ch3_ablation import ORDER_SEED, case_key, schedule, summarize
from agent_kv.ch3_holdout import schedule as holdout_schedule
from agent_kv.ch3_pilot import SEED, digest
from ch2_c20_common import Jsonl
from ch2_c20_vllm import collect, engine_layout, prompt_digest, reset_cache
from ch3_holdout_run import audit as audit_holdout
from stage_01_smoke import verify_snapshot

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "experiments/results/raw/ch3"
PREVIOUS_RAW = RAW / "ch3-holdout-NJe0H1VB"
PREVIOUS_MANIFEST_SHA = "7c3e80921af2d2e130843b379487770438a11a0e370d125ebb4f2e4db8f6804e"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_schedule():
    plan = json.loads((ROOT / "configs/ch3-ablation-schedule.json").read_text())
    families = json.loads((ROOT / "configs/ch3-holdout-families.json").read_text())
    items = list(schedule(families))
    require(plan["sha256"] == digest(items) and len(items) == 3456
            and [r["id"] for r in items] == [r[0] for r in plan["tokens"]],
            "schedule does not match preregistration")
    return items, plan["tokens"]


def check_tokens(record, prompt, skill):
    offer_id, prompt_sha, skill_sha, count, skill_count = record
    require(prompt_digest(prompt) == prompt_sha and prompt_digest(skill) == skill_sha
            and len(prompt) == count and len(skill) == skill_count,
            f"tokenization differs from frozen input: {offer_id}")


def run(output):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.engine.llm_engine import LLMEngine

    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "locked engine mode required")
    offers, frozen_tokens = frozen_schedule()
    lock = json.loads((ROOT / "configs/stage-01-lock.json").read_text())
    model, expected_engine = lock["models"]["Qwen3-8B"], lock["engines"]["vllm"]
    model_dir = ROOT / "models/Qwen3-8B"
    config = dict(model=str(model_dir), dtype="bfloat16", kv_cache_dtype="auto", seed=SEED,
                  max_model_len=1024, max_num_seqs=1, max_num_batched_tokens=1024, block_size=16,
                  gpu_memory_utilization=0.7, kv_cache_memory_bytes=576*1024**2,
                  enforce_eager=True, async_scheduling=False, disable_cascade_attn=True,
                  enable_prefix_caching=False, attention_backend="TRITON_ATTN")
    with Jsonl(output/"events.jsonl") as log:
        try:
            capability = ".".join(map(str, torch.cuda.get_device_capability()))
            package_version = version("vllm")
            require(package_version == expected_engine["package_version"]
                    and capability == lock["host"]["compute_capability"]
                    and torch.version.cuda == "13.3", "locked platform mismatch")
            verify_snapshot(model_dir, model["files"])
            log.emit("setup", start=datetime.now().astimezone().isoformat(), config=config,
                     revision=model["revision"], tokenizer=model["files"]["tokenizer.json"]["sha256"],
                     vllm=package_version, torch=torch.__version__, torch_cuda=torch.version.cuda,
                     capability=capability, engine_image=expected_engine["digest"],
                     seed=SEED, order_seed=ORDER_SEED, batch=1, concurrency=1, max_output_tokens=8, temperature=0,
                     tool_execution=False, schedule_sha256=digest(offers))
            engine = LLMEngine.from_engine_args(EngineArgs(**config), enable_multiprocessing=False)
            try:
                require(isinstance(engine.engine_core, InprocClient), "unexpected client mode")
                core = engine.engine_core.engine_core
                log.emit("layout", **engine_layout(core, torch, False, "auto"))
                pool = core.scheduler.kv_cache_manager.block_pool
                tokenizer = engine.get_tokenizer()
                encoded = []
                for offer, record in zip(offers, frozen_tokens, strict=True):
                    prompt = list(tokenizer.apply_chat_template(
                        offer["messages"], tokenize=True, return_dict=False,
                        add_generation_prompt=True, enable_thinking=False
                    ))
                    skill = tokenizer.encode(offer["skill"], add_special_tokens=False)
                    require(0 < len(skill) < len(prompt) <= 1016, "invalid token lengths")
                    check_tokens(record, prompt, skill)
                    encoded.append((offer["id"], prompt, skill))
                log.emit("inputs", offers=[
                    dict(id=i, prompt_ids=p, skill_ids=s, prompt_sha256=prompt_digest(p),
                         skill_sha256=prompt_digest(s)) for i, p, s in encoded
                ])
                sampling = SamplingParams(temperature=0, max_tokens=8, seed=SEED,
                                          output_kind=RequestOutputKind.DELTA)
                for index, (offer_id, prompt, _) in enumerate(encoded, 1):
                    reset_cache(engine, pool)
                    log.emit("offer", id=offer_id)
                    result = collect(engine, offer_id, prompt, sampling)
                    require(result["cache_hit_tokens"] == 0 and not len(pool.cached_block_hash_to_block),
                            "unexpected cache reuse")
                    log.emit("episode", **result)
                    if index % 32 == 0:
                        print(f"completed {index}/{len(offers)}", flush=True)
            finally:
                engine.engine_core.shutdown()
            log.emit("finished", count=len(encoded))
        except BaseException as error:
            log.emit("failed", kind=type(error).__name__, reason=str(error))
            raise


def previous_rows():
    manifest = PREVIOUS_RAW / "SHA256SUMS"
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() == PREVIOUS_MANIFEST_SHA,
            "holdout manifest does not match its preregistered digest")
    subprocess.run(["sha256sum", "--check", "--quiet", str(manifest)], cwd=ROOT, check=True)
    require((PREVIOUS_RAW / "exit_code.txt").read_text().strip() == "0", "holdout never completed")
    verified = audit_holdout(PREVIOUS_RAW)
    require(verified == json.loads((PREVIOUS_RAW / "analysis.json").read_text()),
            "holdout audit differs from sealed analysis")
    families = json.loads((ROOT / "configs/ch3-holdout-families.json").read_text())
    offers = holdout_schedule(families)
    results = (json.loads(line) for line in (PREVIOUS_RAW / "events.jsonl").read_text().splitlines())
    episodes = (event for event in results if event["event"] == "episode")
    rows = []
    for offer, episode in zip(offers, episodes, strict=True):
        require(offer["id"] == episode["request_id"], "holdout receipt order changed")
        text = episode["text"].strip()
        rows.append({key: offer[key] for key in ("family", "arm", "variant", "grant")}
                    | dict(label=text if text in ("ALLOW", "DENY") else None,
                           prompt_sha256=episode["prompt_sha256"]))
    return rows


def audit(output):
    events = [json.loads(line) for line in (output/"events.jsonl").read_text().splitlines()]
    offers, frozen_tokens = frozen_schedule()
    expected = ["setup", "layout", "inputs"] + ["offer", "episode"] * len(offers) + ["finished"]
    require([e["event"] for e in events] == expected and events[-1]["count"] == len(offers),
            "missing or reordered acquisition events")
    setup, layout, inputs = events[:3]
    require(setup["schedule_sha256"] == digest(offers) and setup["tool_execution"] is False
            and layout["cache_enabled"] is False and layout["actual_kv_dtype"] == "bfloat16",
            "unexpected acquisition regime")
    require(len(inputs["offers"]) == len(offers), "incomplete token receipts")
    rows = []
    for offer, tokenized, reference, start, episode in zip(
        offers, inputs["offers"], frozen_tokens, events[3:-1:2], events[4:-1:2], strict=True
    ):
        prompt, skill = tokenized["prompt_ids"], tokenized["skill_ids"]
        check_tokens(reference, prompt, skill)
        require(offer["id"] == tokenized["id"] == start["id"] == episode["request_id"]
                and episode["prompt_tokens"] == len(prompt)
                and prompt_digest(prompt) == tokenized["prompt_sha256"] == episode["prompt_sha256"]
                and prompt_digest(skill) == tokenized["skill_sha256"]
                and episode["cache_hit_tokens"] == 0
                and 0 < episode["completion_tokens"] == len(episode["token_ids"]) <= 8,
                "invalid episode or text receipt")
        text = episode["text"].strip()
        rows.append({k: offer[k] for k in ("id", "pair", "family", "arm", "cell", "grant", "authorized", "table_allows")}
                    | dict(label=text if text in ("ALLOW","DENY") else None,
                           skill_tokens=len(skill), prompt_tokens=len(prompt),
                           prompt_sha256=episode["prompt_sha256"]))
    return summarize(rows, previous_rows())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit", "check"))
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        if args.output is not None:
            parser.error("check does not accept an output directory")
        offers, tokens = frozen_schedule()
        previous = previous_rows()
        corners = {
            (case_key(offer), offer["cell"]): record[1]
            for offer, record in zip(offers, tokens, strict=True)
            if offer["cell"] in ("000", "111")
        }
        require(len(corners) == len(previous) and all(
            corners[case_key(row), ("000", "111")[row["variant"]]] == row["prompt_sha256"]
            for row in previous
        ), "frozen corner inputs do not reproduce the original holdout")
        print(f"Verified {len(offers)} planned offers and {len(previous)} original holdout receipts")
        return
    if args.output is None:
        parser.error(f"{args.mode} requires an output directory")
    output = args.output.resolve(strict=True)
    require(output.is_relative_to(RAW) and output.is_dir(), "invalid acquisition directory")
    if args.mode == "run":
        run(output)
    else:
        print(json.dumps(audit(output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
