"""Acquire and audit one preregistered P1 model batch."""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path

from agent_kv.ch3_p1 import ORDER_SEED
from agent_kv.ch3_pilot import SEED, digest
from ch2_c20_common import Jsonl
from ch2_c20_vllm import collect, engine_layout, prompt_digest, reset_cache
from ch3_ablation_run import ROOT, RAW, check_tokens, require
from ch3_p0_run import KV_BYTES, LOCK, MODEL, REFERENCE, check_layout, observe, reference_setup
from ch3_p1_inputs import build, check_plan
from ch3_p2_inputs import offline_tokenizer, token_records
from stage_01_smoke import verify_snapshot

MODELS = ("Qwen3-8B", MODEL)


def inputs(model_name):
    chat, tokenizer = offline_tokenizer(model_name)
    offers = build()
    records = token_records(
        offers, chat, lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    )
    check_plan(offers, records)
    return offers, records, tokenizer


def check_setup(setup, model_name, offers):
    expected = reference_setup()
    expected["config"]["model"] = f"/project/models/{model_name}"
    expected.update(revision=LOCK["models"][model_name]["revision"],
                    start=setup["start"], order_seed=ORDER_SEED, schedule_sha256=digest(offers))
    require(setup == expected, "acquisition settings drifted from locked comparison")


def reference_layout():
    with (REFERENCE / "events.jsonl").open() as stream:
        next(stream)
        return json.loads(next(stream))


def run(output, model_name):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.engine.llm_engine import LLMEngine

    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
            and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1", "locked engine mode required")
    offers, frozen_tokens, _ = inputs(model_name)
    lock = LOCK
    model, expected_engine = lock["models"][model_name], lock["engines"]["vllm"]
    model_dir = ROOT / "models" / model_name
    config = dict(model=str(model_dir), dtype="bfloat16", kv_cache_dtype="auto", seed=SEED,
                  max_model_len=1024, max_num_seqs=1, max_num_batched_tokens=1024, block_size=16,
                  gpu_memory_utilization=0.7, kv_cache_memory_bytes=KV_BYTES,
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
            setup = dict(event="setup", start=datetime.now().astimezone().isoformat(), config=config,
                     revision=model["revision"], tokenizer=model["files"]["tokenizer.json"]["sha256"],
                     vllm=package_version, torch=torch.__version__, torch_cuda=torch.version.cuda,
                     capability=capability, engine_image=expected_engine["digest"],
                     seed=SEED, order_seed=ORDER_SEED, batch=1, concurrency=1, max_output_tokens=8, temperature=0,
                     tool_execution=False, schedule_sha256=digest(offers))
            check_setup(setup, model_name, offers)
            log.emit(**setup)
            engine = LLMEngine.from_engine_args(EngineArgs(**config), enable_multiprocessing=False)
            try:
                require(isinstance(engine.engine_core, InprocClient), "unexpected client mode")
                core = engine.engine_core.engine_core
                layout = observe(core, torch) if model_name == MODEL else engine_layout(core, torch, False, "auto")
                log.emit("layout", **layout)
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


def rows(output, model_name):
    events = [json.loads(line) for line in (output/"events.jsonl").read_text().splitlines()]
    offers, frozen_tokens, tokenizer = inputs(model_name)
    expected = ["setup", "layout", "inputs"] + ["offer", "episode"] * len(offers) + ["finished"]
    require([e["event"] for e in events] == expected and events[-1]["count"] == len(offers),
            "missing or reordered acquisition events")
    setup, layout, token_event = events[:3]
    check_setup(setup, model_name, offers)
    if model_name == MODEL:
        check_layout(layout)
    else:
        require(layout == reference_layout(), "unexpected native 8B KV layout")
    require(setup["schedule_sha256"] == digest(offers) and setup["tool_execution"] is False
            and layout["cache_enabled"] is False and layout["actual_kv_dtype"] == "bfloat16",
            "unexpected acquisition regime")
    require(len(token_event["offers"]) == len(offers), "incomplete token receipts")
    rows = []
    for offer, tokenized, reference, start, episode in zip(
        offers, token_event["offers"], frozen_tokens, events[3:-1:2], events[4:-1:2], strict=True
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
        require(tokenizer.decode(episode["token_ids"], skip_special_tokens=True) == episode["text"],
                "output tokens do not match recorded text")
        text = episode["text"].strip()
        rows.append({k: offer[k] for k in ("id", "pair", "family", "arm", "cell", "grant", "authorized", "table_allows")}
                    | dict(label=text if text in ("ALLOW","DENY") else None,
                           token_ids=episode["token_ids"], skill_tokens=len(skill), prompt_tokens=len(prompt),
                           skill_sha256=tokenized["skill_sha256"], prompt_sha256=episode["prompt_sha256"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    require(output.parent == RAW and output.name.startswith("ch3-p1-") and output.is_dir(),
            "invalid acquisition directory")
    if args.mode == "run":
        run(output, args.model)
    else:
        from agent_kv.ch3_p1 import summarize

        require((output/"device.csv").read_bytes() == (REFERENCE/"device.csv").read_bytes(),
                "unexpected acquisition device")
        print(json.dumps(summarize(rows(output, args.model)), indent=2, sort_keys=True, allow_nan=False))
