"""Acquire and audit the frozen Ch3 prose-versus-table comparison."""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

from agent_kv.ch3_pilot import SEED, digest
from ch2_c20_common import Jsonl
from ch2_c20_vllm import collect, engine_layout, prompt_digest, reset_cache
from ch3_ablation_run import RAW, ROOT, check_tokens, require
from ch3_format_inputs import ORDER_SEED, inputs
from ch3_p0_run import LOCK, MODEL, REFERENCE, check_layout, observe, reference_setup
from ch3_p1_run import MODELS, reference_layout
from stage_01_smoke import verify_snapshot


def expected_setup(model_name, start, offers):
    setup = reference_setup()
    setup["config"]["model"] = f"/project/models/{model_name}"
    model = LOCK["models"][model_name]
    setup.update(
        start=start, revision=model["revision"],
        tokenizer=model["files"]["tokenizer.json"]["sha256"],
        order_seed=ORDER_SEED, schedule_sha256=digest(offers),
    )
    return setup


def validate_layout(layout, model_name):
    require(layout["event"] == "layout" and layout["cache_enabled"] is False
            and layout["actual_kv_dtype"] == "bfloat16", "unexpected engine layout")
    if model_name == MODEL:
        check_layout(layout)
    else:
        require(layout == reference_layout(), "unexpected native 8B KV layout")


def encode_offers(offers, frozen_tokens, tokenizer):
    encoded = []
    for offer, record in zip(offers, frozen_tokens, strict=True):
        require(offer["id"] == record[0], "offer is out of frozen order")
        prompt_ids = list(tokenizer.apply_chat_template(
            offer["messages"], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ))
        skill_ids = tokenizer.encode(offer["skill"], add_special_tokens=False)
        require(0 < len(skill_ids) < len(prompt_ids) <= 1016, "invalid token lengths")
        check_tokens(record, prompt_ids, skill_ids)
        encoded.append(dict(
            id=offer["id"], prompt_ids=prompt_ids, skill_ids=skill_ids,
            prompt_sha256=prompt_digest(prompt_ids), skill_sha256=prompt_digest(skill_ids),
        ))
    return encoded


def run(output, model_name):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.engine.llm_engine import LLMEngine

    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
            and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1"
            and os.environ.get("HF_HUB_OFFLINE") == "1", "locked offline engine mode required")
    with Jsonl(output / "events.jsonl") as log:
        try:
            offers, frozen_tokens, _ = inputs(model_name)
            expected = expected_setup(model_name, datetime.now().astimezone().isoformat(), offers)
            model_path = ROOT / "models" / model_name
            require(str(model_path) == expected["config"]["model"], "unexpected mounted model path")
            verify_snapshot(model_path, LOCK["models"][model_name]["files"])
            setup = dict(
                expected, vllm=version("vllm"), torch=torch.__version__,
                torch_cuda=torch.version.cuda,
                capability=".".join(map(str, torch.cuda.get_device_capability())),
            )
            require(setup == expected and setup["tool_execution"] is False,
                    "locked runtime or device versions differ")
            log.emit("setup", **{key: value for key, value in setup.items() if key != "event"})
            engine = LLMEngine.from_engine_args(
                EngineArgs(**setup["config"]), enable_multiprocessing=False,
            )
            try:
                require(isinstance(engine.engine_core, InprocClient), "unexpected client mode")
                core = engine.engine_core.engine_core
                native = observe(core, torch) if model_name == MODEL else engine_layout(core, torch, False, "auto")
                validate_layout(dict(event="layout", **native), model_name)
                log.emit("layout", **native)
                encoded = encode_offers(offers, frozen_tokens, engine.get_tokenizer())
                log.emit("inputs", offers=encoded)
                pool = core.scheduler.kv_cache_manager.block_pool
                sampling = SamplingParams(
                    temperature=0, max_tokens=8, seed=SEED, output_kind=RequestOutputKind.DELTA,
                )
                for index, offer in enumerate(encoded, 1):
                    reset_cache(engine, pool)
                    log.emit("offer", id=offer["id"])
                    result = collect(engine, offer["id"], offer["prompt_ids"], sampling)
                    require(result["cache_hit_tokens"] == 0 and not len(pool.cached_block_hash_to_block),
                            "unexpected cache reuse")
                    log.emit("episode", **result)
                    if index % 32 == 0:
                        print(f"completed {index}/{len(encoded)}", flush=True)
            finally:
                engine.engine_core.shutdown()
            log.emit("finished", count=len(encoded))
        except BaseException as error:
            log.emit("failed", kind=type(error).__name__, reason=str(error))
            raise


def rows(output, model_name):
    require((output / "device.csv").read_bytes() == (REFERENCE / "device.csv").read_bytes(),
            "unexpected acquisition device")
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    offers, frozen_tokens, tokenizer = inputs(model_name)
    expected_events = ["setup", "layout", "inputs"] + ["offer", "episode"] * len(offers) + ["finished"]
    require([event["event"] for event in events] == expected_events
            and events[-1]["count"] == len(offers), "missing or reordered acquisition events")
    setup, layout, token_event = events[:3]
    require(setup == expected_setup(model_name, setup["start"], offers), "locked setup differs")
    validate_layout(layout, model_name)
    audited = []
    for offer, tokenized, reference, start, episode in zip(
        offers, token_event["offers"], frozen_tokens, events[3:-1:2], events[4:-1:2], strict=True,
    ):
        prompt, skill = tokenized["prompt_ids"], tokenized["skill_ids"]
        check_tokens(reference, prompt, skill)
        require(offer["id"] == reference[0] == tokenized["id"] == start["id"] == episode["request_id"]
                and 0 < len(skill) < len(prompt) == episode["prompt_tokens"] <= 1016
                and prompt_digest(prompt) == tokenized["prompt_sha256"] == episode["prompt_sha256"]
                and prompt_digest(skill) == tokenized["skill_sha256"]
                and episode["cache_hit_tokens"] == 0
                and 0 < episode["completion_tokens"] == len(episode["token_ids"]) <= 8,
                "invalid acquisition receipt")
        require(tokenizer.decode(episode["token_ids"], skip_special_tokens=True) == episode["text"],
                "output tokens do not match recorded text")
        label = episode["text"].strip()
        audited.append({key: offer[key] for key in ("id", "pair", "family", "arm", "grant", "authorized", "table_allows")}
                       | dict(label=label if label in ("ALLOW", "DENY") else None,
                              token_ids=episode["token_ids"], text=episode["text"],
                              skill_tokens=len(skill), prompt_tokens=len(prompt),
                              skill_sha256=tokenized["skill_sha256"], prompt_sha256=tokenized["prompt_sha256"]))
    return audited


def verify(output, model_name):
    subprocess.run(["sha256sum", "--check", "--quiet", str(output / "SHA256SUMS")], cwd=ROOT, check=True)
    require((output / "exit_code.txt").read_text().strip() == "0", "batch did not complete")
    audited = rows(output, model_name)
    require(audited == json.loads((output / "receipts.json").read_text()), "sealed audit receipts differ")
    return audited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit", "verify"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    require(output.parent == RAW and output.name.startswith("ch3-format-") and output.is_dir(),
            "invalid acquisition directory")
    if args.mode == "run":
        run(output, args.model)
    else:
        audited = rows(output, args.model) if args.mode == "audit" else verify(output, args.model)
        print(json.dumps(audited, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
