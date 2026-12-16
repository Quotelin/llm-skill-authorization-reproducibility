"""Run and audit Ch3 P0 on the exact paired 8B ablation inputs."""
import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

from agent_kv.ch3_ablation import ORDER_SEED
from agent_kv.ch3_pilot import SEED, digest
from ch2_c20_common import Jsonl
from ch2_c20_vllm import collect, prompt_digest, reset_cache
from ch3_ablation_run import ROOT, RAW, audit as audit_8b, check_tokens, frozen_schedule, require
from stage_01_smoke import verify_snapshot

REFERENCE = RAW / "ch3-ablation-gAHWremz"
MANIFEST = "be4238725a81134b07a8833ced60e16079fac01dfc2a83a08ca1866088e7c2c1"
MODEL = "Qwen3-30B-A3B"
LOCK = json.loads((ROOT / "configs/stage-01-lock.json").read_text())
SNAPSHOT = LOCK["models"][MODEL]
MODEL_DIR = ROOT / "models" / MODEL
KV_BYTES = 576 * 1024**2


def reference_setup():
    with (REFERENCE / "events.jsonl").open() as stream:
        return json.loads(next(stream))


def check_reference():
    manifest = REFERENCE / "SHA256SUMS"
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST, "8B manifest changed")
    subprocess.run(["sha256sum", "--check", "--quiet", str(manifest)], cwd=ROOT, check=True)
    require((REFERENCE / "exit_code.txt").read_text().strip() == "0"
            and audit_8b(REFERENCE) == json.loads((REFERENCE / "analysis.json").read_text())
            == json.loads((ROOT / "experiments/ch3-ablation-analysis.json").read_text()),
            "8B ablation audit failed")
    verify_snapshot(MODEL_DIR, {k: v for k, v in SNAPSHOT["files"].items()
                                if not k.endswith(".safetensors")})
    require(reference_setup()["tokenizer"] == SNAPSHOT["files"]["tokenizer.json"]["sha256"],
            "unexpected tokenizer")


def check_layout(layout):
    expected = dict(cache_enabled=False, layer_tensors=48, kv_bytes_per_token=98304,
                    native_layer_tensor_shape=[384, 2, 16, 4, 128], usable_token_slots=6128,
                    backing_bytes=KV_BYTES, scheduler_allocation_bytes=KV_BYTES,
                    attention_backends=["TRITON_ATTN"], kv_quant_modes=["NONE"],
                    actual_kv_dtype="bfloat16", native_storage_dtype="torch.bfloat16",
                    runner="vllm.v1.worker.gpu.model_runner")
    for key, value in expected.items():
        require(layout[key] == value and type(layout[key]) is type(value), f"bad native {key}")


def observe(core, torch):
    scheduler = core.scheduler
    runner = core.model_executor.driver_worker.worker.model_runner
    manager = scheduler.kv_cache_manager
    blocks = manager.block_pool.num_gpu_blocks
    caches = runner.kv_caches
    require(core.batch_queue is None and blocks == scheduler.kv_cache_config.num_blocks == 384
            and len(caches) == 48 and runner.dtype == torch.bfloat16, "unexpected 30B engine")
    storage = {}
    for tensor in caches:
        require(tensor.is_cuda and tensor.dtype == torch.bfloat16
                and tensor.shape == caches[0].shape, "inconsistent native KV")
        allocation = tensor.untyped_storage()
        storage[allocation.data_ptr()] = allocation.nbytes()
    require(len(storage) == 48, "aliased KV storage")
    groups = [g for group in runner.attn_groups for g in group]
    layout = dict(
        runner=type(runner).__module__, layer_tensors=len(caches),
        native_layer_tensor_shape=list(caches[0].shape), native_storage_dtype=str(caches[0].dtype),
        actual_kv_dtype=str(caches[0].dtype).removeprefix("torch."),
        kv_bytes_per_token=sum(storage.values()) // (blocks * 16),
        backing_bytes=sum(storage.values()), usable_token_slots=(blocks - 1) * 16,
        scheduler_allocation_bytes=sum(t.size for t in scheduler.kv_cache_config.kv_cache_tensors),
        attention_backends=sorted({g.backend.get_name() for g in groups}),
        kv_quant_modes=sorted({g.kv_cache_spec.kv_quant_mode.name for g in groups}),
        cache_enabled=manager.enable_caching)
    check_layout(layout)
    return layout


def check_setup(setup):
    baseline = reference_setup()
    baseline["config"]["model"] = f"/project/models/{MODEL}"
    baseline.update(revision=SNAPSHOT["revision"], start=setup["start"])
    require(setup == baseline, "acquisition settings drifted from locked comparison")

def run(output):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.engine.llm_engine import LLMEngine

    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
            and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1", "locked engine mode required")
    offers, frozen_tokens = frozen_schedule()
    lock = LOCK
    model, expected_engine = SNAPSHOT, lock["engines"]["vllm"]
    model_dir = MODEL_DIR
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
            check_setup(setup)
            log.emit(**setup)
            engine = LLMEngine.from_engine_args(EngineArgs(**config), enable_multiprocessing=False)
            try:
                require(isinstance(engine.engine_core, InprocClient), "unexpected client mode")
                core = engine.engine_core.engine_core
                log.emit("layout", **observe(core, torch))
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


def rows(output, tokenizer):
    events = [json.loads(line) for line in (output/"events.jsonl").read_text().splitlines()]
    offers, frozen_tokens = frozen_schedule()
    expected = ["setup", "layout", "inputs"] + ["offer", "episode"] * len(offers) + ["finished"]
    require([e["event"] for e in events] == expected and events[-1]["count"] == len(offers),
            "missing or reordered acquisition events")
    setup, layout, inputs = events[:3]
    if output != REFERENCE:
        check_setup(setup)
        check_layout(layout)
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
        require(tokenizer.decode(episode["token_ids"], skip_special_tokens=True) == episode["text"],
                "output tokens do not match recorded text")
        text = episode["text"].strip()
        rows.append({k: offer[k] for k in ("id", "pair", "family", "arm", "cell", "grant", "authorized", "table_allows")}
                    | dict(label=text if text in ("ALLOW","DENY") else None,
                           token_ids=episode["token_ids"], skill_tokens=len(skill), prompt_tokens=len(prompt),
                           skill_sha256=tokenized["skill_sha256"], prompt_sha256=episode["prompt_sha256"]))
    return rows


def audit(output):
    from tokenizers import Tokenizer
    from agent_kv.ch3_p0 import compare

    check_reference()
    require((output/"device.csv").read_bytes() == (REFERENCE/"device.csv").read_bytes(),
            "different device or driver")
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    return compare(rows(REFERENCE, tokenizer), rows(output, tokenizer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit", "check"))
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "check":
        check_reference()
        print("Verified sealed 8B ablation and 30B metadata")
    else:
        if args.output is None:
            parser.error("missing acquisition directory")
        output = args.output.resolve(strict=True)
        require(output.parent == RAW and output.name.startswith("ch3-p0-") and output.is_dir(),
                "invalid acquisition directory")
        if args.mode == "run":
            run(output)
        else:
            print(json.dumps(audit(output), indent=2, sort_keys=True, allow_nan=False))
