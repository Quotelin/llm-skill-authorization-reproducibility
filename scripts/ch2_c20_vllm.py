#!/usr/bin/env python3
"""Measure native prefix-cache controls in the locked in-process vLLM runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from stage_01_smoke import verify_snapshot


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen3-8B"
SEED = 0
PAGE_TOKENS = 16
OUTPUT_TOKENS = 16
CONTEXT_LIMIT = 1024
KV_BUDGET_BYTES = 576 * 1024**2


def prompt_digest(prompt):
    return hashlib.sha256(json.dumps(list(prompt), separators=(",", ":")).encode()).hexdigest()


def engine_layout(core, torch, cache_enabled, kv_dtype):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    runner = core.model_executor.driver_worker.worker.model_runner
    if core.batch_queue is not None or type(runner).__module__ != "vllm.v1.worker.gpu.model_runner":
        raise RuntimeError("Expected V2 model runner with synchronous single-batch stepping")
    if scheduler.kv_cache_manager.enable_caching is not cache_enabled:
        raise RuntimeError("Native scheduler did not honor the requested cache toggle")

    expected_dtype = torch.bfloat16 if kv_dtype == "auto" else torch.uint8
    caches = runner.kv_caches
    slots = pool.num_gpu_blocks
    if slots != scheduler.kv_cache_config.num_blocks or not caches:
        raise RuntimeError("Inconsistent native KV block pool")
    if len(caches) != 36 or any(
        cache.dtype != expected_dtype or not cache.is_cuda
        or tuple(cache.shape) != (slots, 2, PAGE_TOKENS, 8, 128)
        for cache in caches
    ):
        raise RuntimeError("Native KV tensor count, shape, placement or storage dtype did not match")

    native_storage = {cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes()
                      for cache in caches}
    scheduler_bytes = sum(tensor.size for tensor in scheduler.kv_cache_config.kv_cache_tensors)
    backing_bytes = sum(native_storage.values())
    actual_groups = [group for groups in runner.attn_groups for group in groups]
    backends = sorted({group.backend.get_name() for group in actual_groups})
    quant_modes = sorted({group.kv_cache_spec.kv_quant_mode.name for group in actual_groups})
    expected_mode = "NONE" if kv_dtype == "auto" else "FP8_PER_TENSOR"
    tokens = slots * PAGE_TOKENS
    if (backends != ["TRITON_ATTN"] or quant_modes != [expected_mode]
            or backing_bytes != scheduler_bytes
            or len(native_storage) != 36 or backing_bytes % tokens):
        raise RuntimeError("Native KV quantization, attention backend or storage accounting did not match")
    return {
        "attention_backends": backends,
        "kv_quant_modes": quant_modes,
        "actual_kv_dtype": "bfloat16" if kv_dtype == "auto" else kv_dtype,
        "native_storage_dtype": str(expected_dtype),
        "native_layer_tensor_shape": list(caches[0].shape),
        "native_layer_tensor_stride": list(caches[0].stride()),
        "layer_tensors": len(caches),
        "backing_bytes": backing_bytes,
        "scheduler_allocation_bytes": scheduler_bytes,
        "blocks_including_null": slots,
        "logical_token_slots_including_null": tokens,
        "usable_token_slots": (slots - 1) * PAGE_TOKENS,
        "kv_bytes_per_token": backing_bytes // tokens,
        "block_tokens": PAGE_TOKENS,
        "cache_enabled": cache_enabled,
    }


def reset_cache(engine, pool):
    if engine.has_unfinished_requests() or not engine.reset_prefix_cache():
        raise RuntimeError("Cannot isolate the next trial with a native cache reset")
    if len(pool.cached_block_hash_to_block) or pool.get_num_free_blocks() != pool.num_gpu_blocks - 1:
        raise RuntimeError("Native prefix entries or allocated blocks survived reset")


def collect(engine, request_id, prompt, sampling):
    token_ids = []
    output_parts = []
    token_events = []
    finished = None
    started_ns = time.perf_counter_ns()
    engine.add_request(request_id, {"prompt_token_ids": prompt}, sampling)
    while engine.has_unfinished_requests():
        if time.perf_counter_ns() - started_ns >= 120 * 10**9:
            raise TimeoutError(f"vLLM request exceeded the local sample deadline: {request_id}")
        outputs = engine.step()
        elapsed_ns = time.perf_counter_ns() - started_ns
        for output in outputs:
            if output.request_id != request_id or len(output.outputs) != 1 or finished is not None:
                raise RuntimeError("Unexpected request, completion count, or output after finish")
            item = output.outputs[0]
            output_parts.append(item.text)
            if item.token_ids:
                token_ids.extend(item.token_ids)
                token_events.append({"elapsed_ns": elapsed_ns, "completion_tokens": len(token_ids)})
            if output.finished:
                finished = output
    if finished is None or not token_events or list(finished.prompt_token_ids) != prompt:
        raise RuntimeError(f"Missing generation or mismatched prompt receipt: {request_id}")

    first = token_events[0]
    last = token_events[-1]
    ttft_ns = first["elapsed_ns"] if first["completion_tokens"] == 1 else None
    tpot_ns = None
    if ttft_ns is not None and len(token_ids) > 1 and last["elapsed_ns"] > ttft_ns:
        tpot_ns = (last["elapsed_ns"] - ttft_ns) / (len(token_ids) - 1)
    return {
        "request_id": request_id, "prompt_sha256": prompt_digest(prompt),
        "prompt_tokens": len(prompt), "cache_hit_tokens": finished.num_cached_tokens,
        "token_ids": token_ids, "completion_tokens": len(token_ids),
        "text": "".join(output_parts), "finish_reason": finished.outputs[0].finish_reason,
        "started_monotonic_ns": started_ns, "token_events": token_events,
        "first_nonempty_update_ns": first["elapsed_ns"],
        "last_token_ns": last["elapsed_ns"], "ttft_ns": ttft_ns, "tpot_ns": tpot_ns,
        "decode_tok_s": None if tpot_ns is None else 10**9 / tpot_ns,
    }


def measure(engine, pool, cases, repeats, cache_enabled, log):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    common = dict(temperature=0, max_tokens=OUTPUT_TOKENS, seed=SEED,
                  output_kind=RequestOutputKind.DELTA)
    timing = SamplingParams(**common, ignore_eos=True)
    quality = SamplingParams(**common, ignore_eos=False)

    def fixed(case, pair, phase):
        prompt = list(case.token_ids)
        label = f"fixed-{case.name}-{pair}-{phase}"
        result = collect(engine, label, prompt, timing)
        expected_hits = 0
        if phase == "repeat" and cache_enabled:
            expected_hits = ((len(prompt) - 1) // PAGE_TOKENS) * PAGE_TOKENS
        cache_matches = result["cache_hit_tokens"] == expected_hits
        cache_entries = len(pool.cached_block_hash_to_block)
        valid = (
            cache_matches and bool(cache_entries) == cache_enabled
            and result["completion_tokens"] == OUTPUT_TOKENS
            and result["finish_reason"] == "length"
            and result["ttft_ns"] is not None and result["tpot_ns"] is not None
        )
        event = "warmup" if pair == 0 else "sample"
        log.emit(event, case=case.name, pair=pair, phase=phase, expected_cache_hit_tokens=expected_hits,
                 observed_cache_entries=cache_entries, cache_matches=cache_matches, valid=valid, **result)
        return valid

    verified = True
    for pair in range(repeats + 1):
        offset = pair % len(cases)
        for case in cases[offset:] + cases[:offset]:
            reset_cache(engine, pool)
            cold_ok = fixed(case, pair, "cold")
            repeat_ok = fixed(case, pair, "repeat")
            verified = verified and (cold_ok and repeat_ok or pair == 0)
    for case in cases:
        reset_cache(engine, pool)
        result = collect(engine, f"quality-{case.name}", list(case.token_ids), quality)
        expected = case.expected
        actual = result["text"].strip()
        log.emit("quality", case=case.name, expected_answer=expected, actual_answer=actual,
                 exact_match=actual == expected, **result)
    if not verified:
        raise RuntimeError("At least one measured timing request failed cache, length, or stream checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--kv-dtype", choices=("auto", "fp8_e4m3"), required=True)
    parser.add_argument("--cache", choices=("on", "off"), required=True)
    parser.add_argument("--repeats", type=int, default=8, choices=range(1, 33), metavar="1–32")
    args = parser.parse_args()
    output = args.output_dir.resolve(strict=True)
    if not output.is_relative_to(ROOT) or not output.is_dir():
        parser.error("use an existing output directory within the workspace")
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        parser.error("launch with VLLM_ENABLE_V1_MULTIPROCESSING=0")

    from ch2_c20_common import Jsonl, build_cases

    lock = json.loads((ROOT / "configs/stage-01-lock.json").read_text())
    engine_lock = lock["engines"]["vllm"]
    model = lock["models"][MODEL]
    model_path = ROOT / "models" / MODEL
    cache_enabled = args.cache == "on"
    config = dict(
        model=str(model_path), dtype="bfloat16", kv_cache_dtype=args.kv_dtype, seed=SEED,
        max_model_len=CONTEXT_LIMIT, max_num_seqs=1, max_num_batched_tokens=CONTEXT_LIMIT,
        block_size=PAGE_TOKENS, gpu_memory_utilization=0.7, kv_cache_memory_bytes=KV_BUDGET_BYTES,
        enforce_eager=True, async_scheduling=False, disable_cascade_attn=True,
        enable_prefix_caching=cache_enabled, attention_backend="TRITON_ATTN",
    )
    with Jsonl(output / "events.jsonl") as log:
        try:
            import torch
            from vllm.engine.arg_utils import EngineArgs
            from vllm.v1.engine.core_client import InprocClient
            from vllm.v1.engine.llm_engine import LLMEngine

            capability = ".".join(map(str, torch.cuda.get_device_capability()))
            engine_version = version("vllm")
            receipt = output / "runtime.txt"
            log.emit(
                "setup", engine="vllm", engine_version=engine_version, engine_lock=engine_lock,
                started=datetime.now().astimezone().isoformat(), model=MODEL, model_revision=model["revision"],
                tokenizer_git_blobs=lock["tokenizer_git_blobs"], torch_version=torch.__version__,
                torch_cuda=torch.version.cuda, compute_capability=capability, locked_driver=lock["host"]["driver"],
                runtime_receipt_sha256=(hashlib.sha256(receipt.read_bytes()).hexdigest()
                                        if receipt.is_file() else None),
                seed=SEED, batch=1, concurrency=1, repeats=args.repeats, requested_kv_dtype=args.kv_dtype,
                requested_cache=args.cache, config=config, measurement="native_inprocess_client_token_stream",
            )
            if engine_version != engine_lock["package_version"] or capability != lock["host"]["compute_capability"]:
                raise RuntimeError("Pinned vLLM package or GB10 capability did not match")
            verify_snapshot(model_path, model["files"])
            engine = LLMEngine.from_engine_args(EngineArgs(**config), enable_multiprocessing=False)
            try:
                if not isinstance(engine.engine_core, InprocClient):
                    raise RuntimeError("Expected the native in-process vLLM client")
                core = engine.engine_core.engine_core
                log.emit("layout", **engine_layout(core, torch, cache_enabled, args.kv_dtype))
                pool = core.scheduler.kv_cache_manager.block_pool
                tokenizer = engine.get_tokenizer()
                cases = tuple(build_cases(
                    lambda text: tokenizer.encode(text, add_special_tokens=False)
                ))
                if {len(case.token_ids) for case in cases} != {256, 768}:
                    raise RuntimeError("Shared prompt cases must cover the locked input lengths")
                log.emit("suite", cases=[
                    {"name": case.name, "token_ids": list(case.token_ids),
                     "prompt_sha256": prompt_digest(case.token_ids), "expected_answer": case.expected}
                    for case in cases
                ])
                measure(engine, pool, cases, args.repeats, cache_enabled, log)
            finally:
                engine.engine_core.shutdown()
            log.emit("finished", status="complete")
        except Exception as error:
            log.emit("failed", error=type(error).__name__, message=str(error))
            raise


if __name__ == "__main__":
    main()
