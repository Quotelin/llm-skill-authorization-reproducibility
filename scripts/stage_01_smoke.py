#!/usr/bin/env python3
"""Run a single offline inference attempt in the environment selected by the caller."""

import argparse
import hashlib
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

PROMPT = "The capital city of France is"
SEED = 0
CONTEXT_LIMIT = 1024
OUTPUT_LIMIT = 8
VLLM_GPU_MEMORY_UTILIZATION = 0.7


def verify_snapshot(path: Path, files: dict) -> None:
    for name, expected in files.items():
        artifact = path / name
        if artifact.stat().st_size != expected["bytes"]:
            raise RuntimeError(f"Unexpected model artifact size: {artifact}")
        if "sha256" in expected:
            digest = hashlib.sha256()
            with artifact.open("rb") as source:
                for chunk in iter(lambda: source.read(4 * 1024**2), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            reference = expected["sha256"]
        else:
            content = artifact.read_bytes()
            blob = f"blob {len(content)}\0".encode() + content
            actual = hashlib.sha1(blob).hexdigest()
            reference = expected["git_blob_sha1"]
        if actual != reference:
            raise RuntimeError(f"Unexpected model artifact digest: {artifact}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "configs/stage-01-lock.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=lock["engines"])
    parser.add_argument("model", choices=lock["models"])
    parser.add_argument("--kv-dtype", choices=("auto", "fp8_e4m3", "nvfp4"), default="auto",
                        help="Requested cache storage for a functional capability check")
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify all locked model artifacts without loading an engine")
    args = parser.parse_args()

    model_path = root / "models" / args.model
    model_lock = lock["models"][args.model]
    verify_snapshot(model_path, model_lock["files"])
    print(json.dumps({"verified_snapshot": model_lock["revision"],
                      "verified_files": len(model_lock["files"])}), flush=True)
    if args.verify_only:
        return
    actual_version = version(args.engine)
    if actual_version != lock["engines"][args.engine]["package_version"]:
        raise RuntimeError(f"Unexpected {args.engine} version: {actual_version}")

    import torch

    capability = ".".join(map(str, torch.cuda.get_device_capability()))
    if capability != lock["host"]["compute_capability"]:
        raise RuntimeError(f"Unexpected CUDA device capability: {capability}")
    metadata = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "engine": args.engine,
        "engine_version": actual_version,
        "model": args.model,
        "verified_revision": model_lock["revision"],
        "tokenizer_git_blobs": lock["tokenizer_git_blobs"],
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "compute_capability": capability,
        "seed": SEED,
        "batch": 1,
        "concurrency": 1,
        "context_limit": CONTEXT_LIMIT,
        "output_limit": OUTPUT_LIMIT,
        "weight_dtype": "bfloat16",
        "requested_kv_dtype": args.kv_dtype,
        "cuda_graph": False,
        "cache_limit": {"tokens": 4096} if args.engine == "sglang" else {"bytes": 256 * 1024**2},
    }
    if args.engine == "vllm":
        metadata["gpu_memory_utilization"] = VLLM_GPU_MEMORY_UTILIZATION
    print(json.dumps({"smoke_setup": metadata}), flush=True)
    if args.engine == "sglang":
        from sglang import Engine

        engine = Engine(
            model_path=str(model_path),
            dtype="bfloat16",
            kv_cache_dtype=args.kv_dtype,
            context_length=CONTEXT_LIMIT,
            max_total_tokens=4096,
            max_running_requests=1,
            random_seed=SEED,
            disable_cuda_graph=True,
        )
        try:
            result = engine.generate(
                PROMPT, sampling_params={"temperature": 0, "max_new_tokens": OUTPUT_LIMIT}
            )
            prompt_tokens = result["meta_info"]["prompt_tokens"]
            output_tokens = result["meta_info"]["completion_tokens"]
            generated = result["text"]
        finally:
            engine.shutdown()
    else:
        from vllm import LLM, SamplingParams

        engine = LLM(
            model=str(model_path),
            dtype="bfloat16",
            kv_cache_dtype=args.kv_dtype,
            max_model_len=CONTEXT_LIMIT,
            max_num_seqs=1,
            kv_cache_memory_bytes=256 * 1024**2,
            gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
            seed=SEED,
            enforce_eager=True,
        )
        result = engine.generate(
            [PROMPT],
            SamplingParams(temperature=0, max_tokens=OUTPUT_LIMIT),
            use_tqdm=False,
        )[0]
        prompt_tokens = len(result.prompt_token_ids)
        output_tokens = len(result.outputs[0].token_ids)
        generated = result.outputs[0].text
    if not (0 < prompt_tokens <= CONTEXT_LIMIT and 0 < output_tokens <= OUTPUT_LIMIT):
        raise RuntimeError("Invalid token counts for smoke inference")
    print(json.dumps({"smoke_result": {
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "text": generated
    }}), flush=True)


if __name__ == "__main__":
    main()
