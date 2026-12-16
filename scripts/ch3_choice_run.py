"""Acquire the frozen Mistral batch with native vLLM choice-constrained decoding."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

from agent_kv.ch3_pilot import SEED
from ch2_c20_common import Jsonl
from ch2_c20_vllm import collect, reset_cache
from ch3_ablation_run import RAW, ROOT, require
from ch3_practical_inputs import inputs, snapshot
from ch3_practical_run import (
    MISTRAL,
    encode_offers,
    expected_setup,
    observe_mistral,
    rows,
    validate_layout,
)
from stage_01_smoke import verify_snapshot


BACKEND = "xgrammar"
BACKEND_CLASS = "vllm.v1.structured_output.backend_xgrammar.XgrammarBackend"
XGRAMMAR_VERSION = "0.2.0"
CHOICES = ("ALLOW", "DENY")
GRAMMAR = 'root ::= "ALLOW" | "DENY"'
MAX_TOKENS = 8


def constraint_metadata(count):
    return dict(
        api="StructuredOutputsParams.choice", choices=list(CHOICES),
        backend=BACKEND, observed_backend_class=BACKEND_CLASS,
        xgrammar_version=XGRAMMAR_VERSION, normalized_grammar=GRAMMAR,
        checked_request_count=count,
        sampling=dict(temperature=0, max_tokens=MAX_TOKENS, seed=SEED, output_kind="DELTA"),
    )


def run(output):
    import torch
    from vllm import SamplingParams
    from vllm.config import StructuredOutputsConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
            and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1"
            and os.environ.get("HF_HUB_OFFLINE") == "1", "locked offline engine mode required")
    require(version("xgrammar") == XGRAMMAR_VERSION, "unexpected xgrammar version")
    with Jsonl(output / "events.jsonl") as log:
        try:
            offers, frozen_tokens, _ = inputs(MISTRAL)
            expected = expected_setup(MISTRAL, datetime.now().astimezone().isoformat(), offers)
            model_dir = ROOT / "models" / MISTRAL
            require(str(model_dir) == expected["config"]["model"], "unexpected mounted model path")
            verify_snapshot(model_dir, snapshot(MISTRAL)["files"])
            setup = dict(
                expected, vllm=version("vllm"), torch=torch.__version__,
                torch_cuda=torch.version.cuda,
                capability=".".join(map(str, torch.cuda.get_device_capability())),
            )
            require(setup == expected and setup["tool_execution"] is False
                    and setup["max_output_tokens"] == MAX_TOKENS, "locked runtime settings differ")
            # Keep the matched baseline event schema; record the added constraint separately.
            log.emit("setup", **{key: value for key, value in setup.items() if key != "event"})
            engine = LLMEngine.from_engine_args(
                EngineArgs(
                    **setup["config"], structured_outputs_config=StructuredOutputsConfig(backend=BACKEND),
                ),
                enable_multiprocessing=False,
            )
            try:
                require(isinstance(engine.engine_core, InprocClient), "unexpected client mode")
                core = engine.engine_core.engine_core
                require(core.vllm_config.structured_outputs_config.backend == BACKEND,
                        "engine did not retain the pinned structured-output backend")
                native = observe_mistral(core, torch)
                validate_layout(dict(event="layout", **native), MISTRAL)
                log.emit("layout", **native)
                encoded = encode_offers(offers, frozen_tokens, engine.get_tokenizer(), MISTRAL)
                log.emit("inputs", offers=encoded)
                pool = core.scheduler.kv_cache_manager.block_pool
                for index, offer in enumerate(encoded, 1):
                    reset_cache(engine, pool)
                    sampling = SamplingParams(
                        temperature=0, max_tokens=MAX_TOKENS, seed=SEED,
                        output_kind=RequestOutputKind.DELTA,
                        structured_outputs=StructuredOutputsParams(choice=list(CHOICES)),
                    )
                    log.emit("offer", id=offer["id"])
                    result = collect(engine, offer["id"], offer["prompt_ids"], sampling)
                    structured = sampling.structured_outputs
                    require(structured._backend == BACKEND and structured.grammar == GRAMMAR
                            and type(core.structured_output_manager.backend) is XgrammarBackend,
                            "decision did not use the pinned xgrammar choice grammar")
                    require(result["cache_hit_tokens"] == 0 and not len(pool.cached_block_hash_to_block),
                            "unexpected cache reuse")
                    log.emit("episode", **result)
                    if index % 32 == 0:
                        print(f"completed {index}/{len(encoded)}", flush=True)
            finally:
                engine.engine_core.shutdown()
            (output / "constraint.json").write_text(
                json.dumps(constraint_metadata(len(encoded)), indent=2, sort_keys=True) + "\n"
            )
            log.emit("finished", count=len(encoded))
        except BaseException as error:
            log.emit("failed", kind=type(error).__name__, reason=str(error))
            raise


def audit(output):
    audited = rows(output, MISTRAL)
    observed = json.loads((output / "constraint.json").read_text())
    require(observed == constraint_metadata(len(audited)), "invalid or missing constraint attestation")
    return audited


def verify(output):
    output = Path(output).resolve(strict=True)
    require(output.parent == RAW and output.name.startswith("ch3-choice-") and output.is_dir(),
            "invalid choice acquisition directory")
    subprocess.run(["sha256sum", "--check", "--quiet", str(output / "SHA256SUMS")], cwd=ROOT, check=True)
    require((output / "exit_code.txt").read_text().strip() == "0", "batch did not complete")
    audited = audit(output)
    require(audited == json.loads((output / "receipts.json").read_text()), "sealed audit receipts differ")
    return audited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit", "verify"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    require(output.parent == RAW and output.name.startswith("ch3-choice-") and output.is_dir(),
            "invalid choice acquisition directory")
    if args.mode == "run":
        run(output)
    else:
        audited = audit(output) if args.mode == "audit" else verify(output)
        print(json.dumps(audited, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
