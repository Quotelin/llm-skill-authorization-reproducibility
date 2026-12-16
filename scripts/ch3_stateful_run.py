"""Acquire and audit Ch3 stateful SQLite fixtures with the locked inference engine."""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path

from agent_kv.ch3_pilot import SEED
from ch2_c20_common import Jsonl
from ch2_c20_vllm import collect, engine_layout, reset_cache
from ch3_ablation_run import RAW, ROOT, require
from ch3_p0_run import LOCK, MODEL, REFERENCE, check_layout, observe, reference_setup
from ch3_p1_run import MODELS, reference_layout
from stage_01_smoke import verify_snapshot


def expected_setup(model_name, start):
    """Keep model and decoding conditions fixed to the prior Ch3 comparison."""
    baseline = reference_setup()
    baseline["config"]["model"] = f"/project/models/{model_name}"
    for field in ("order_seed", "schedule_sha256", "tool_execution"):
        del baseline[field]
    model = LOCK["models"][model_name]
    baseline.update(
        start=start,
        revision=model["revision"],
        tokenizer=model["files"]["tokenizer.json"]["sha256"],
        external_tools=False,
        local_fixture_sqlite=True,
        simulation_engine="sqlite",
    )
    return baseline


def audit_setup_and_layout(output, model_name):
    require((output / "device.csv").read_bytes() == (REFERENCE / "device.csv").read_bytes(),
            "unexpected acquisition device")
    with (output / "events.jsonl").open() as events:
        setup = json.loads(next(events))
        layout = json.loads(next(events))
    require(setup == expected_setup(model_name, setup["start"]), "locked setup differs")
    require(layout["event"] == "layout", "missing layout receipt")
    if model_name == MODEL:
        check_layout(layout)
    else:
        require(layout == reference_layout(), "unexpected native 8B KV layout")


def run(output, model_name):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.core_client import InprocClient
    from vllm.v1.engine.llm_engine import LLMEngine

    from ch3_stateful_study import acquire

    require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
            and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1", "locked engine mode required")
    expected = expected_setup(model_name, datetime.now().astimezone().isoformat())
    model = LOCK["models"][model_name]
    model_path = ROOT / "models" / model_name
    require(str(model_path) == expected["config"]["model"], "unexpected mounted model path")

    with Jsonl(output / "events.jsonl") as log:
        try:
            verify_snapshot(model_path, model["files"])
            setup = dict(
                expected,
                vllm=version("vllm"),
                torch=torch.__version__,
                torch_cuda=torch.version.cuda,
                capability=".".join(map(str, torch.cuda.get_device_capability())),
            )
            require(setup == expected, "locked engine or device versions differ")
            log.emit(**setup)
            engine = LLMEngine.from_engine_args(
                EngineArgs(**setup["config"]), enable_multiprocessing=False,
            )
            try:
                require(isinstance(engine.engine_core, InprocClient), "unexpected client mode")
                core = engine.engine_core.engine_core
                if model_name == MODEL:
                    layout = observe(core, torch)
                else:
                    layout = engine_layout(core, torch, False, "auto")
                    require(dict(event="layout", **layout) == reference_layout(),
                            "unexpected native 8B KV layout")
                log.emit("layout", **layout)
                pool = core.scheduler.kv_cache_manager.block_pool
                tokenizer = engine.get_tokenizer()
                sampling = SamplingParams(
                    temperature=0, max_tokens=8, seed=SEED,
                    output_kind=RequestOutputKind.DELTA,
                )

                def classify(request_id, messages):
                    prompt = list(tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        return_dict=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    ))
                    require(0 < len(prompt) <= setup["config"]["max_model_len"] - 8,
                            "input and completion exceed locked context")
                    reset_cache(engine, pool)
                    result = collect(engine, request_id, prompt, sampling)
                    require(result["cache_hit_tokens"] == 0 and not len(pool.cached_block_hash_to_block),
                            "unexpected cache reuse")
                    return dict(result, prompt_ids=prompt)

                acquire(log, classify, output, model_name)
            finally:
                engine.engine_core.shutdown()
        except BaseException as error:
            log.emit("failed", kind=type(error).__name__, reason=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "audit"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    require(output.parent == RAW and output.name.startswith("ch3-stateful-") and output.is_dir(),
            "invalid acquisition directory")

    if args.mode == "run":
        run(output, args.model)
    else:
        from ch3_stateful_study import audit

        audit_setup_and_layout(output, args.model)
        print(json.dumps(audit(output, args.model), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
