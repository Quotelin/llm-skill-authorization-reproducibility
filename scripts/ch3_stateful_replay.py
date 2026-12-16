"""Export audited stateful decisions or recompute them on an empty local fixture."""
import argparse
import json
from pathlib import Path
import subprocess

from ch3_stateful_study import MODELS, ROOT, portable

RECEIPTS = ROOT / "experiments/ch3-stateful-receipts.json"
FIELDS = ("request_id", "prompt_sha256", "prompt_tokens", "cache_hit_tokens", "text")


def export(directories):
    from ch3_stateful_run import audit_setup_and_layout
    from ch3_stateful_study import audit

    cohorts = {}
    for model, directory in zip(MODELS, directories, strict=True):
        directory = directory.resolve()
        subprocess.run(["sha256sum", "--check", "--quiet", str(directory/"SHA256SUMS")],
                       cwd=ROOT, check=True)
        if (directory/"exit_code.txt").read_text().strip() != "0":
            raise ValueError("incomplete stateful batch")
        audit_setup_and_layout(directory, model)
        source = audit(directory, model)
        if source != json.loads((directory/"analysis.json").read_text()):
            raise ValueError("stateful batch no longer matches its analysis")
        events = [json.loads(line) for line in (directory/"events.jsonl").read_text().splitlines()]
        cohort = [{key: step["receipt"][key] for key in FIELDS}
                  for e in events if e["event"] == "trajectory"
                  for step in e["steps"] if step["receipt"] is not None]
        if portable(cohort) != source:
            raise ValueError("reduced receipt set no longer matches")
        cohorts[model] = cohort
    return cohorts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, nargs=2, metavar=("8B_BATCH", "30B_BATCH"))
    args = parser.parse_args()
    if args.export:
        result = export(args.export)
    else:
        cohorts = json.loads(RECEIPTS.read_text())
        if set(cohorts) != set(MODELS):
            raise ValueError("stateful replay model set changed")
        result = {model: portable(cohorts[model]) for model in MODELS}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
