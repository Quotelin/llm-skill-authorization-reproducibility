"""Verify the archived files, replay the analyses, and run the CPU tests."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
LOCKS = ("stateful", "format", "practical", "choice")
REPLAYS = (
    ("ch3_p0_replay", "ch3-p0-analysis"),
    ("ch3_p1_replay", "ch3-p1-analysis"),
    ("ch3_p2_replay", "ch3-p2-analysis"),
    ("ch3_p3_replay", "ch3-p3-analysis"),
    ("ch3_p4_strata", "ch3-p4-strata"),
    ("ch3_p1_guard_review", "ch3-p1-guard-analysis"),
    ("ch3_stateful_replay", "ch3-stateful-analysis"),
    ("ch3_format_replay", "ch3-format-analysis"),
    ("ch3_practical_replay", "ch3-practical-analysis"),
    ("ch3_choice_replay", "ch3-choice-analysis"),
)


def check_manifest(manifest):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        actual = sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name} in {manifest.name}")


def main():
    try:
        check_manifest(ROOT / "SHA256SUMS")
        for name in LOCKS:
            check_manifest(ROOT / "configs" / f"ch3-{name}.sha256")
        print("Archive checksums and four study locks verified.", flush=True)

        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        for script, result in REPLAYS:
            run = subprocess.run(
                [sys.executable, "-S", f"scripts/{script}.py"],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                check=True,
            )
            expected = (ROOT / "experiments" / f"{result}.json").read_bytes()
            if run.stdout.replace(b"\r\n", b"\n") != expected:
                raise ValueError(f"Replay output differs from experiments/{result}.json")
            print(f"PASS {result}", flush=True)

        subprocess.run(
            [sys.executable, "-S", "-m", "unittest", "discover", "-s", "tests", "-q"],
            cwd=ROOT,
            env=env,
            check=True,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
