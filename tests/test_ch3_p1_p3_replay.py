"""The closed Ch3 phases can be replayed without model or GPU packages."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Ch3ClosureReplayTests(unittest.TestCase):
    def test_replays_match_archived_analyses(self):
        for phase in ("p1", "p3"):
            with self.subTest(phase=phase):
                result = subprocess.run(
                    [sys.executable, "-S", f"scripts/ch3_{phase}_replay.py"],
                    cwd=ROOT, env=dict(os.environ, PYTHONPATH="src"),
                    capture_output=True, check=True,
                )
                self.assertEqual(result.stdout, (ROOT/f"experiments/ch3-{phase}-analysis.json").read_bytes())
