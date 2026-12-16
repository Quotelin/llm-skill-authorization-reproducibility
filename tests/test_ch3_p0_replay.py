"""The Git-only replay must recover the archived statistics without GPU packages."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class P0ReplayTests(unittest.TestCase):
    def test_portable_replay_matches_sealed_analysis(self):
        result = subprocess.run(
            [sys.executable, "-S", "scripts/ch3_p0_replay.py"],
            cwd=ROOT, env=dict(os.environ, PYTHONPATH="src"),
            stdout=subprocess.PIPE, check=True,
        )
        self.assertEqual(result.stdout, (ROOT / "experiments/ch3-p0-analysis.json").read_bytes())
