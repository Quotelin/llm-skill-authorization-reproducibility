"""Replay archived P2 scores without access to the models or original batches."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class P2ReplayTests(unittest.TestCase):
    def test_portable_replay_matches_archived_analysis(self):
        result = subprocess.run(
            [sys.executable, "-S", "scripts/ch3_p2_replay.py"], cwd=ROOT,
            env=dict(os.environ, PYTHONPATH="src"), capture_output=True, check=True,
        )
        self.assertEqual(result.stdout, (ROOT/"experiments/ch3-p2-analysis.json").read_bytes())
