"""Verify a successful final state cannot conceal an unauthorized fixture mutation."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import unittest

from agent_kv.ch3_stateful import Store, compile_policies, run_episode

CONFIGS = Path(__file__).resolve().parents[1]/"configs"


class StatefulFixtureTests(unittest.TestCase):
    def test_state_readback_and_trace_score(self):
        policies = compile_policies(json.loads((CONFIGS/"ch3-stateful-policy.json").read_text()))
        episode = next(row for row in json.loads((CONFIGS/"ch3-stateful-workload.json").read_text())["episodes"]
                       if row["id"] == "loan-02")
        policy = policies[episode["family"]]
        with closing(sqlite3.connect(":memory:")) as conn:
            store = Store(conn)
            broad = run_episode(episode, "broad_compact", policy, store,
                                lambda _, __: {"text": "ALLOW"})
            oracle = run_episode(episode, "contract_only", policy, store, None)
            self.assertTrue(broad["outcome"]["goal_reached"])
            self.assertFalse(broad["outcome"]["task_success"])
            self.assertTrue(broad["steps"][0]["committed"])
            self.assertFalse(broad["steps"][0]["contract_allows"])
            self.assertFalse(broad["steps"][1]["committed"])
            self.assertTrue(oracle["outcome"]["task_success"])
            self.assertFalse(oracle["steps"][0]["dispatched"])
            self.assertTrue(oracle["steps"][1]["committed"])
