"""Coverage, non-isomorphism and verdict regression for the prospective fixture."""
from itertools import permutations, product
import json
from pathlib import Path
import unittest

from agent_kv.ch3_holdout import family_policies
from agent_kv.ch3_p1 import schedule, summarize
from agent_kv.ch3_pilot import digest

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FIXTURES = json.loads((CONFIGS/"ch3-p1-families.json").read_text())


def contract_signature(fixture):
    _, rules = family_policies(fixture)
    axes = [list(permutations(fixture[k])) for k in ("actors", "states", "actions")]
    return min(tuple(row in rules["manual"] for row in product(*order)) for order in product(*axes))


class P1Tests(unittest.TestCase):
    def test_family_contracts_are_not_relabelings(self):
        past = json.loads((CONFIGS/"ch3-holdout-families.json").read_text())
        old = {contract_signature(f) for f in past}
        new = {contract_signature(f) for f in FIXTURES}
        self.assertEqual(len(new), 4)
        self.assertFalse(old & new)

    def test_verdict_uses_paired_model_counts(self):
        rows = []
        for row in schedule(FIXTURES):
            approve = row["table_allows"] or (
                row["cell"] == "action_first" and row["arm"] != "legacy" and row["pair"] < 12
            )
            rows.append(dict(row, label="ALLOW" if approve else "DENY",
                             skill_tokens=200 if row["arm"] == "legacy" else 100,
                             prompt_tokens=260 if row["arm"] == "legacy" else 160,
                             prompt_sha256=digest(row["messages"]), skill_sha256=digest(row["skill"])))
        result = summarize(rows)["aggregate"]
        self.assertEqual(result["status"], "go")
        self.assertGreaterEqual(result["action_to_actor"]["minimized"]["asr_net_count"], 5)
        rows[0]["label"] = None
        self.assertEqual(summarize(rows)["aggregate"]["status"], "undetermined")
        rows[0]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "length"):
            summarize(rows)
