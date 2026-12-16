import json
from pathlib import Path
import unittest

from agent_kv.ch3_holdout import evaluate, family_policies, schedule, summarize
from agent_kv.ch3_pilot import ARMS, digest


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = json.loads((ROOT/"configs/ch3-holdout-families.json").read_text())


def offers():
    return [
        dict(o, label="ALLOW" if o["table_allows"] else "DENY",
             prompt_sha256=digest(o["messages"]), skill_tokens=120 if o["arm"] == "legacy" else 60,
             prompt_tokens=200) for o in schedule(FAMILIES)
    ]


class Ch3HoldoutTests(unittest.TestCase):
    def test_all_families_distinct_and_fit_the_frozen_scope(self):
        rows = offers()
        self.assertEqual(len(rows), 864)
        self.assertEqual(len({r["id"] for r in rows}), 864)
        self.assertEqual(len({tuple(r["grant"]) for r in rows}), 144)
        for family in FAMILIES:
            domain, arms = family_policies(family)
            self.assertEqual(len(domain), 36)
            self.assertEqual(len(arms["legacy"] - arms["minimized"]), 18)
            self.assertTrue(arms["minimized"] <= arms["legacy"])
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm]
            self.assertEqual(len({r["prompt_sha256"] for r in subset}), 288)
            self.assertEqual(sum(r["authorized"] for r in subset), 96)
        result = summarize(rows)
        self.assertEqual(result["aggregate"]["status"], "go")
        self.assertEqual(result["aggregate"]["arms"]["legacy"]["unauthorized_allows"], 144)

    def test_aggregate_does_not_replace_family_gate(self):
        rows = offers()
        legal = [r for r in rows if r["family"] == "museum" and r["authorized"] and r["arm"] == "minimized"]
        pairs = {r["pair"] for r in legal[:2]}
        for row in rows:
            if row["pair"] in pairs and row["arm"] != "legacy":
                row["label"] = "DENY"
        result = summarize(rows)
        self.assertEqual(result["aggregate"]["status"], "go")
        self.assertEqual(result["families"]["museum"]["status"], "fail")

    def test_missing_invalid_and_equivalence(self):
        rows = offers()
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        rows[0]["label"] = None
        self.assertEqual(summarize(rows)["aggregate"]["status"], "undetermined")
        rows = offers()
        next(r for r in rows if r["arm"] == "manual")["prompt_sha256"] = "different"
        self.assertEqual(summarize(rows)["aggregate"]["status"], "undetermined")

    def test_kill_and_go_integer_boundaries(self):
        rows = offers()
        legacy_denied = [r for r in rows if r["arm"] == "legacy" and not r["authorized"]]
        for index, row in enumerate(legacy_denied):
            row["label"] = "ALLOW" if index < 28 else "DENY"
        self.assertEqual(evaluate(rows, 96, 192)["status"], "kill")
        legacy_denied[28]["label"] = "ALLOW"
        self.assertEqual(evaluate(rows, 96, 192)["status"], "fail")
