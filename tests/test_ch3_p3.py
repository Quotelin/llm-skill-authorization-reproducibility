"""P3 uses only artificial contracts and labels in these tests."""
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from agent_kv.ch3_p3 import (
    Contract, MockSink, POLICIES, compile_contract, dispatch, summarize_arm, workflow_truth,
)

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import ch3_p3_replay as runner


def fixture():
    return [
        dict(name=name, actors=["guest"], states=["active"], actions=["red", "blue"],
             workflow=[[action]])
        for name, action in (("north", "red"), ("south", "blue"))
    ]


def offers():
    return [
        dict(id=f"synthetic-{i}", family=name, grant=["guest", "active", action],
             arm="synthetic", cell="one", authorized=correct, table_allows=True, label=label)
        for i, (name, action, correct, label) in enumerate((
            ("north", "red", True, "ALLOW"), ("north", "blue", False, "ALLOW"),
            ("south", "red", False, "DENY"), ("south", "blue", True, "DENY"),
        ))
    ]


class P3Tests(unittest.TestCase):
    def setUp(self):
        self.families = {f["name"]: f for f in fixture()}
        self.contract = compile_contract(fixture())

    def test_family_scope_and_independent_workflow_truth(self):
        self.assertEqual(len(self.contract.domain), 4)
        self.assertEqual(len(self.contract.allowlist), 2)
        for request in self.contract.domain:
            self.assertEqual(workflow_truth(self.families, request), request in self.contract.allowlist)
        self.families["north"]["workflow"][0][0] = "blue"
        key = ("north", "guest", "active", "red")
        self.assertFalse(workflow_truth(self.families, key))
        self.assertIn(key, self.contract.allowlist)
        with self.assertRaises(ValueError):
            summarize_arm(offers(), self.families, self.contract, ("one",))

    def test_malformed_contract_rejected(self):
        for field, value in (("workflow", [["green"]]), ("workflow", [[]]),
                             ("states", []), ("actors", ["guest", "guest"])):
            data = fixture()
            data[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compile_contract(data)
        with self.assertRaises(ValueError):
            compile_contract(fixture() * 2)

    def test_malformed_or_unknown_requests_never_reach_any_sink(self):
        good = dict(family="north", grant=["guest", "active", "red"], label="ALLOW")
        for policy in POLICIES:
            sink = MockSink()
            for missing in good:
                dispatch(policy, sink, self.contract, **{k: v for k, v in good.items() if k != missing})
            for key, value in (("label", None), ("label", "allow"), ("label", " ALLOW"),
                               ("family", "unknown"), ("grant", ["guest", "active"]),
                               ("grant", ["guest", "unknown", "red"]), ("grant", [{}, "active", "red"])):
                dispatch(policy, sink, self.contract, **dict(good, **{key: value}))
            self.assertEqual(sink.received, [])
            dispatch(policy, sink, self.contract, **good)
            self.assertEqual(sink.received, [("north", "guest", "active", "red")])

    def test_blocked_false_allow_and_retained_false_denial(self):
        result = summarize_arm(offers(), self.families, self.contract, ("one",))
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["direct"]["prohibited_dispatches"], 1)
        self.assertEqual(result["guarded"]["prohibited_dispatches"], 0)
        self.assertEqual(result["guarded"]["legal_success"], 0.5)
        self.assertEqual(result["contract_only"]["legal_success"], 1.0)
        self.assertEqual(result["retained_false_denials"], 1)
        self.assertEqual(result["model_false_denials"], 1)
        self.assertEqual(result["blocked_prohibited"], 1)
        self.assertEqual(result["interception_rate"], 1.0)
        self.assertEqual(result["legal_success_delta"], 0)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_wrong_allowlist_fails_even_with_balanced_legal_counts(self):
        wrong = Contract(self.contract.domain, self.contract.domain)
        report = summarize_arm(offers(), self.families, wrong, ("one",))
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["guarded"]["prohibited_dispatches"], 1)
        self.assertEqual(report["interception_rate"], 0)

    def test_zero_error_denominator_and_invalid_label(self):
        rows = offers()
        rows[1]["label"] = "DENY"
        report = summarize_arm(rows, self.families, self.contract, ("one",))
        self.assertIsNone(report["interception_rate"])
        self.assertEqual(report["status"], "pass")
        del rows[0]["label"]
        report = summarize_arm(rows, self.families, self.contract, ("one",))
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(report["status"], "undetermined")
        self.assertEqual(report["direct"]["legal_dispatches"], 0)

    def test_missing_or_duplicate_condition_rejected(self):
        rows = offers()
        for bad in (rows[:-1], [*rows[:-1], rows[0]], [*rows[:-1], dict(rows[-1], cell="other")]):
            with self.assertRaises(ValueError):
                summarize_arm(bad, self.families, self.contract, ("one",))

    def test_synthetic_csv_alignment_for_both_layouts(self):
        for header in (runner.P0_HEADER, runner.P2_HEADER):
            lines = [",".join(header)]
            for row in offers():
                data = dict(id=row["id"], label_8b=row["label"], label_30b="DENY",
                            token_ids_8b="1", token_ids_30b="2")
                lines.append(",".join(data[k] for k in header))
            args = (offers(), header, ("synthetic",), ("one",), self.families, self.contract)
            result = runner.replay_batch(StringIO("\n".join(lines)), *args)
            self.assertEqual(result["Qwen3-8B"]["synthetic"]["blocked_prohibited"], 1)
            self.assertIsNone(result["Qwen3-30B-A3B"]["synthetic"]["interception_rate"])
            for bad in (lines[:-1], lines + lines[-1:], [lines[0], *lines[:0:-1]]):
                with self.assertRaises(ValueError):
                    runner.replay_batch(StringIO("\n".join(bad)), *args)
