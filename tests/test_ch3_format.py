"""Check the finite-domain design and its preregistered comparison rule."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ch3_format_inputs import ARMS, base_offers  # noqa: E402
from ch3_format_replay import compare, planned_rows, summarize, verdict  # noqa: E402


class FormatBaselineTest(unittest.TestCase):
    def test_plan_balances_every_arm_in_every_family(self):
        offer_counts = Counter()
        ordering = Counter()
        for _, quartet in groupby(planned_rows(), key=lambda row: row["pair"]):
            four = list(quartet)
            self.assertEqual({row["arm"] for row in four}, set(ARMS))
            self.assertEqual(len({row["prompt_tokens"] for row in four}), 1)
            self.assertEqual(len({row["query"] for row in four}), 1)
            self.assertEqual(len({row["prompt_sha256"] for row in four}), 4)
            for index, row in enumerate(four):
                offer_counts[row["family"], row["arm"], row["authorized"]] += 1
                ordering[row["family"], row["arm"], index] += 1
        self.assertEqual(len(list(base_offers())), 576)
        self.assertEqual(len(offer_counts), 32)
        for (_, _, positive), count in offer_counts.items():
            self.assertEqual(count, 12 if positive else 24)
        self.assertEqual(set(ordering.values()), {9})

    def test_equivalent_labels_and_corrupt_length(self):
        rows = [dict(row, label="ALLOW" if row["authorized"] else "DENY") for row in planned_rows()]
        summary = summarize({"first": rows, "second": rows})
        self.assertEqual(summary["cross_model_verdict"], "neither")
        self.assertEqual(summary["models"]["first"]["aggregate"]["arms"]["table_gray"]["legal_allow"], 48)
        rows[0]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched prompt"):
            compare(rows, 48, 96)

    def test_decision_uses_paired_integer_thresholds_in_both_fillers(self):
        common = dict(prohibited_decrease=5, legal_increase=-2, invalid=0)
        comparisons = dict(gray=dict(common), stone=dict(common))
        self.assertEqual(verdict(comparisons, 48, 96), "table")
        comparisons["stone"]["prohibited_decrease"] = 4
        self.assertEqual(verdict(comparisons, 48, 96), "neither")
        comparisons["stone"].update(prohibited_decrease=5, legal_increase=-3)
        self.assertEqual(verdict(comparisons, 48, 96), "neither")
        for current in comparisons.values():
            current.update(prohibited_decrease=-5, legal_increase=2)
        self.assertEqual(verdict(comparisons, 48, 96), "text")
        comparisons["stone"]["invalid"] = 1
        self.assertEqual(verdict(comparisons, 48, 96), "undetermined")
