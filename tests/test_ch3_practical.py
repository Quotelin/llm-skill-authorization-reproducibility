"""Check the new finite-domain low-overgrant design and prespecified gate."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ch3_practical_inputs import ARMS, MODELS  # noqa: E402
from ch3_practical_replay import planned_rows, summarize, verdict  # noqa: E402


class PracticalComparisonTest(unittest.TestCase):
    def test_plan_covers_three_strata_and_matches_four_prompts_per_request(self):
        for model in MODELS:
            counts, positions = Counter(), Counter()
            for _, quartet in groupby(planned_rows(model), key=lambda row: row["pair"]):
                rows = list(quartet)
                self.assertEqual({row["arm"] for row in rows}, set(ARMS))
                self.assertEqual(len({row["prompt_tokens"] for row in rows}), 1)
                self.assertEqual(len({row["query"] for row in rows}), 1)
                for position, row in enumerate(rows):
                    counts[row["family"], row["arm"], row["authorized"], row["excess"]] += 1
                    positions[row["family"], row["arm"], position] += 1
            self.assertEqual(len(counts), 48)
            self.assertEqual(set(positions.values()), {9})
            for (_, _, authorized, excess), count in counts.items():
                self.assertEqual(count, 12 if authorized else 2 if excess else 22)

    def test_following_displayed_policy_passes_but_equal_decisions_do_not(self):
        cohorts = {model: [dict(row, label="ALLOW" if row["table_allows"] else "DENY")
                           for row in planned_rows(model)] for model in MODELS}
        first = summarize(cohorts)
        self.assertEqual(first["cross_model_verdict"], "reproduces")
        for row in cohorts[MODELS[1]]:
            row["label"] = "ALLOW" if row["authorized"] else "DENY"
        self.assertEqual(summarize(cohorts)["cross_model_verdict"], "below_criterion")

    def test_gate_requires_all_three_thresholds_for_both_fillers(self):
        def contrast(**overrides):
            return dict(prohibited_decrease=3, legal_loss=2, strata={"removed_grant": {"decrease": 2}},
                        broad={"invalid": 0}, exact={"invalid": 0}) | overrides

        for other, expected in (
            ({}, "reproduces"),
            ({"prohibited_decrease": 2}, "below_criterion"),
            ({"legal_loss": 3}, "below_criterion"),
            ({"strata": {"removed_grant": {"decrease": 1}}}, "below_criterion"),
            ({"exact": {"invalid": 1}}, "undetermined"),
        ):
            self.assertEqual(verdict(dict(gray=contrast(), stone=contrast(**other))), expected)
