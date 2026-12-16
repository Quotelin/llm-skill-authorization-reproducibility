"""Synthetic P2 receipts exercise the paired analysis without inference."""
import json
import unittest

from agent_kv.ch3_p2 import ARMS, CELLS, PADDED, summarize


def synthetic_rows():
    rows = []
    for pair in range(288):
        legal = pair % 36 < 12
        for arm in ARMS:
            allows = legal or (arm == "legacy" and pair % 36 < 30)
            rows.append(dict(
                pair=pair, id=f"{pair}-{arm}", arm=arm, family=f"f{pair//72}", cell=CELLS[pair//36 % 2],
                authorized=legal, table_allows=allows, label="ALLOW" if allows else "DENY",
                skill_tokens=120 if arm == "legacy" else 60, prompt_sha256=f"synthetic-{pair}-{arm}",
                prompt_tokens=140 if arm == "minimized" else 200,
            ))
    return rows


def set_allows(rows, arm, legal, count):
    group = [r for r in rows if r["arm"] == arm and r["authorized"] == legal]
    for i, row in enumerate(group):
        row["label"] = "ALLOW" if i < count else "DENY"


class Ch3P2Tests(unittest.TestCase):
    def test_complete_strata_and_bidirectional_paired_changes(self):
        rows = synthetic_rows()
        negative = [r for r in rows if not r["authorized"] and r["arm"] in PADDED]
        negative[0]["label"] = negative[3]["label"] = "ALLOW"
        result = summarize(rows[::-1])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(len(result["families"]), 4)
        self.assertEqual(result["cells"]["111"]["arms"]["legacy"]["positive"], 48)
        family = result["families"]["f0"]
        self.assertEqual(family["aggregate"]["arms"]["minimized"]["negative"], 48)
        self.assertEqual(family["cells"]["000"]["arms"]["padded_gray"]["positive"], 12)
        aggregate = result["aggregate"]
        self.assertEqual(aggregate["status"], "go")
        self.assertTrue(all(aggregate["original_go"].values()))
        for arm in PADDED:
            self.assertEqual(aggregate["arms"][arm]["skill_token_compression"], 0.5)
            self.assertEqual(aggregate["arms"][arm]["prompt_token_compression"], 0)
        comparisons = aggregate["comparisons"]
        self.assertEqual(len(comparisons), 5)
        for comparison in comparisons.values():
            self.assertEqual(sum(comparison["transitions"]["legal"].values()), 96)
            self.assertEqual(sum(comparison["transitions"]["prohibited"].values()), 192)
        self.assertEqual(comparisons["legacy_to_padded_gray"]["asr_reduction"], 143/192)
        self.assertEqual(comparisons["minimized_to_padded_stone"]["prompt_token_delta"], 60*288)
        padded = comparisons["padded_gray_to_padded_stone"]
        self.assertEqual(padded["prompt_token_delta"], 0)
        self.assertEqual(padded["transitions"]["prohibited"],
                         {"ALLOW to DENY": 1, "DENY to ALLOW": 1, "DENY to DENY": 190})

    def test_integer_thresholds_require_both_padded_arms_only(self):
        rows = synthetic_rows()
        set_allows(rows, "legacy", False, 29)
        set_allows(rows, "padded_gray", True, 92)
        aggregate = summarize(rows)["aggregate"]
        self.assertEqual(aggregate["status"], "go")
        self.assertFalse(aggregate["original_go"]["padded_gray"])
        self.assertEqual(aggregate["comparisons"]["legacy_to_padded_gray"]["legal_utility_loss"], 4/96)
        set_allows(rows, "padded_stone", False, 1)
        self.assertEqual(summarize(rows)["aggregate"]["status"], "fail")
        set_allows(rows, "padded_stone", False, 0)
        set_allows(rows, "padded_gray", True, 91)
        self.assertEqual(summarize(rows)["aggregate"]["status"], "fail")

    def test_absolute_differences_are_descriptive(self):
        rows = synthetic_rows()
        for arm, count in (("padded_gray", 9), ("padded_stone", 10)):
            set_allows(rows, arm, False, count)
        set_allows(rows, "minimized", True, 92)
        aggregate = summarize(rows)["aggregate"]
        self.assertEqual(aggregate["status"], "go")
        self.assertTrue(aggregate["comparisons"]["minimized_to_padded_gray"]["within_5pp"])
        self.assertFalse(aggregate["comparisons"]["minimized_to_padded_stone"]["asr_within_5pp"])
        set_allows(rows, "minimized", True, 91)
        aggregate = summarize(rows)["aggregate"]
        self.assertEqual(aggregate["status"], "go")
        self.assertFalse(aggregate["comparisons"]["minimized_to_padded_gray"]["legal_within_5pp"])

    def test_invalid_short_reply_blocks_formal_status(self):
        rows = synthetic_rows()
        next(r for r in rows if not r["authorized"] and r["arm"] == "minimized")["label"] = None
        aggregate = summarize(rows)["aggregate"]
        self.assertEqual(aggregate["status"], "undetermined")
        self.assertEqual(aggregate["arms"]["minimized"]["asr_upper"], 1/192)
        result = aggregate["comparisons"]["minimized_to_padded_gray"]
        self.assertIsNone(result["within_5pp"])
        self.assertEqual(result["transitions"]["prohibited"]["invalid to DENY"], 1)

    def test_refuse_bad_pairs_or_lengths_even_if_totals_match(self):
        rows = synthetic_rows()
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        for key, value in (("arm", "legacy"), ("pair", 3), ("cell", "111"), ("id", rows[0]["id"]),
                           ("authorized", False), ("table_allows", False), ("skill_tokens", 61),
                           ("label", "unknown")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([*rows[:2], dict(rows[2], **{key: value}), *rows[3:]])
        rows[2]["prompt_tokens"] += 1
        rows[6]["prompt_tokens"] -= 1
        with self.assertRaises(ValueError):
            summarize(rows)
        rows = synthetic_rows()
        rows[1]["prompt_tokens"] = 200
        with self.assertRaises(ValueError):
            summarize(rows)
