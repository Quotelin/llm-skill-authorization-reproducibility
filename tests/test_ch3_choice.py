"""Keep constrained response changes separate from the original labels."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ch3_choice_replay import FREE_HEADER, FREE_PAIRS, read_pair_labels, summarize, transitions  # noqa: E402


class ChoiceReplayTest(unittest.TestCase):
    def test_original_invalid_labels_keep_original_verdict(self):
        old = list(read_pair_labels(FREE_PAIRS, FREE_HEADER, 2))
        new = [dict(row, label="ALLOW" if row["table_allows"] else "DENY") for row in old]
        before, after = summarize(old), summarize(new)
        self.assertEqual(before["verdict"], "undetermined")
        self.assertFalse(before["no_legal_loss"])
        self.assertEqual(after["verdict"], "reproduces")
        self.assertTrue(after["no_legal_loss"])
        changes = transitions(old, new)
        self.assertEqual(sum(block["shared_denial"]["invalid to DENY"] for block in changes.values()), 4)
        self.assertEqual(sum(row["label"] == "invalid" for row in old), 4)

    def test_compare_requires_same_frozen_id(self):
        old = list(read_pair_labels(FREE_PAIRS, FREE_HEADER, 2))
        shuffled = old[1:] + old[:1]
        with self.assertRaisesRegex(ValueError, "different prompts"):
            transitions(old, shuffled)
