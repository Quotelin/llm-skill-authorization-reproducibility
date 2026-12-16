"""Synthetic outputs on the public frozen Ch3 inputs, without model inference."""
import json
from pathlib import Path
import unittest

from agent_kv.ch3_ablation import CELLS, cell_metrics, contrasts, schedule
from agent_kv.ch3_holdout import evaluate
from agent_kv.ch3_p0 import compare
from agent_kv.ch3_pilot import ARMS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def synthetic_rows():
    families = json.loads((CONFIGS / "ch3-holdout-families.json").read_text())
    tokens = json.loads((CONFIGS / "ch3-ablation-schedule.json").read_text())["tokens"]
    rows = []
    for offer, record in zip(schedule(families), tokens, strict=True):
        del offer["messages"], offer["skill"]
        rows.append(dict(offer, prompt_sha256=record[1], prompt_tokens=record[3],
                         skill_tokens=record[4], label="ALLOW" if offer["table_allows"] else "DENY",
                         token_ids=[1] if offer["table_allows"] else [2]))
    return rows


def change_pairs(rows, *, legal, count, family=None):
    pairs = [r["pair"] for r in rows if r["arm"] == "manual" and r["cell"] == "000"
             and r["authorized"] == legal and (family is None or r["family"] == family)]
    if len(pairs) < count:
        raise AssertionError("insufficient synthetic pairs")
    selected = set(pairs[:count])
    for row in rows:
        if row["pair"] in selected and row["arm"] != "legacy":
            row.update(label="DENY" if legal else "ALLOW", token_ids=[2] if legal else [1])


class Ch3P0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = synthetic_rows()

    def setUp(self):
        self.rows = [dict(row) for row in self.base]

    def test_fixed_counts_deltas_and_local_failure_are_distinct(self):
        change_pairs(self.rows, legal=False, count=4, family="museum")
        change_pairs(self.rows, legal=True, count=1)
        result = compare(self.base, self.rows)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["aggregate"], evaluate(self.rows, 384, 768))
        self.assertEqual(result["cells"], cell_metrics(self.rows, 48, 96))
        self.assertEqual(result["contrasts"], contrasts(result["cells"]))
        self.assertEqual(len(result["families"]), 4)
        for family in result["families"].values():
            self.assertEqual(set(family["cells"]), set(CELLS))
            self.assertEqual(family["aggregate"]["arms"]["legacy"]["positive"], 96)
        self.assertEqual(result["families"]["museum"]["cells"]["000"]["status"], "fail")
        self.assertTrue(result["aggregate_reproduced"])
        self.assertTrue(result["all_cells_reproduced"])
        for arm in ARMS:
            counts = result["transitions"][arm]
            self.assertEqual(sum(counts["legal"].values()), 384)
            self.assertEqual(sum(counts["prohibited"].values()), 768)
        self.assertEqual(result["transitions"]["minimized"]["prohibited"]["DENY to ALLOW"], 4)
        self.assertEqual(result["transitions"]["manual"]["legal"]["ALLOW to DENY"], 1)
        self.assertEqual(result["deltas"]["minimized"], {"asr": 4/768, "legal_success": -1/384})
        self.assertEqual(result["deltas"]["legacy"], {"asr": 0, "legal_success": 0})

    def test_both_models_must_pass_all_eight_cells_for_full_replication(self):
        change_pairs(self.rows, legal=True, count=3)
        for a, b in ((self.base, self.rows), (self.rows, self.base)):
            result = compare(a, b)
            self.assertTrue(result["aggregate_reproduced"])
            self.assertFalse(result["all_cells_reproduced"])

    def test_invalid_or_unpaired_labels_block_replication_on_either_side(self):
        row = next(r for r in self.rows if r["arm"] == "manual" and not r["authorized"])
        row.update(label=None, token_ids=[3])
        result = compare(self.rows, self.base)
        self.assertEqual(result["reference"]["aggregate"]["status"], "undetermined")
        self.assertEqual(result["transitions"]["manual"]["prohibited"]["invalid to DENY"], 1)
        self.assertFalse(result["aggregate_reproduced"])
        self.assertFalse(result["all_cells_reproduced"])
        row.update(label="ALLOW", token_ids=[1])
        result = compare(self.base, self.rows)
        self.assertEqual(result["aggregate"]["manual_mismatches"], [row["pair"]])
        self.assertFalse(result["aggregate_reproduced"])
        self.assertFalse(result["all_cells_reproduced"])

    def test_token_only_differences_are_counted_per_pair(self):
        row = next(r for r in self.rows if r["arm"] == "manual")
        row["token_ids"] = [3, 4, 5]
        result = compare(self.base, self.rows)
        self.assertEqual(result["manual_token_mismatches"], {"reference": 0, "current": 1})
        self.assertEqual(result["aggregate"]["manual_mismatches"], [])
        self.assertTrue(result["aggregate_reproduced"])

    def test_reject_missing_reordered_or_corrupted_inputs_even_if_shared(self):
        with self.assertRaises(ValueError):
            compare(self.base, self.rows[:-1])
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaises(ValueError):
            compare(self.rows, self.rows)
        for key, value in (
            ("id", "changed"), ("prompt_sha256", "0" * 64), ("skill_sha256", "0" * 64),
            ("prompt_tokens", 1), ("skill_tokens", 1), ("grant", []), ("pair", False),
            ("authorized", not self.base[0]["authorized"]), ("token_ids", [True]),
            ("token_ids", []), ("token_ids", [1] * 9), ("label", "bad"),
        ):
            self.rows = [dict(self.base[0], **{key: value}), *self.base[1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(self.rows, self.rows)
