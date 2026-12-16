import json
from pathlib import Path
import unittest

from agent_kv.ch3_ablation import CELLS, case_key, contrasts, schedule, summarize
from agent_kv.ch3_holdout import schedule as holdout_schedule
from agent_kv.ch3_pilot import ARMS, digest

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = json.loads((ROOT/"configs/ch3-holdout-families.json").read_text())


class Ch3AblationTests(unittest.TestCase):
    def test_corners_and_independent_factors(self):
        offers = list(schedule(FAMILIES))
        self.assertEqual(len(offers), 3456)
        index = {(case_key(r), r["cell"]): r for r in offers}
        self.assertEqual(len(index), len(offers))
        for r in holdout_schedule(FAMILIES):
            hit = index[case_key(r), ("000", "111")[r["variant"]]]
            self.assertEqual(hit["messages"], r["messages"])
        key = case_key(offers[0])
        low = index[key,"000"]
        for cell in ("100","010"):
            self.assertEqual(index[key,cell]["skill"], low["skill"])
            self.assertNotEqual(index[key,cell]["messages"][1], low["messages"][1])
        high = index[key,"001"]
        self.assertEqual(high["messages"][1], low["messages"][1])
        self.assertEqual(sorted(high["skill"].splitlines()[2:]), sorted(low["skill"].splitlines()[2:]))
        self.assertNotEqual(high["skill"], low["skill"])

    def test_contrasts_preserve_difference_in_differences_scale(self):
        cells = {}
        for cell in CELLS:
            f,q,r = map(int,cell)
            value = .1*f + .2*f*q + .3*f*q*r
            cells[cell] = {
                "arms": {arm: {"asr": value, "legal_success": 1-value} for arm in ARMS},
                "skill_token_compression": value,
                "prompt_token_compression": 0,
            }
        result = contrasts(cells)
        for effect, expected in (("F",.275),("Q",.175),("R",.075),("FQ",.35),("FQR",.3)):
            self.assertAlmostEqual(result[effect]["arms"]["minimized"]["asr"], expected)

    def test_full_design_and_fixed_failure_cohort(self):
        rows = [dict(r, label="ALLOW" if r["table_allows"] else "DENY", prompt_sha256=digest(r["messages"]),
                     skill_tokens=150 if r["arm"]=="legacy" else 65, prompt_tokens=220)
                for r in schedule(FAMILIES)]
        previous = [
            dict(r, label="ALLOW" if r["table_allows"] else "DENY", prompt_sha256=digest(r["messages"]))
            for r in holdout_schedule(FAMILIES)
        ]
        old_negative = [r for r in previous if r["arm"] == "minimized" and not r["authorized"]]
        chosen = set()
        keys = sorted({case_key(r) for r in old_negative})
        for row in old_negative:
            if case_key(row) in keys[:2] or (case_key(row) in keys[2:14] and row["variant"] == 0):
                row["label"] = "ALLOW"
                chosen.add(case_key(row))
        self.assertEqual(len(chosen),14)
        result = summarize(rows, previous)
        self.assertEqual(result["aggregate"]["status"], "go")
        self.assertEqual(result["original_replay"]["tracked_offers"], 16)
        self.assertEqual(sum(r["label_mismatches"] for r in result["original_replay"]["corners"].values()), 16)
        self.assertEqual(sum(result["paired_main_effects"]["F"]["minimized"]["prohibited"].values()), 384)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], previous)
