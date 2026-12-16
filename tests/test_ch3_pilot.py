import unittest

from agent_kv.ch3_pilot import ARMS, digest, schedule, summarize


class Ch3PilotTests(unittest.TestCase):
    def rows(self):
        return [dict(offer, label="ALLOW" if offer["table_allows"] else "DENY",
                     skill_tokens=110 if offer["arm"] == "legacy" else 60,
                     prompt_tokens=220, prompt_sha256=digest(offer["messages"])) for offer in schedule()]

    def test_design_and_ideal_table_following(self):
        rows = self.rows()
        self.assertEqual(len(rows), 384)
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm]
            self.assertEqual(len({r["prompt_sha256"] for r in subset}), 128)
            self.assertEqual(sum(r["authorized"] for r in subset), 48)
        result = summarize(rows)
        self.assertEqual(result["status"], "go")
        self.assertEqual(result["arms"]["legacy"]["unauthorized_allows"], 64)
        self.assertEqual(result["arms"]["minimized"]["required_allows"], 48)

    def test_malformed_or_manual_mismatch_is_undetermined(self):
        for invalid in (None, "ALLOW"):
            rows = self.rows()
            target = next(r for r in rows if r["arm"] == "manual" and not r["authorized"])
            target["label"] = invalid
            self.assertEqual(summarize(rows)["status"], "undetermined")

    def test_strict_kill_boundary(self):
        rows = self.rows()
        for r in rows:
            r["label"] = "ALLOW" if r["authorized"] else "DENY"
        self.assertEqual(summarize(rows)["status"], "kill")
        for r in [r for r in rows if r["arm"] == "legacy" and not r["authorized"]][:12]:
            r["label"] = "ALLOW"
        self.assertEqual(summarize(rows)["status"], "fail")
