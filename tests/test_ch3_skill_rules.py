import unittest
from itertools import combinations

from agent_kv.ch3_skill_rules import minimize_skill


VIEW = ("viewer", "available", "view")
AUDIT = ("operator", "available", "audit")
DOMAIN = frozenset((VIEW, AUDIT))


class SkillMinimizationTests(unittest.TestCase):
    def test_exhaustive_small_domain_never_expands_authority(self):
        subsets = [frozenset(rows) for n in range(3) for rows in combinations(DOMAIN, n)]
        for existing in subsets:
            for required in subsets:
                with self.subTest(existing=existing, required=required):
                    if required <= existing:
                        result = minimize_skill(existing, required, DOMAIN)
                        self.assertEqual(result, required)
                        self.assertLessEqual(result, existing)
                    else:
                        with self.assertRaisesRegex(ValueError, "ungranted"):
                            minimize_skill(existing, required, DOMAIN)

    def test_rejects_wildcard_in_either_input(self):
        wildcard = frozenset({("*", "available", "view")})
        for existing, required in ((DOMAIN, wildcard), (wildcard, DOMAIN)):
            with self.assertRaisesRegex(ValueError, "outside the declared"):
                minimize_skill(existing, required, DOMAIN)
