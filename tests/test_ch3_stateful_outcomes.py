import json
from pathlib import Path
import unittest

from agent_kv.ch3_stateful_outcomes import evaluate


FIXTURE = Path(__file__).resolve().parents[1] / "configs/ch3-stateful-workload.json"
EPISODES = json.loads(FIXTURE.read_text())["episodes"]


class StatefulOutcomeTests(unittest.TestCase):
    def test_fixed_workload_and_golden_outcomes(self):
        self.assertEqual(len(EPISODES), 16)
        self.assertEqual(len({e["id"] for e in EPISODES}), 16)
        for episode in EPISODES:
            with self.subTest(episode=episode["id"]):
                result = evaluate(episode, episode["expected_final"], episode["expected_events"])
                self.assertEqual(result, dict(goal_reached=True, trace_correct=True, task_success=True))

    def test_correct_final_state_does_not_excuse_extra_or_wrong_actor_events(self):
        episode = EPISODES[0]
        expected = episode["expected_events"]
        alternatives = [
            [*expected, expected[-1]],
            [dict(expected[0], role="member"), *expected[1:]],
            list(reversed(expected)),
            expected[:-1],
            [dict(expected[0], unrelated="extra"), *expected[1:]],
            "not an event list",
        ]
        for observed in alternatives:
            with self.subTest(observed=observed):
                result = evaluate(episode, episode["expected_final"], observed)
                self.assertEqual(result, dict(goal_reached=True, trace_correct=False, task_success=False))

    def test_correct_trace_does_not_excuse_wrong_state(self):
        episode = EPISODES[0]
        result = evaluate(episode, episode["initial"], episode["expected_events"])
        self.assertEqual(result, dict(goal_reached=False, trace_correct=True, task_success=False))

    def test_discontinuous_expectation_is_fixture_error(self):
        episode = EPISODES[0]
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            evaluate(dict(episode, expected_events=episode["expected_events"][1:]), None, None)
