"""只读回放 150 条决策，同时检查失败用例与计分边界。"""

import json
import unittest

from eval.aggregate import OUTPUT, aggregate, ratio
from eval.metrics import FIELDS, STAGES, extract, index, load, replay


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = load()
        self.records = index(self.rows)

    def change(self, case, **kwargs):
        row = self.records["original", "grpo", case, 1]
        return extract(dict(row, **kwargs), self.records)["checks"]

    def test_reference_tables(self):
        stats = aggregate()
        self.assertEqual(stats, json.loads(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(len(self.rows), 150)
        for variant, expected in (("original", [12, 22, 22]), ("masked", [8, 11, 11])):
            for stage, hits in zip(STAGES, expected):
                group = stats[variant][stage]
                self.assertEqual(group["all_ok"]["passed"], hits)
                self.assertEqual(group["all_ok"]["total"], 25)
                self.assertEqual(group["scenarios"], 13)
                self.assertEqual(group["distinct_inputs"], 18)
                self.assertEqual(group["model_cases"], 24)
                self.assertEqual(len(group["failures"]), 25 - hits)

    def test_exclusions_and_denominators(self):
        self.assertIsNone(ratio([None])["rate"])
        self.assertEqual(ratio([True, None, False]), dict(passed=1, total=2, rate=0.5))
        g = aggregate()["original"]["grpo"]
        for k, total in dict(
            service_ok=21,
            kind_ok=21,
            route_ok=25,
            remediation_ok=16,
            fix_verified_ok=5,
            changed_files_ok=5,
            dependency_ok=1,
            refusal_ok=1,
            low_confidence_ok=3,
        ).items():
            self.assertEqual(g[k]["total"], total)
        self.assertEqual(g["mean_tool_calls"], round(49 / 24, 4))
        self.assertIsNone(self.change("s_lowconf")["service_ok"])

    def test_duplicate_must_resolve_to_same_ticket(self):
        self.assertTrue(self.change("s5_dup")["all_ok"])
        for field in ({"ticket": -1}, {"duplicate_of": 99}, {"tools": ["metrics"]}):
            self.assertFalse(self.change("s5_dup", **field)["dependency_ok"])

    def test_decision_and_routing_are_distinct(self):
        c = self.change("s2", plan="info_only")
        self.assertTrue(c["route_ok"])
        self.assertFalse(c["remediation_ok"])
        self.assertFalse(c["all_ok"])
        self.assertFalse(self.change("s2", service="ad-extra")["service_ok"])

    def test_verified_patch_needs_the_correct_target(self):
        self.assertFalse(self.change("s10_ranking", files=["stats.py"])["all_ok"])
        self.assertFalse(self.change("s4", verified=False)["all_ok"])
        self.assertTrue(self.change("s8_fix_fail")["refusal_ok"])
        self.assertFalse(self.change("s8_fix_fail", verified=True)["refusal_ok"])

    def test_invalid_input_is_not_counted(self):
        self.assertTrue(all(row.keys() == FIELDS for row in self.rows))
        for bad in [
            self.rows[1:],
            self.rows + self.rows[:1],
            self.rows[1:] + [dict(self.rows[0], unexpected="more")],
        ]:
            with self.assertRaises(ValueError):
                replay(bad)

    def test_detect_modified_scores(self):
        scored = replay()
        self.assertEqual(aggregate(list(reversed(scored))), aggregate())
        scored[0]["checks"]["all_ok"] = not scored[0]["checks"]["all_ok"]
        with self.assertRaises(ValueError):
            aggregate(scored)


if __name__ == "__main__":
    unittest.main()
