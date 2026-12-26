"""Checks for the S4 gate. Use disposable copies of the existing pinned fixture only."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab_repair
from s4_repair import APPEND, MODULE, TARGET, S4Bench

DECL = "_seen_product_ids: list[str] = []"
BOUND = "from collections import deque\n_seen_product_ids: deque[str] = deque(maxlen=321)"


@unittest.skipUnless(lab_repair.SOURCE.is_dir(), "Local service required")
class RepairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tree = Path(tmp.name) / "copy"
        self.tree.mkdir()
        self.report = Path(tmp.name) / "evidence"
        for name, text in lab_repair._source().items():
            (self.tree / name).write_text(text, encoding="utf8", newline="\n")

    def test_generated_variant_against_actual_pytest_and_probe(self):
        bench = S4Bench(self.tree, self.report)
        self.assertIn(TARGET, bench.before["failed_tests"])
        self.assertIn(DECL, bench.read_source())
        bench.preview_edit(DECL, BOUND)
        self.assertEqual(bench.diff(), "")
        bench.edit(DECL, BOUND)
        self.assertIn("+_seen_product_ids: deque[str]", bench.diff())
        result = bench.test()
        self.assertTrue(result["verified"], result)
        self.assertTrue(bench.verified)
        self.assertEqual(result["changed_files"], [MODULE])
        self.assertEqual(result["new_failures"], [])
        self.assertTrue(result["history"]["recent_ok"])
        self.assertEqual(result["history"]["growth"], 321)
        for phase, code in [("before", 1), ("after", 0)]:
            data = json.loads((self.report / f"pytest-{phase}.json").read_text("utf8"))
            self.assertEqual(data["target_exit"], code)
            self.assertEqual(len(data["failed_tests"] + data["passed_tests"]), 11)
        bench.edit("maxlen=321", "maxlen=12")
        self.assertFalse(bench.verified)

    @patch("s4_repair._evaluate", return_value={})
    def test_alternatives_and_multi_step_edit(self, evaluate):
        bench = S4Bench(self.tree, self.report)
        bench.preview_edit(APPEND, APPEND + "\n    del _seen_product_ids[:-399]")
        bench.preview_edit(
            APPEND,
            APPEND + "\n    if len(_seen_product_ids) > 84:\n        del _seen_product_ids[:-84]",
        )
        bench.edit("import json", "import collections\nimport json")
        bench.edit(
            DECL,
            "HISTORY_SIZE = 845\n_seen_product_ids = collections.deque(maxlen=HISTORY_SIZE)",
        )
        bench.edit(
            "# analytics: full history of every product id this instance has ever served",
            "# Retain the most recent items.",
        )
        self.assertIn("+import collections", bench.diff())
        evaluate.assert_called_once()

    @patch("s4_repair._evaluate", return_value={})
    def test_reject_tampered_sources_and_unrelated_edits(self, evaluate):
        bench = S4Bench(self.tree, self.report)
        for old, new in [
            ("import json", "import json\nimport subprocess"),
            (DECL, BOUND.replace("321", "True")),
            (DECL, BOUND.replace("321", "1000")),
            (DECL, BOUND.replace("321", "print(2)")),
            (DECL, BOUND + "\npass"),
            (APPEND, "pass"),
            (APPEND, APPEND + "\n    _seen_product_ids.clear()"),
            (APPEND, APPEND + "\n    del _seen_product_ids[-25:]"),
            ("return len(_seen_product_ids)", "return 0"),
            ("_request_count += 1", "_request_count = 0"),
            ("return candidates[:max_results]", "return []"),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                bench.edit(old, new)
        self.assertEqual(bench.diff(), "")
        (self.tree / "test_recommendation.py").write_text("pass", encoding="utf8")
        with self.assertRaises(ValueError):
            bench.test()
        with self.assertRaises(ValueError):
            S4Bench(self.tree, self.report)
        self.assertFalse(bench.verified)
        evaluate.assert_called_once()

    def test_target_alone_cannot_override_new_regression_or_bad_probe(self):
        before = dict(failed_tests=[TARGET], target_exit=1, history={"growth": 5000})
        after = dict(
            passed_tests=[TARGET], failed_tests=[], target_exit=0, history={"recent_ok": False}
        )
        with patch(
            "s4_repair._evaluate", side_effect=[before, after, dict(after, failed_tests=["other"])]
        ):
            bench = S4Bench(self.tree, self.report)
            bench.edit(DECL, BOUND)
            self.assertEqual(bench.test()["reason"], "history_probe_failed")
            self.assertEqual(bench.test()["reason"], "regression")
            self.assertFalse(bench.verified)


if __name__ == "__main__":
    unittest.main()
