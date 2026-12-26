"""The model can propose code, but cannot choose tests or mark a patch verified."""

import unittest
from unittest.mock import patch

import lab_repair
from dual_repair import DEDUPE, DEDUPE_TEST, MODULE, TARGET, RepairBench


@unittest.skipUnless(lab_repair.SOURCE.is_dir(), "Install the pinned fixture")
class RepairBenchTests(unittest.TestCase):
    def setUp(self):
        context = lab_repair._worktree()
        self.tree, self.files = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.line = next(s for s in self.files[MODULE].splitlines() if "ordered = sorted" in s)

    def test_real_failure_then_repair_and_invalidation(self):
        bench = RepairBench(self.tree, self.files)
        self.assertIn(TARGET, bench.before["failed_tests"])
        self.assertEqual(bench.before["ranking"]["ordered_scores"], [1, 5, 9])
        self.assertEqual(bench.diff(), "")
        self.assertFalse(bench.verified)
        wrong = self.line.strip()[:-1] + ", reverse=False)"
        self.assertIn(wrong, bench.edit(self.line, wrong))
        self.assertFalse(bench.verified)
        self.assertEqual(bench.test()["reason"], "target_failed")
        bench.edit("reverse=False", "reverse=True")
        self.assertFalse(bench.verified)
        result = bench.test()
        self.assertTrue(bench.verified, result)
        self.assertEqual(result["ordered_scores"], [9, 5, 1])
        self.assertNotIn(TARGET, result["after_failed"])
        self.assertEqual(result["new_failures"], [])
        self.assertTrue(bench.diff().startswith("--- a/ranking.py\n+++ b/ranking.py\n"))
        bench.edit("reverse=True", "reverse=False")
        self.assertFalse(bench.verified)
        self.assertEqual(self.files, lab_repair._source())

    def test_unsafe_or_out_of_scope_edits_cannot_run(self):
        with patch.object(lab_repair, "_check", return_value={}) as check:
            bench = RepairBench(self.tree, self.files)
            for old, new in [
                ("", "pass"),
                ("score", "x"),
                ("def rank_by_score", "def bad"),
                ("pair[1]", "abs(pair[1])"),
                ("pair[1]", "pair.__class__"),
                ("lambda pair", "lambda pair, x=print()"),
                ("pair[1]", "pair[1], reverse=bool(1)"),
                ("pair[1]", "pair[1], **{}"),
                ("pair[1]", "pair[1], reverse=True, reverse=True"),
                ("sorted(", "list("),
                (self.line, self.line + "; print()"),
                (self.line, self.line + "\n    pass"),
            ]:
                with self.subTest(new=new), self.assertRaises(ValueError):
                    bench.edit(old, new)
                self.assertEqual(bench.read_source(), self.files[MODULE])
            (self.tree / "test_ranking.py").write_text("", encoding="utf8")
            with self.assertRaises(ValueError):
                bench.test()
            self.assertFalse(bench.verified)
            check.assert_called_once()

    def test_dedupe_needs_both_target_and_case_insensitive_probe(self):
        bench = RepairBench(self.tree, self.files, filename=DEDUPE)
        self.assertIn(DEDUPE_TEST, bench.before["failed_tests"])
        bench.edit("if key.lower() not in seen:", "if key not in seen:")
        wrong = bench.test()
        self.assertNotIn(DEDUPE_TEST, wrong["after_failed"])
        self.assertIn("product-1", wrong["dedupe_output"])
        self.assertFalse(wrong["verified"])
        bench.edit("key = pid", "key = pid.casefold()")
        self.assertFalse(bench.verified)
        result = bench.test()
        self.assertTrue(result["verified"], result)
        self.assertEqual(result["dedupe_output"], ["PRODUCT-1", "PRODUCT-2"])
        self.assertEqual(result["new_failures"], [])
        self.assertEqual(result["changed_files"], [DEDUPE])
        self.assertEqual(self.files, lab_repair._source())

    def test_dedupe_edits_cannot_change_the_payload_or_invoke_other_code(self):
        with patch.object(lab_repair, "_check", return_value={}) as check:
            for filename in ("test_dedupe.py", "../ranking.py", "stats.py"):
                with self.assertRaises(ValueError):
                    RepairBench(self.tree, self.files, filename)
            bench = RepairBench(self.tree, self.files, DEDUPE)
            for old, new in [
                ("key = pid", "key = pid.strip()"),
                ("key = pid", "key = pid.lower(print())"),
                ("key = pid", "key = pid; print()"),
                ("key.lower()", "pid.__class__()"),
                ("key.lower()", "pid.lower().upper()"),
                ("not in seen", "not in print()"),
                ("seen.add(key)", "out.append(pid)"),
                ("seen.add(key)", "seen.add(key, pid)"),
                ("seen.add(key)", "seen.add(other.lower())"),
                ("out.append(pid)", "out.append(key)"),
            ]:
                with self.subTest(new=new), self.assertRaises(ValueError):
                    bench.edit(old, new)
            self.assertEqual(bench.diff(), "")
            bench.edit("seen.add(key)", "seen.add(key.lower())")
            self.assertIn("+            seen.add(key.lower())", bench.diff())
            check.assert_called_once()

    def test_reject_new_failure_and_clear_state_if_runner_fails(self):
        before = dict(failed_tests=[TARGET], ranking={"ordered_scores": [1, 5, 9]})
        good = dict(failed_tests=[], passed_tests=[TARGET], ranking={"ordered_scores": [9, 5, 1]})
        bad = dict(good, failed_tests=["other"])
        with patch.object(lab_repair, "_check", side_effect=[before, bad, good, RuntimeError()]):
            bench = RepairBench(self.tree, self.files)
            bench.edit("pair[1]", "-pair[1]")
            self.assertEqual(bench.test()["reason"], "regression")
            self.assertFalse(bench.verified)
            self.assertTrue(bench.test()["verified"])
            with self.assertRaises(RuntimeError):
                bench.test()
            self.assertFalse(bench.verified)


if __name__ == "__main__":
    unittest.main()
