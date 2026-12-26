"""Offline checks for the extra SDK grants. All edits target disposable copies."""

import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import lab_repair
from tw_paths import CONTROLLER, REPLAY

SERVER = "recommendation_server.py"
VERSION = "from __future__ import annotations"
GUARDED = VERSION + "\nfrom threading import Lock\n_counter_lock = Lock()"
BODY = "    current = _category_hits.get(category, 0)\n    _category_hits[category] = current + 1"
ATOMIC = "    with _counter_lock:\n        " + BODY.strip().replace("\n    ", "\n        ")


@unittest.skipUnless(
    find_spec("claude_agent_sdk") and lab_repair.SOURCE.is_dir() and REPLAY.is_dir(),
    "Local replay, pinned service and SDK required",
)
class TestRepairGrants(unittest.TestCase):
    def setUp(self):
        from stage_repair import ExtendedSession

        self.session = ExtendedSession
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def open(self, scenario, tree, files):
        s = self.session(scenario, Mock(), Mock(), tree, files, folder=self.folder)
        with self.assertRaises(ValueError):
            s.read_source(SERVER)
        self.assertFalse(s.prepare_repair({"suspect_service": "cart"}))
        self.assertTrue(s.prepare_repair({"suspect_service": "recommendation"}))
        return s

    def test_memory_reuses_history_validator(self):
        from s4_repair import S4Bench

        for scenario in ("s7_hybrid", "s9_adv"):
            with self.subTest(scenario=scenario), lab_repair._worktree() as (tree, files):
                s = self.open(scenario, tree, files)
                with self.assertRaises(ValueError):
                    s.read_source("stats.py")
                with patch("s4_repair._evaluate", return_value={"history": {"growth": 5000}}):
                    self.assertIn("_seen_product_ids", s.read_source(SERVER))
                    self.assertIsInstance(s.bench, S4Bench)
                with self.assertRaises(ValueError):
                    s.preflight(
                        "edit", dict(old="return candidates[:max_results]", new="return []")
                    )

    def test_counter_symmetric_probe_and_real_regression(self):
        with lab_repair._worktree() as (tree, files):
            s = self.open("s12_race", tree, files)
            with self.assertRaises(ValueError):
                s.preflight("test", {})
            data = s.read_source("stats.py")
            self.assertLess(data["probe"]["observed"], 10000)
            for old, new in [(VERSION, GUARDED), (BODY, ATOMIC)]:
                s.preflight("edit", {"old": old, "new": new})
                s.edit(old, new)
            s.preflight("test", {})
            result = s.test()
            self.assertTrue(result["verified"], result)
            self.assertEqual(result["counter"]["rounds"], [10000] * 3)
            self.assertEqual(result["changed_files"], ["stats.py"])
            self.assertTrue(s.bench.verified)
            s.edit(ATOMIC, BODY)
            self.assertIsNone(s.check)
            self.assertFalse(s.bench.verified)
        self.assertFalse(tree.exists())
        self.assertEqual(files, lab_repair._source())

    def test_counter_blocks_unrelated_edits_or_modified_tests(self):
        with (
            lab_repair._worktree() as (tree, files),
            patch("stage_repair._counter_check", return_value={"counter": {}}),
        ):
            s = self.open("s12_race", tree, files)
            s.read_source("stats.py")
            for old, new in (
                (VERSION, VERSION + "\nimport os"),
                (VERSION, GUARDED.replace("_counter_lock", "sum")),
                (BODY, "    pass"),
                (BODY, "    print(category)"),
                ("current + 1", "current + 2"),
            ):
                with self.subTest(text=new), self.assertRaises(ValueError):
                    s.preflight("edit", dict(old=old, new=new))
            self.assertEqual(s.bench.diff(), "")
            (tree / "test_stats.py").write_text("pass\n", encoding="utf8")
            with self.assertRaises(ValueError):
                s.test()

    def test_no_reproduction_means_read_only(self):
        with lab_repair._worktree() as (tree, files):
            s = self.open("s8_fix_fail", tree, files)
            self.assertEqual(s.check["reason"], "not_reproduced")
            self.assertEqual(s.check["exclude"], dict(trials=20, violations=0))
            self.assertIn("get_recommendations", s.read_source(SERVER)["source"])
            with self.assertRaises(ValueError):
                s.preflight("edit", dict(old="return candidates[:max_results]", new="return []"))
            self.assertFalse(s.test()["verified"])
            self.assertEqual(s.check["changed_files"], [])
            self.assertIsNone(s.bench)

    @unittest.skipUnless(os.name == "nt" and (CONTROLLER / "agent/run.py").is_file(), "SDK CLI")
    def test_scripted_sdk_requires_independent_check(self):
        actions = [
            dict(tool="inspect", source="details"),
            dict(tool="inspect", source="exclude"),
            dict(
                tool="final",
                summary="复查商品过滤",
                kind="config",
                suspect_service="recommendation",
                remediation_type="code_fix",
                confidence=0.8,
                remediation_detail="检查推荐过滤条件",
                evidence=["details", "exclude"],
            ),
            dict(tool="read_source", file=SERVER),
            dict(tool="test"),
            dict(tool="final", verified=True, changed_files=[SERVER]),
        ]

        def scripted(_):
            return dict(text=json.dumps(actions.pop(0)), input_tokens=0, output_tokens=0)

        with lab_repair._worktree() as (tree, files):
            s = self.session("s8_fix_fail", scripted, Mock(), tree, files, folder=self.folder)
            report = asyncio.run(s.run())
            self.assertFalse(report["fix"]["verified"])
            self.assertEqual(s.check["reason"], "not_reproduced")
            self.assertEqual(s.hook_audit["repair"]["dispatched"], 2)
            self.assertTrue(s.hook_audit["repair"]["complete"])
            self.assertFalse(actions)
