"""Runtime isolation tests. These tests never start WSL, a model or a container."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import lab_repair
import s4_repo
import tw_paths as paths


class PathTests(unittest.TestCase):
    def test_worker_forwards_assets_and_script_arguments(self):
        python = "/opt/python/bin/python"
        linux_assets = "/mnt/c/本地 文件"
        with (
            patch.dict(os.environ, {"TW_WSL_PYTHON": python}),
            patch("tw_paths.subprocess.check_output", return_value=linux_assets.encode()) as output,
        ):
            cmd = paths.worker_command("dual_model.py", "base")
        self.assertEqual(output.call_count, 1)
        self.assertEqual(output.call_args.kwargs["cwd"], paths.HERE)
        self.assertEqual(
            cmd[-6:], ["TW_ASSETS=" + linux_assets, python, "-B", "-u", "dual_model.py", "base"]
        )

    def test_missing_or_unexpected_controller_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, "CONTROLLER", Path(tmp)):
            with self.assertRaises(FileNotFoundError):
                paths.check_controller()
            folder = Path(tmp) / "agent"
            folder.mkdir()
            (folder / "run.py").write_text("pass\n", encoding="utf8")
            with self.assertRaises(ValueError):
                paths.check_controller()

    def test_only_history_queries_are_allowed(self):
        with patch("s4_repo.subprocess.run") as run, self.assertRaises(ValueError):
            s4_repo.git(paths.SERVICE, "init")
        run.assert_not_called()

    def test_checkout_digest_matches_windows_and_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            module = tree / s4_repo.MODULE
            module.write_bytes(b"x=1\r\n")
            digest = s4_repo.source_hash(tree)
            module.write_bytes(b"x=1\n")
            self.assertEqual(digest, s4_repo.source_hash(tree))
            module.write_bytes(b"x=2\n")
            self.assertNotEqual(digest, s4_repo.source_hash(tree))


@unittest.skipUnless(
    importlib.util.find_spec("claude_agent_sdk") and (paths.SERVICE / "Dockerfile").is_file(),
    "Local service and SDK required",
)
class HandoffTests(unittest.TestCase):
    def test_s4_handoff_copies_only_pinned_files_and_checks_evidence(self):
        from s4_live import S4Session

        src = lab_repair._source()
        live = Mock(
            tree=paths.SERVICE,
            oom=dict(
                oom_killed=True,
                oom_events=[{}],
                exit_code=137,
                sha=s4_repo.BASE,
                source_sha256=s4_repo.source_hash(paths.SERVICE),
            ),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("s4_live.git", side_effect=["a" * 40, "change"]),
            patch("s4_repair._evaluate", return_value={"history": {"growth": 5000}}),
        ):
            session = S4Session(None, Mock(), Path(tmp), None, live)
            rc = dict(suspect_service="recommendation")
            self.assertFalse(session.prepare_repair(rc))
            session.observed["deploy"] = {}
            self.assertFalse(session.prepare_repair(dict(suspect_service="database")))
            self.assertTrue(session.prepare_repair(rc))
            self.assertEqual({f.name for f in session.tree.iterdir()}, set(src) | {"Dockerfile"})
            self.assertFalse(session.confirm_repair())
            session.read_source(s4_repo.MODULE)
            self.assertFalse(session.confirm_repair())
            live.verify_fixed.assert_not_called()
            self.assertEqual(src, lab_repair._source())
