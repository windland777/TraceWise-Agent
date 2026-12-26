"""Local tests for the S4 image source boundary and single-container restart."""

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import s4_docker as s4


class DockerTests(unittest.TestCase):
    def test_build_context_contains_only_sources_and_candidate(self):
        files = {"Dockerfile": b"FROM scratch\n", s4.SERVER: b"# base\n", "test_x.py": b"pass\n"}
        with tempfile.TemporaryDirectory() as d:
            tree = Path(d)
            for name, content in files.items():
                (tree / name).write_bytes(content.replace(b"\n", b"\r\n"))
            (tree / "stray.py").write_bytes(b"not tracked")
            (tree / ".git").mkdir()
            data, hashes = s4._context(files, tree, False)
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                self.assertEqual(sorted(tar.getnames()), sorted(files))
                self.assertEqual(tar.extractfile(s4.SERVER).read(), files[s4.SERVER])
            self.assertEqual(hashes[s4.SERVER], s4._sha(files[s4.SERVER]))
            with self.assertRaises(ValueError):
                s4._context(files, tree, True)
            (tree / s4.SERVER).write_bytes(b"# candidate\n")
            with self.assertRaises(ValueError):
                s4._context(files, tree, False)
            _, fixed = s4._context(files, tree, True)
            self.assertNotEqual(fixed[s4.SERVER], hashes[s4.SERVER])
            (tree / "test_x.py").write_bytes(b"# bypass")
            with self.assertRaises(ValueError):
                s4._context(files, tree, True)

    def test_memory_units(self):
        self.assertEqual(s4._memory("42.92MiB / 128MiB"), 42.92)
        self.assertEqual(s4._memory("2048KiB / 128MiB"), 2)
        self.assertIsNone(s4._memory(""))

    @patch("s4_docker._run")
    def test_health_and_both_counters(self, run):
        run.return_value = b'{"status": "ok"}# HELP...\nrecommendation_seen_ids_total 24\nrecommendation_requests_total 8\n'
        self.assertEqual(s4._scrape(55), dict(healthy=True, requests=8, seen_ids=24))
        self.assertIn("nsenter", run.call_args.args)

    @patch("s4_docker._docker")
    def test_restart_requires_current_identity_and_one_use(self, docker):
        with patch("s4_docker._sources", return_value={}):
            service = s4.LiveService(Path(), "a" * 40, Path())
        service._ready = Mock(
            side_effect=[
                dict(healthy=True, started_at="before"),
                dict(healthy=True, started_at="before"),
                dict(healthy=True, started_at="after"),
            ]
        )
        service._save = Mock(side_effect=lambda name, obj: obj)
        service._events = Mock()
        cid = service.cid = "f" * 64
        service.owned[cid] = dict(image_id="sha256:ok", tag="test:tag")
        with self.assertRaises(PermissionError):
            service.restart()
        service.oom = {"oom_killed": True}
        info = dict(
            Id=cid,
            Image="sha256:ok",
            Config=dict(Labels={s4.LABEL: "another-run"}, Image="test:tag"),
        )
        docker.return_value = json.dumps([info])
        with self.assertRaises(RuntimeError):
            service.restart()
        self.assertNotIn("restart", [c.args[0] for c in docker.call_args_list])
        info["Config"]["Labels"][s4.LABEL] = service.run
        docker.return_value = json.dumps([info])
        self.assertTrue(service.restart()["verified"])
        with self.assertRaises(PermissionError):
            service.restart()
        self.assertEqual(
            [c.args[-1] for c in docker.call_args_list if c.args[0] == "restart"], [cid]
        )

    def test_require_all_three_oom_signals(self):
        for killed, code, events in ((False, 137, 1), (True, 137, 0), (True, 1, 1)):
            with self.subTest(killed=killed, code=code, events=events):
                with patch("s4_docker._sources", return_value={}):
                    service = s4.LiveService(Path(), "0" * 40, Path())
                service.cid = "f" * 64
                service._save = Mock()
                service._ready = Mock(return_value=dict(memory_mib=124))
                service.snapshot = Mock(return_value=dict(running=False))
                service._events = Mock(return_value=events)
                service._inspect = Mock(
                    return_value={"State": dict(OOMKilled=killed, ExitCode=code)}
                )
                with self.assertRaises(RuntimeError):
                    service.observe_oom()

    def test_fixed_load_must_remain_healthy_without_restart_or_oom(self):
        with patch("s4_docker._sources", return_value={}):
            service = s4.LiveService(Path(), "0" * 40, Path())
        cid = "f" * 64
        service.owned[cid] = {}
        service._start = Mock(return_value=cid)
        service._save = Mock(side_effect=lambda name, obj: obj)
        service.oom = {"requests_before_oom": 250000}
        sample = dict(
            memory_mib=15,
            requests=100,
            healthy=True,
            seen_ids=512,
            started_at="same",
            restart_count=0,
        )
        service._ready = Mock(return_value=sample)
        service._inspect = Mock(return_value=dict(State=dict(Running=True, OOMKilled=False)))
        for change, events, expected in [
            ({}, 0, True),
            ({"healthy": False}, 0, False),
            ({"started_at": "different"}, 0, False),
            ({"seen_ids": 10000}, 0, False),
            ({}, 1, False),
        ]:
            with self.subTest(change=change, events=events):
                service._sample = Mock(return_value=dict(sample, requests=s4.TARGET, **change))
                service._events = Mock(return_value=events)
                result = service.verify_fixed(Path())
                self.assertEqual(result["verified"], expected)
                self.assertGreater(result["target_requests"], service.oom["requests_before_oom"])


if __name__ == "__main__":
    unittest.main()
