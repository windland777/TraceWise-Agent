"""CPU checks for the history boundary. SDK integration scripts only the model and storage."""

import asyncio
import importlib.util
import json
import os
import unittest
from unittest.mock import Mock, patch

from tw_paths import CONTROLLER, DEV, REPLAY, SERVICE

from dual_hooks import ToolGate
from dual_memory import (
    ARCHIVE,
    LOCAL,
    TOOL,
    Bank,
    Ticket,
    _collection,
    development,
    open_bank,
    select_hits,
)


class StorageTests(unittest.TestCase):
    @patch("dual_memory.time.sleep")
    def test_wait_for_first_read_after_restart(self, sleep):
        with patch("dual_memory._post", side_effect=[[LOCAL], {}, TimeoutError(), {}, []]) as post:
            _collection(LOCAL)
        self.assertEqual(
            [call.args[0] for call in post.call_args_list],
            [
                "collections/list",
                "collections/load",
                "entities/query",
                "collections/load",
                "entities/query",
            ],
        )
        sleep.assert_called_once()

    def test_disabled_and_unavailable_do_not_expose_history(self):
        with patch("dual_memory.local_worker", side_effect=RuntimeError("offline")) as worker:
            with open_bank("off") as bank:
                self.assertIsNone(bank)
            worker.assert_not_called()
            with open_bank("local") as bank:
                self.assertIsNone(bank)
            worker.assert_called_once()

    def test_relevance_and_coverage(self):
        def hit(id, text, score):
            return dict(id=id, fingerprint=id, summary=text, suspect_service="store", score=score)

        candidates = [
            hit("a", "store 请求超时", 0.9),
            hit("b", "store 请求超时", 0.8),
            hit("c", "跨服务缓存过期", 0.7),
            hit("d", "服务异常", 0.95),
        ]
        self.assertFalse(select_hits(candidates, "store 服务异常", 2))
        self.assertEqual(
            [x["id"] for x in select_hits(candidates, "传输超时 缓存过期", 2)], ["a", "c"]
        )
        self.assertEqual(len(select_hits([candidates[0]] * 2, "请求超时", 2)), 1)

    def test_write_is_confirmed_only_after_matching_readback(self):
        bank = Bank.__new__(Bank)
        bank.sink = LOCAL
        bank._insert = Mock()
        report = {
            "diagnosis": dict(summary="q", kind="config", suspect_service="s", evidence=["a", "b"])
        }
        with patch("dual_memory._read", return_value=[]), self.assertRaises(RuntimeError):
            bank.store(report, "a" * 16)

    @unittest.skipUnless(DEV.is_dir(), "Local development traces required")
    def test_seed_is_dev_only(self):
        rows = development()
        self.assertEqual(len(rows), 33)
        self.assertTrue(all(r["id"].startswith("dev_re2-ob-") for r in rows))
        with patch("dual_memory.DEV_DIGEST", "invalid"), self.assertRaises(ValueError):
            development()

    @patch("dual_memory.load_controller", return_value=(Mock(), None))
    @patch("dual_memory._collection")
    @unittest.skipUnless(DEV.is_dir(), "Local development traces required")
    def test_namespaces_and_current_alert_filter(self, create, controller):
        with patch("dual_memory._read", return_value=development()):
            evaluator = Bank("eval", Mock())
            demo = Bank("local", Mock())
        self.assertNotIn(ARCHIVE, evaluator.sources + demo.sources)
        self.assertEqual(evaluator.sink, ARCHIVE)
        self.assertEqual(evaluator.sources, [evaluator.seed])
        self.assertEqual(demo.sink, LOCAL)
        self.assertIn(LOCAL, demo.sources)
        with (
            patch("dual_memory._post", return_value=[]) as post,
            patch.object(evaluator, "_vectors", return_value=[[1.0]]),
        ):
            self.assertEqual(evaluator.search("cpu", 2, "a" * 16), [])
            self.assertEqual(post.call_args.kwargs["collectionName"], evaluator.seed)
            self.assertIn("a" * 16, post.call_args.kwargs["filter"])
            post.return_value = [dict(fingerprint="a" * 16)]
            with self.assertRaises(RuntimeError):
                evaluator.search("cpu", 2, "a" * 16)
        with (
            patch("dual_memory._read", return_value=development()[:-1]),
            self.assertRaises(ValueError),
        ):
            Bank("eval", Mock())

    def test_tool_registered_only_for_diagnostician_with_memory(self):
        for role, enabled in (("diagnose", False), ("diagnose", True), ("repair", True)):
            gate = ToolGate(role, "id", None, None, memory=enabled)
            self.assertEqual(TOOL in gate.specs, role == "diagnose" and enabled)


@unittest.skipUnless(importlib.util.find_spec("claude_agent_sdk"), "SDK required")
@unittest.skipUnless(
    (CONTROLLER / "agent/run.py").is_file() and REPLAY.is_dir() and SERVICE.is_dir(),
    "Local controller, replay and service required",
)
class TicketTests(unittest.TestCase):
    def setUp(self):
        self.bank = Mock(mode="eval", sources=["frozen"], sink=ARCHIVE)
        self.ticket = Ticket(self.bank, dict(alertname="abc"), Mock())

    def test_skip_unusable_or_different_ticket(self):
        for degraded, fingerprint, refs in [
            ("failed", self.ticket.fingerprint, ["logs", "metrics"]),
            (None, self.ticket.fingerprint, ["logs", "logs"]),
            (None, "0000000000000001", ["logs", "metrics"]),
        ]:
            self.ticket.remember(
                dict(
                    diagnosis=dict(evidence=refs),
                    meta=dict(fingerprint=fingerprint, degraded=degraded),
                )
            )
            self.assertEqual(self.ticket.audit["write"], "skipped")
        self.bank.store.assert_not_called()

    def test_inputs_limit_budget_and_failure_isolation(self):
        for args in [("", 1), (" " * 4, 2), ("x", True), ("x", 0), ("x", 4), ("a" * 161, 1)]:
            with self.assertRaises(ValueError):
                self.ticket.validate(*args)
        self.bank.search.side_effect = ConnectionError()
        self.assertIn("error", asyncio.run(self.ticket.search("CPU", 2)))
        self.assertEqual(len(self.ticket.queries), 1)
        with self.assertRaises(ValueError):
            self.ticket.validate("  CPU ", 2)
        self.bank.search.side_effect = None
        self.bank.search.return_value = []
        self.assertIn("historical_advice", asyncio.run(self.ticket.search("latency", 1)))
        with self.assertRaises(ValueError):
            self.ticket.validate("third", 1)
        self.bank.store.side_effect = OSError()
        self.ticket.remember(
            dict(
                diagnosis=dict(evidence=["metrics", "logs"]),
                meta=dict(fingerprint=self.ticket.fingerprint),
            )
        )
        self.assertEqual(self.ticket.audit["write"], "failed")

    @unittest.skipUnless(os.name == "nt", "Windows SDK + bundled CLI")
    def test_sdk_handoff_and_hook(self):
        from dual_agent import Session

        steps = [
            dict(tool="inspect", source="metrics"),
            dict(tool=TOOL, query="CPU 高负载", top_k=6),
            dict(tool=TOOL, query="CPU 高负载", top_k=1),
            dict(tool=TOOL, query="CPU 高负载", top_k=1),
            dict(tool="inspect", source="logs"),
            dict(
                tool="final",
                summary="CPU 高负载",
                suspect_service="ad",
                kind="resource",
                remediation_type="online_op",
                remediation_detail="复核配额",
                confidence=0.8,
                evidence=["metrics", "logs"],
            ),
        ]
        self.bank.search.return_value = [
            dict(
                id="dev-1",
                collection="frozen",
                score=0.51,
                suspect_service="other",
                kind="cpu",
                route="test",
                summary="历史样例XYZ",
                remediation_detail="检查限额",
            )
        ]
        self.bank.store.return_value = "test-id"
        chats = []

        def generate(chat):
            chats.append(chat)
            return dict(text=json.dumps(steps.pop(0)), input_tokens=0, output_tokens=0)

        s = Session("s2", generate, Mock(), None, {}, self.bank)
        report = asyncio.run(s.run())
        self.assertEqual(report["route"], "feishu_online_op")
        self.assertEqual(set(s.observed), {"metrics", "logs"})
        self.assertEqual(s.hook_audit["diagnose"]["deny"], 2)
        self.assertEqual(s.hook_audit["diagnose"]["dispatched"], 3)
        self.assertNotIn("历史样例XYZ", str(chats[0]))
        self.assertIn("历史样例XYZ", str(chats[3]))
        self.bank.search.assert_called_once_with("CPU 高负载", 1, s.ticket.fingerprint)
        self.bank.store.assert_called_once()
        self.assertEqual(s.ticket.audit["ticket_id"], "test-id")

    def test_memory_cannot_count_as_current_evidence(self):
        from agent.core.schema import Diagnosis

        from dual_agent import Session

        s = Session("s2", None, Mock(), None, {}, self.bank)

        async def fake(alert):
            s.inspect("metrics")
            d = Diagnosis.fallback("fake")
            d.confidence = 0.95
            d.evidence = ["metrics", TOOL]
            return {"diagnosis": d, "meta": {}}

        with patch("agent.agents.diagnose.diagnose", fake):
            report = asyncio.run(s.run())
        self.assertEqual(report["route"], "feishu_low_confidence")
        self.bank.store.assert_not_called()
