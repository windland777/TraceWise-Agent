"""MCP authorization tests. Run directly to retain a scripted SDK audit without a GPU."""

import asyncio
import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

from tw_paths import CONTROLLER, REPLAY, ROOT, SERVICE

from dual_bridge import PREFIX
from dual_hooks import ToolGate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = ToolGate("diagnose", "session", Mock(), Mock())
        self.args = {"source": "ranking"}

    def decide(self, name="inspect", args=None, **overrides):
        block = dict(id="call", name=PREFIX + name, input=self.args if args is None else args)
        self.gate.expect(block)
        data = dict(
            session_id="session",
            tool_use_id="call",
            hook_event_name="PreToolUse",
            tool_name=block["name"],
            tool_input=block["input"],
        )
        data.update(overrides)
        out = asyncio.run(self.gate.pre_tool_use(data, "call", {}))
        return out["hookSpecificOutput"]["permissionDecision"]

    def test_reject_role_extra_fields_wrong_type_and_identity(self):
        for request in [
            dict(name="edit", args={"old": "x", "new": "y"}),
            dict(args={"source": "ranking", "extra": 1}),
            dict(args={"source": 5}),
            dict(args={}),
            dict(session_id="other"),
            dict(tool_use_id="other"),
            dict(tool_input={"source": "details"}),
            dict(hook_event_name="PostToolUse"),
            dict(tool_name="mcp__other__inspect"),
        ]:
            with self.subTest(request=request):
                self.assertEqual(self.decide(**request), "deny")
                self.assertIsNone(self.gate.permit)
        self.gate.check.assert_not_called()

    def test_no_replay_or_argument_swap(self):
        self.assertEqual(self.decide(), "allow")
        self.assertEqual(self.gate.consume("inspect", self.args), "call")
        self.assertTrue(self.gate.complete)
        self.assertIsNone(self.gate.consume("inspect", self.args))
        self.assertFalse(self.gate.complete)
        self.assertEqual(self.decide(), "allow")
        self.assertIsNone(self.gate.consume("inspect", {"source": "details"}))
        self.assertIsNone(self.gate.consume("inspect", self.args))
        self.assertEqual(self.decide(), "allow")
        self.gate.expect(dict(id="end", name="StructuredOutput", input={}))
        self.assertIsNone(self.gate.consume("inspect", self.args))

    def test_exception_and_missing_hook_fail_closed(self):
        self.gate.check.side_effect = RuntimeError("never permit this request")
        self.assertEqual(self.decide(), "deny")
        self.assertIsNone(self.gate.permit)
        self.gate.expect(dict(id="next", name=PREFIX + "inspect", input=self.args))
        self.assertFalse(self.gate.complete)
        self.assertIsNone(self.gate.consume("inspect", self.args))


@unittest.skipUnless(
    os.name == "nt" and importlib.util.find_spec("claude_agent_sdk"), "Windows SDK + bundled CLI"
)
@unittest.skipUnless(
    (CONTROLLER / "agent/run.py").is_file() and REPLAY.is_dir() and SERVICE.is_dir(),
    "Local controller, replay and service required",
)
class SdkTests(unittest.TestCase):
    def test_no_hook_decision_degrades_the_sdk_session(self):
        from dual_agent import Session

        actions = iter(
            [
                dict(tool="inspect", source="ranking"),
                dict(
                    tool="final",
                    summary="未取得证据",
                    kind="config",
                    suspect_service="recommendation",
                    remediation_type="info_only",
                    confidence=0.1,
                    remediation_detail="人工复核",
                    evidence=[],
                ),
            ]
        )

        def scripted(chat):
            return dict(text=json.dumps(next(actions)), input_tokens=0, output_tokens=0)

        session = Session("s10_ranking", scripted, Mock(), None, {})
        session.inspect = Mock()
        with patch.object(ToolGate, "pre_tool_use", return_value={}) as missing:
            report = asyncio.run(session.run())
        missing.assert_awaited_once()
        session.inspect.assert_not_called()
        self.assertEqual(session.hook_audit["diagnose"]["requested"], 1)
        self.assertFalse(session.hook_audit["diagnose"]["complete"])
        self.assertEqual(report["route"], "feishu_low_confidence")

    def test_missing_permission_never_calls_handler(self):
        from dual_agent import Session

        session = Session("s10_ranking", None, Mock(), None, {})
        session.inspect = Mock()
        gate = ToolGate("diagnose", "s", session.preflight, session.log)
        inspect = session.tools(gate)["inspect"]
        result = asyncio.run(inspect.handler({"source": "ranking"}))
        session.inspect.assert_not_called()
        self.assertTrue(result["is_error"])
        self.assertEqual(gate.counts["blocked"], 1)

    def test_real_sdk_rejects_before_dispatch(self):
        from dual_agent import execute

        # Only the policy outputs are scripted. Both SDK sessions, hooks and tools are real.
        actions = [
            dict(tool="inspect", source="ranking"),
            dict(tool="inspect", source="ranking"),
            dict(tool="inspect", source="runbook"),
            dict(tool="inspect", source="details"),
            dict(
                tool="final",
                summary="排序回归验证",
                kind="deploy_regression",
                suspect_service="recommendation",
                remediation_type="code_fix",
                confidence=0.9,
                remediation_detail="检查排序",
                evidence=["ranking", "details"],
            ),
            dict(tool="read_source", file="dedupe.py"),
            dict(tool="edit", old="a", new="b"),
            dict(tool="read_source", file="ranking.py"),
            dict(tool="edit", old="key=lambda pair: pair[1]", new="key=lambda pair: abs(pair[1])"),
            dict(tool="test"),
            dict(tool="final", verified=False, changed_files=[]),
        ]

        def scripted(chat):
            return dict(text=json.dumps(actions.pop(0)), input_tokens=0, output_tokens=0)

        # No tokenizer or inference in this deterministic SDK authorization test.
        scripted.count_tokens = lambda _: 0
        if __name__ == "__main__":
            base = ROOT / "runs" / datetime.now().strftime("dual-hook-check-%Y%m%d-%H%M%S-%f")
        else:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            base = Path(tmp.name)
        folder = base / "s10_ranking"
        outcome = asyncio.run(
            execute("s10_ranking", folder, {"ready": "scripted-hook-check"}, scripted)
        )
        self.assertFalse(outcome)  # Deliberately no valid patch.
        self.assertFalse(actions)
        events = [json.loads(s) for s in (folder / "events.jsonl").read_text("utf8").splitlines()]
        decisions = [e for e in events if e["event"] == "pre_tool_use"]
        self.assertEqual(
            [e["decision"] for e in decisions],
            ["allow", "deny", "deny", "allow", "deny", "deny", "allow", "deny", "deny"],
        )
        self.assertEqual(len({e["tool_use_id"] for e in decisions}), len(decisions))
        allowed = [e["tool_use_id"] for e in decisions if e["decision"] == "allow"]
        tools = [e for e in events if e["event"] == "tool"]
        self.assertEqual([e["tool_use_id"] for e in tools], allowed)
        self.assertEqual([e["tool"] for e in tools], ["inspect", "inspect", "read_source"])
        self.assertEqual(tools[-1]["args"], {"file": "ranking.py"})
        self.assertFalse(any(e["event"] in {"error", "dispatch_blocked"} for e in events))
        self.assertEqual(
            [e["degraded"] for e in events if e["event"] == "sdk_result"], [None, None]
        )
        report = json.loads((folder / "report.json").read_text("utf8"))
        receipts = [e for e in events if e["event"] == "context"]
        self.assertEqual(report["context"]["generations"], len(receipts))
        self.assertEqual({r["role"] for r in receipts}, {"diagnose", "repair"})
        self.assertTrue(all(not r["skill"] for r in receipts if r["role"] == "repair"))
        self.assertTrue(all(row["complete"] for row in report["hooks"].values()))
        self.assertTrue(report["cleanup"])
        self.assertFalse(report["notifications_sent"])
        self.assertEqual(report["feishu"]["status"], "preview_only")
        self.assertIn("待人工复核", (folder / "feishu-card.html").read_text("utf8"))
        self.assertFalse(report["verified"] or (folder / "candidate.diff").exists())


if __name__ == "__main__":
    unittest.main()
