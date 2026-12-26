"""Protocol and controller checks. No inference, external APIs or edits to tracked sources."""

import asyncio
import importlib.util
import json
import os
import unittest
from unittest.mock import patch

from tw_paths import CONTROLLER, REPLAY, SERVICE

import lab_repair
from dual_bridge import PREFIX, tool_block, translate


class ProtocolTests(unittest.TestCase):
    def test_permissions(self):
        tools = [PREFIX + "inspect", "StructuredOutput"]
        block = tool_block('{"tool":"inspect","source":"traces"}', ["inspect"], tools)
        self.assertEqual(block["input"], {"source": "traces"})
        for name in ("Bash", "read_source", "test", "edit"):
            with self.assertRaises(ValueError):
                tool_block(json.dumps({"tool": name}), ["inspect"], tools + [PREFIX + name])
        with self.assertRaises(ValueError):
            tool_block('{"tool":"inspect"}', ["inspect"], [])
        final = tool_block('{"tool":"final","verified":false}', [], tools)
        self.assertEqual(final["name"], "StructuredOutput")
        self.assertFalse(final["input"]["verified"])

    def test_transport_preserves_observations_but_not_cli_preamble(self):
        req = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "local private settings"},
                        {"type": "text", "text": "task"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "name": PREFIX + "inspect",
                            "input": {"source": "metrics"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "content": [{"type": "text", "text": "cpu high"}]}
                    ],
                },
            ]
        }
        chat = translate(req, "rules", "task")
        self.assertEqual([m["role"] for m in chat], ["system", "user", "assistant", "user"])
        self.assertNotIn("private", str(chat))
        self.assertIn("cpu high", chat[-1]["content"])
        with self.assertRaises(ValueError):
            translate(req, "rules", "other task")


@unittest.skipUnless(
    importlib.util.find_spec("claude_agent_sdk") and lab_repair.SOURCE.is_dir(),
    "Requires the paired AIOps checkout and SDK",
)
@unittest.skipUnless(
    (CONTROLLER / "agent/run.py").is_file() and REPLAY.is_dir() and SERVICE.is_dir(),
    "Local controller, replay and service required",
)
class RoleTests(unittest.TestCase):
    def setUp(self):
        import dual_agent

        self.events = []

        def log(role, event, **data):
            self.events.append((role, event, data))

        self.s = dual_agent.Session("s10_ranking", self.model, log, None, {})
        self.actions = []
        self.chats = []

    def model(self, chat):
        self.chats.append(chat)
        return dict(text=json.dumps(self.actions.pop(0)), input_tokens=10, output_tokens=10)

    def test_role_permissions_and_budget(self):
        from dual_hooks import ToolGate

        def tool_names(role):
            return set(self.s.tools(ToolGate(role, "test", self.s.preflight, self.s.log)))

        self.assertEqual(tool_names("diagnose"), {"inspect"})
        self.assertEqual(tool_names("repair"), {"read_source", "edit", "test"})
        self.assertNotIn("怀疑", self.s.inspect("details")["data"])
        with self.assertRaises(ValueError):
            self.s.inspect("details")
        for kind in ["history", "ranking", "failed_tests"]:
            self.s.inspect(kind)
        with self.assertRaises(ValueError):
            self.s.inspect("counter")
        with self.assertRaises(ValueError):
            self.s.read_source("../ranking.py")
        with self.assertRaises(ValueError):
            self.s.edit("anything", "else")
        with self.assertRaises(ValueError):
            self.s.test()

    def test_no_repair_on_unobserved_references(self):
        import lab_routes

        lab_routes.load_controller()
        from agent.core.schema import Diagnosis

        diag = Diagnosis.fallback("unconfirmed")
        diag.confidence, diag.remediation_type = 0.95, "code_fix"
        diag.evidence = ["metrics", "logs"]
        with patch("agent.agents.diagnose.diagnose", return_value={"diagnosis": diag, "meta": {}}):
            result = asyncio.run(self.s.run())
        self.assertEqual(result["route"], "feishu_low_confidence")
        self.assertIsNone(result["fix"])
        self.assertFalse(self.events)

    def test_no_repair_session_without_ticket_grant(self):
        import dual_agent
        import lab_routes

        lab_routes.load_controller()
        from agent.core.schema import Diagnosis

        self.s = dual_agent.Session("s2", self.model, self.s.log, None, {})

        async def misrouted(alert):
            self.s.inspect("metrics")
            self.s.inspect("logs")
            diag = Diagnosis.fallback("unexpected code fix")
            diag.confidence, diag.remediation_type = 0.95, "code_fix"
            diag.evidence, diag.suspect_service = ["metrics", "logs"], "recommendation"
            return {"diagnosis": diag, "meta": {}}

        with (
            patch("agent.agents.diagnose.diagnose", misrouted),
            patch("agent.agents.code_fix.code_fix") as repair,
        ):
            result = asyncio.run(self.s.run())
        repair.assert_not_called()
        self.assertEqual(result["diagnosis"]["remediation_type"], "code_fix")
        self.assertEqual(result["fix"]["degraded"], "no_authorized_worktree")
        self.assertEqual(result["route"], "feishu_fix_unverified")
        self.assertEqual(self.events[0][:2], ("controller", "repair_blocked"))

    @unittest.skipUnless(os.name == "nt", "Local Windows SDK + bundled CLI")
    def test_sdk_cli_two_sessions_cannot_self_certify(self):
        # Script ONLY model responses. The real SDK launches twice on loopback.
        self.actions = [
            {"tool": "inspect", "source": "ranking"},
            {"tool": "inspect", "source": "details"},
            dict(
                tool="final",
                summary="test incident",
                kind="deploy_regression",
                suspect_service="recommendation",
                remediation_type="code_fix",
                confidence=0.91,
                remediation_detail="test handoff",
                evidence=["ranking", "details"],
            ),
            dict(tool="final", verified=True, changed_files=["ranking.py"]),
        ]
        from lab_repair import _worktree

        with _worktree() as (tree, files):
            self.s.tree, self.s.files = tree, files
            result = asyncio.run(self.s.run())
        self.assertFalse(self.actions)
        self.assertEqual(result["route"], "feishu_fix_unverified")
        self.assertFalse(result["fix"]["verified"])
        self.assertIn("ordered_scores", str(self.chats[1]))
        self.assertIn("test handoff", str(self.chats[-1]))
        self.assertNotIn("ordered_scores", str(self.chats[-1]))
        sessions = {r: d["session_id"] for r, e, d in self.events if e == "start"}
        self.assertNotEqual(sessions["diagnose"], sessions["repair"])
        self.assertEqual(
            [r for r, e, d in self.events if e == "sdk_result" and not d["degraded"]],
            ["diagnose", "repair"],
        )
