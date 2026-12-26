"""Exercise the exact pre-generation boundary with deterministic message lengths."""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from dual_bridge import compact
from dual_context import Context, validate
from lab_policy import observe
from test_dual_observation import snapshot


def measure(chat):
    # For branch coverage only. Real workers run the Qwen chat template.
    return len(compact(chat))


def pair(tool, result, **args):
    return [
        dict(role="assistant", content=compact(dict(tool=tool, **args))),
        dict(role="user", content="工具返回\n" + compact(result)),
    ]


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.messages = [dict(role="system", content="policy"), dict(role="user", content="alert")]
        self.worker = Mock(side_effect=lambda chat: {"input_tokens": measure(chat)})
        self.worker.count_tokens = measure
        self.session = SimpleNamespace(generate=self.worker, log=Mock(), observed={})
        self.sources = ["traces", "logs", "metrics", "details"]

    def inspect(self, key):
        result = observe(snapshot(), key)
        self.session.observed[key] = result
        self.messages.extend(pair("inspect", result, source=key))

    def run_chat(self, budget, mode, role="diagnose"):
        ctx = Context(budget, mode, self.sources)
        ctx.generate(self.session, role, self.messages)
        return self.worker.call_args.args[0], ctx.turns[-1]

    def test_baseline_and_summary_preserve_source_and_task(self):
        for key in self.sources[:3]:
            self.inspect(key)
        backup = deepcopy(self.messages)
        sent, raw = self.run_chat(0, "off")
        self.assertEqual(sent, backup)
        self.assertEqual(raw["input_tokens"], raw["before_tokens"])
        sent, relaxed = self.run_chat(4096, "auto")
        self.assertNotIn("history", relaxed["compacted"])
        self.assertEqual(sent[2::2], backup[2::2])
        # Force the second pass only after whole-row compression is exhausted.
        sent, audit = self.run_chat(measure(sent) - 1, "auto")
        self.assertEqual(self.messages, backup)
        self.assertIn("history", audit["compacted"])
        self.assertIn("已查证据", sent[1]["content"])
        self.assertIn('"剩余取证次数":1', sent[1]["content"])
        self.assertIn("details", sent[1]["content"])
        self.assertIn("errors", sent[1]["content"])
        self.assertLess(measure(sent), measure(backup))
        self.assertEqual(audit["skill"]["status"], "rejected")
        self.assertEqual(sent[0], backup[0])
        self.assertTrue(sent[1]["content"].startswith("alert"))
        self.assertEqual(audit["sources"], list(self.session.observed))

    def test_no_available_source_means_no_inspections_left(self):
        self.sources = self.sources[:3]
        for key in self.sources:
            self.inspect(key)
        short, _ = self.run_chat(4096, "off")
        sent, _ = self.run_chat(measure(short) - 1, "off")
        self.assertIn('"剩余取证次数":0', sent[1]["content"])

    def test_keep_memory_when_observation_projection_fits(self):
        self.inspect("metrics")
        self.messages.extend(pair("search_past_incidents", {"historical_advice": "old note"}))
        sent, audit = self.run_chat(measure(self.messages) - 1, "off")
        self.assertEqual(audit["compacted"], ["metrics"])
        self.assertIn("old note", sent[-1]["content"])

    def test_hint_is_optional_not_a_new_source(self):
        self.inspect("traces")
        base, _ = self.run_chat(4096, "off")
        sent, audit = self.run_chat(measure(base), "candidate")
        self.assertEqual(sent, base)
        self.assertEqual(audit["skill"]["status"], "budget_skipped")
        sent, audit = self.run_chat(4096, "candidate")
        self.assertIn("历史参考", sent[1]["content"])
        self.assertTrue(audit["skill"]["injected"])
        self.assertEqual(list(self.session.observed), ["traces"])
        self.assertTrue(all("历史参考" not in m["content"] for m in sent[2:]))
        self.assertEqual(self.messages[1]["content"], "alert")

    def test_budget_cannot_erase_controls(self):
        self.inspect("metrics")
        self.messages.append(dict(role="user", content="格式错误，保留纠错指令"))
        ctx = Context(1, "auto", self.sources)
        with self.assertRaisesRegex(ValueError, "预算"):
            ctx.generate(self.session, "diagnose", self.messages)
        self.worker.assert_not_called()
        self.assertEqual(ctx.summary()["overflows"], 1)
        self.assertEqual(self.session.log.call_args.args, ("diagnose", "context_overflow"))
        self.worker.side_effect = lambda _: {"input_tokens": -1}
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.run_chat(4096, "auto")

    def test_repair_keeps_source_and_regressions_without_diagnostic_advice(self):
        self.session.observed["traces"] = observe(snapshot(), "traces")
        self.messages.extend(pair("read_source", "def sample(): pass", file="a.py"))
        self.messages.extend(
            pair(
                "test",
                dict(
                    verified=False,
                    reason="regression",
                    new_failures=["new_error"],
                    baseline_failed=["old"] * 100,
                    after_failed=["old"] * 100,
                ),
            )
        )
        sent, audit = self.run_chat(measure(self.messages) - 1, "candidate", "repair")
        self.assertEqual(audit["skill"], {})
        self.assertEqual(audit["sources"], [])
        self.assertEqual(audit["compacted"], ["test"])
        self.assertEqual(sent[:5], self.messages[:5])
        self.assertIn("new_error", sent[-1]["content"])
        self.assertIn('"verified":false', sent[-1]["content"])

    def test_cannot_replace_unknown_response_or_treat_memory_as_live_data(self):
        self.inspect("traces")
        self.messages[-1]["content"] = '工具返回\n{"rejected":"unauthorized"}'
        self.messages.extend(pair("search_past_incidents", {"historical_advice": "old" * 600}))
        sent, audit = self.run_chat(measure(self.messages) - 1, "off")
        self.assertEqual(audit["compacted"], ["memory"])
        self.assertEqual(sent[3], self.messages[3])
        self.assertNotIn("old", sent[-1]["content"])

    def test_experimental_advice_cannot_reach_shared_memory_or_notifications(self):
        for mode in ("candidate", "raw"):
            for kwargs in ({"memory": "local"}, {"memory": "eval"}, {"send": True}, {"live": True}):
                with self.assertRaises(ValueError):
                    validate(1200, mode, **kwargs)
        for budget in (4097, -1, True):
            with self.assertRaises(ValueError):
                validate(budget, "auto")
