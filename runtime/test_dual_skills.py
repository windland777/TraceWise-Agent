"""Portable skill-gate tests. No model, controller, labels, or network required."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import dual_skills as skills


def observation(before=20, during=90, count=2):
    return {
        "traces": {
            "source": "recorded",
            "columns": "before,during [spans, errors, error_fraction, max_ms]",
            "data": {"svc": [[3, 0, 0, before], [count, 0, 0, during]]},
        }
    }


class SkillGateTests(unittest.TestCase):
    sources = ("traces", "logs", "metrics", "details")

    def test_disabled_gate_is_inert(self):
        with patch.object(skills, "_load") as load:
            hint, audit = skills.SkillGate("off").select(observation(), self.sources)
        self.assertIsNone(hint)
        self.assertEqual(audit["status"], "off")
        load.assert_not_called()
        with self.assertRaises(ValueError):
            skills.SkillGate("other")

    def test_real_approval_gate_is_rejected_even_on_a_hit(self):
        for mode, status in (("auto", "rejected"), ("shadow", "shadow")):
            hint, audit = skills.SkillGate(mode).select(observation(), self.sources)
            self.assertIsNone(hint)
            self.assertEqual(audit["id"], "skill-latency")
            self.assertEqual(audit["status"], status)
            self.assertEqual(audit["decision"], "rejected")
            self.assertFalse(audit["checks"]["beat_none"])
            self.assertEqual(audit["trigger"]["during_ms"], 90)
            self.assertEqual(audit["trigger"]["service"], "svc")

        # Exercise a hypothetical future admission without touching the frozen report.
        index, _, _ = skills._load()
        approved = (index, "unit-test-only", {"status": "admitted", "checks": {}})
        with patch.object(skills, "_load", return_value=approved):
            hint, audit = skills.SkillGate("auto").select(observation(), self.sources)
            self.assertIn("核验", hint)
            self.assertEqual(audit["status"], "eligible")
            self.assertIsNone(skills.SkillGate("shadow").select(observation(), self.sources)[0])

    def test_trigger_is_measured_and_specific_to_available_sources(self):
        gate = skills.SkillGate("candidate")
        for seen in [
            {},
            {"details": {"data": "latency +1000ms"}},
            {"metrics": {"cpu_cores": 8}},
            {"container": {"oom_killed": True}},
            observation(1, 20),
            observation(100, 199),
            observation(count=0),
            observation(during=None),
            observation(during=float("inf")),
            {"traces": {"data": {"svc": [[1, 0, 0, 15], [2, 0, 0, 1000]]}}},
        ]:
            hint, audit = gate.select(seen, self.sources)
            self.assertIsNone(hint)
            self.assertIsNone(audit["id"])
        self.assertIsNone(gate.select(observation(), ["metrics"])[0])
        hint, audit = gate.select(observation(50, 100), ["traces"])
        self.assertEqual(audit["status"], "eligible")
        self.assertNotIn("可选取证", hint)

    def test_candidate_uses_actual_record_and_never_recommends_repeat(self):
        seen = observation()
        original = deepcopy(seen)
        with patch.object(skills, "_load", wraps=skills._load) as loader:
            gate = skills.SkillGate("candidate")
            first, audit = gate.select(seen, self.sources)
            self.assertEqual(seen, original)
            second, _ = gate.select(dict(seen, logs={"data": {}}), self.sources)
        loader.assert_called_once()
        candidate = next(x for x in gate.index.rows if x["id"] == audit["id"])
        self.assertEqual(first["可选取证"], ["logs"])
        self.assertEqual(first["核验"], candidate["evidence"])
        self.assertEqual(second["反例"], candidate["counterexample"])
        self.assertEqual(second["退出"], candidate["exit"])
        self.assertNotIn("可选取证", second)
        self.assertNotIn("svc", str(first))
        self.assertEqual(audit["decision"], "rejected")

    def test_raw_maps_sources_but_omits_labels(self):
        hint, audit = skills.SkillGate("raw").select(observation(), self.sources)
        self.assertTrue(audit["id"].startswith("raw-"))
        self.assertEqual([r["source"] for r in hint["历史步骤"]], ["traces", "logs"])
        for forbidden in ("outcome", "trace_summary", "search_logs", "svc"):
            self.assertNotIn(forbidden, str(hint))

    def test_modified_measurements_and_unavailable_file_fail_closed(self):
        data = json.loads(skills.REPORT.read_text("utf8"))
        data["validation"][-1]["correct"] = 24
        data["decision"] = "admitted"
        for invalid in (json.dumps(data), "{", None):
            with patch.object(skills, "REPORT") as report:
                if invalid is None:
                    report.read_text.side_effect = FileNotFoundError()
                else:
                    report.read_text.return_value = invalid
                hint, audit = skills.SkillGate("candidate").select(observation(), self.sources)
                self.assertIsNone(hint)
                self.assertEqual(audit["status"], "unavailable")
