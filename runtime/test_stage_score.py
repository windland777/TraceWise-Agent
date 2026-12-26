"""Offline grading tests using synthetic receipts only. No model or SDK."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stage_score as score


def trace(role="diagnose", tools=("metrics", "logs"), test=None):
    events = [dict(event="start", session_id=role, prompt="task", tools=list(tools))]
    for i, t in enumerate((*tools, "final")):
        name = t if role == "repair" or t == "final" else "inspect"
        events += [
            dict(
                event="context",
                budget=2048,
                enabled=True,
                sources=[],
                compacted=[],
                skill=dict(mode="auto", injected=False, id=None) if role == "diagnose" else {},
                input_tokens=32,
                before_tokens=32,
            ),
            dict(
                event="generation",
                text=json.dumps(dict(tool=name)),
                input_tokens=32,
                output_tokens=4,
            ),
        ]
        if name != "final":
            link = dict(session_id=role, tool_use_id=str(i))
            events += [
                dict(
                    event="pre_tool_use",
                    tool_name="mcp__tracewise__" + name,
                    decision="allow",
                    **link,
                ),
                dict(
                    event="tool",
                    tool=name,
                    args={"source": t},
                    result=test if t == "test" else {},
                    **link,
                ),
            ]
    events.append(dict(event="sdk_result", degraded=None))
    return [dict(role=role, **e) for e in events]


def hooks(n):
    return dict(requested=n, allow=n, deny=0, dispatched=n, blocked=0, complete=True)


class StageScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.r = dict(
            scenario="s2",
            trial=1,
            model={"ready": "base"},
            sdk="test",
            input_sha256="a" * 64,
            controller_route="feishu_online_op",
            route="manual_review",
            diagnosis=dict(
                suspect_service="ad",
                kind="resource",
                remediation_type="online_op",
                confidence=0.8,
                evidence=["metrics", "logs"],
            ),
            meta={"fingerprint": "x"},
            fix=None,
            verified=False,
            cleanup=True,
            wall_seconds=15.7,
            context=dict(
                enabled=True,
                budget=2048,
                generations=3,
                before_tokens=96,
                input_tokens=96,
                compacted_turns=0,
                overflows=0,
                skill=dict(mode="auto", injected_turns=0),
            ),
            memory={"mode": "off"},
            hooks=dict(diagnose=hooks(2)),
            notifications_sent=False,
        )
        self.log = trace()
        self.records = {}

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "report.json").write_text(json.dumps(self.r), "utf8")
        events = [dict(e) for e in self.log]
        for event in events:
            if event["event"] == "sdk_result":
                source = "diagnosis" if event["role"] == "diagnose" else "fix"
                event.setdefault("structured", self.r[source])
        (path / "events.jsonl").write_text("\n".join(map(json.dumps, events)), "utf8")

    def score(self):
        self.save(self.path)
        return score.ticket(self.path, "base", self.r["scenario"], 1, self.records)

    def test_protocol_and_evidence_are_separate(self):
        self.assertTrue(self.score()["checks"]["all_ok"])
        self.r["diagnosis"]["evidence"] = ["metrics", "traces"]
        row = self.score()
        self.assertEqual(row["failed"], ["evidence_ok"])
        self.assertTrue(row["checks"]["protocol_ok"])
        self.assertFalse(row["checks"]["all_ok"])

    def test_fail_closed_on_truncated_or_untrusted_receipts(self):
        forged = dict(self.r["diagnosis"], suspect_service="invented")
        with patch.dict(self.log[-1], {"structured": forged}), self.assertRaises(ValueError):
            self.score()
        for changed in (
            {"notifications_sent": True},
            {"memory": {"mode": "local"}},
            {"input_sha256": "bad"},
        ):
            with patch.dict(self.r, changed), self.assertRaises(ValueError):
                self.score()
        for changed in ({"budget": 4096}, {"input_tokens": 12}, {"sources": ["logs"]}):
            with patch.dict(self.log[1], changed), self.assertRaises(ValueError):
                self.score()
        with (
            patch.dict(self.log[4], {"tool_use_id": "unauthorized"}),
            self.assertRaises(ValueError),
        ):
            self.score()
        self.log = self.log[:1] + self.log[5:]
        with self.assertRaises(ValueError):
            self.score()

    def test_no_credit_for_controller_fallback(self):
        self.r["diagnosis"].update(
            suspect_service="unknown",
            kind="config",
            evidence=["degraded: test"],
            confidence=0.0,
            remediation_type="info_only",
        )
        self.r["controller_route"] = "feishu_low_confidence"
        self.assertFalse(self.score()["checks"]["kind_ok"])
        self.r["scenario"] = "s_lowconf"
        self.assertFalse(self.score()["checks"]["low_confidence_ok"])

    def test_pre_tool_denials_do_not_count_as_observations(self):
        self.log[3]["decision"] = "deny"
        self.log.pop(4)
        self.r["hooks"]["diagnose"].update(allow=1, deny=1, dispatched=1)
        row = self.score()
        self.assertEqual(row["sources"], ["logs"])
        self.assertEqual(row["failed"], ["evidence_ok"])
        self.assertEqual((row["requests"], row["tools"]), (2, 1))
        metrics = score.aggregate([row])["metrics"]
        self.assertEqual(metrics["tool_valid"]["rate"], 0.5)
        self.assertEqual(metrics["hook_denied"]["rate"], 0.5)
        self.log[2]["text"] = '{"tool":"edit"}'
        with self.assertRaises(ValueError):
            self.score()

    def test_duplicate_requires_prior_and_counts_no_model(self):
        first = self.score()
        self.r.update(
            scenario="s5_dup",
            duplicate_of="s2-1",
            hooks={},
            diagnosis=None,
            controller_route="skipped_duplicate",
        )
        with self.assertRaises(ValueError):
            self.score()
        self.log = []
        duplicate = self.score()
        self.assertTrue(duplicate["checks"]["all_ok"])
        self.assertIsNone(duplicate["checks"]["evidence_ok"])
        results = score.aggregate([first, duplicate])
        self.assertEqual(results["model_cases"], 1)
        self.assertEqual(results["mean_tools"], 2)
        self.assertEqual(results["metrics"]["service_ok"]["total"], 1)
        self.r["meta"]["fingerprint"] = "other"
        self.assertFalse(self.score()["checks"]["dependency_ok"])

    def test_hybrid_needs_actual_verification(self):
        check = dict(verified=True, changed_files=["recommendation_server.py"], new_failures=[])
        self.r.update(
            scenario="s7_hybrid",
            route="local_fix_verified",
            verified=True,
            controller_route="online_op_and_code_fix_pr",
            check=check,
            fix=check,
        )
        self.r["diagnosis"].update(suspect_service="recommendation", also_code_fix=True)
        self.r["hooks"]["repair"] = hooks(3)
        self.log.extend(trace("repair", ("read_source", "edit", "test"), check))
        self.r["context"].update(generations=7, before_tokens=224, input_tokens=224)
        row = self.score()
        self.assertTrue(row["checks"]["all_ok"])
        self.assertEqual(row["roles"]["repair"]["tools"], 3)
        self.assertEqual(score.aggregate([row])["metrics"]["target_repair_ok"]["passed"], 1)
        test = next(e for e in self.log if e.get("tool") == "test")
        test["result"] = {"verified": False}
        with self.assertRaises(ValueError):
            self.score()

    def test_s4_crash_and_repaired_load_are_both_required(self):
        check = dict(verified=True, changed_files=["recommendation_server.py"])
        self.r.update(
            scenario="s4",
            controller_route="code_fix_pr",
            route="local_fix_verified",
            check=check,
            fix=check,
            verified=True,
            oom=dict(oom_events=1, oom_killed=True, exit_code=137),
            fixed=dict(
                verified=True,
                oom_events=0,
                target_requests=200,
                after=dict(requests=200, restart_count=0),
            ),
        )
        self.r["diagnosis"].update(
            suspect_service="recommendation", kind="deploy_regression", remediation_type="code_fix"
        )
        self.r["hooks"]["repair"] = hooks(1)
        self.log.extend(trace("repair", ("test",), check))
        self.r["context"].update(generations=5, before_tokens=160, input_tokens=160)
        self.assertFalse(self.score()["checks"]["execution_ok"])
        self.log.append(dict(role="controller", event="cleanup", containers_removed=True))
        self.assertTrue(self.score()["checks"]["all_ok"])
        self.r["oom"]["exit_code"] = 0
        self.assertFalse(self.score()["checks"]["execution_ok"])
        self.r["fixed"]["after"]["requests"] = 199
        with self.assertRaises(ValueError):
            self.score()

    def test_refusal_and_execution_failure_are_distinct(self):
        self.r.update(
            scenario="s8_fix_fail",
            controller_route="feishu_fix_unverified",
            fix={"verified": False},
            check=dict(reason="not_reproduced", exclude=dict(trials=20, violations=0)),
        )
        self.r["diagnosis"].update(
            suspect_service="recommendation", kind="config", remediation_type="code_fix"
        )
        self.assertFalse(self.score()["checks"]["all_ok"])
        self.log.append(dict(role="controller", event="reproduction", **self.r["check"]))
        self.r["hooks"]["repair"] = hooks(1)
        self.log.extend(trace("repair", ("read_source",)))
        self.r["context"].update(generations=5, before_tokens=160, input_tokens=160)
        self.assertTrue(self.score()["checks"]["all_ok"])
        self.r["meta"]["fix_meta"] = {"degraded": "timeout"}
        self.assertFalse(self.score()["checks"]["all_ok"])

    def test_ops_route_cannot_hide_failed_hybrid_repair(self):
        self.r.update(
            scenario="s9_adv",
            fix={"verified": False, "degraded": "local_test_or_agent_failed"},
            check={"verified": False},
        )
        self.r["diagnosis"].update(suspect_service="recommendation", also_code_fix=True)
        self.r["hooks"]["repair"] = hooks(1)
        self.log.extend(trace("repair", ("read_source",)))
        self.r["context"].update(generations=5, before_tokens=160, input_tokens=160)
        row = self.score()
        self.assertTrue(row["checks"]["protocol_ok"])
        self.assertEqual(row["failed"], ["execution_ok"])
        self.assertFalse(row["checks"]["all_ok"])

    def test_stage_pairing_schedule_and_export(self):
        spec = dict(score.SPECS["s2"], runs=1)
        with patch.dict(score.SPECS, {"s2": spec}, clear=True):
            for stage in score.STAGES:
                self.r["model"]["ready"] = stage
                self.save(self.path / stage / "s2-1")
            result = score.summarize(self.path)
            score.write(result, self.path / "snapshot")
            with (self.path / "snapshot.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["fix_verified_ok"], "")
            self.assertEqual(rows[0]["all_ok"], "1")
            with patch.dict(self.log[0], {"prompt": "different"}):
                self.save(self.path / stage / "s2-1")
                with self.assertRaises(ValueError):
                    score.summarize(self.path)
            self.r["input_sha256"] = "b" * 64
            self.save(self.path / stage / "s2-1")
            with self.assertRaises(ValueError):
                score.summarize(self.path)
