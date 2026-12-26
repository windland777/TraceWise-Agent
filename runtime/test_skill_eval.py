"""Synthetic receipts only. No model, SDK, network or stored measurements."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skill_eval import MODES, save, summarize, validate


class TrialAudit(unittest.TestCase):
    def setUp(self):
        silence = patch("builtins.print")
        silence.start()
        self.addCleanup(silence.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        save(self.root / "plan.json", dict(cases=["s2"], context_budget=900))
        for group, mode in MODES.items():
            folder = self.root / group / "s2"
            folder.mkdir(parents=True)
            save(
                folder / "report.json",
                dict(
                    scenario="s2",
                    model={"ready": "base"},
                    notifications_sent=False,
                    memory=dict(mode="off", requested="off"),
                    cleanup=True,
                    meta={"degraded": None},
                    diagnosis_only=True,
                    route="manual_review",
                    hooks=dict(diagnose={"complete": True}),
                    context=dict(
                        generations=1,
                        before_tokens=800,
                        input_tokens=620,
                        skill=dict(mode=mode, injected_turns=int(mode in {"candidate", "raw"})),
                    ),
                    diagnosis=dict(
                        suspect_service="ad",
                        kind="resource",
                        remediation_type="online_op",
                        evidence=["metrics", "traces"],
                    ),
                ),
            )
            logs = []
            for source in ("metrics", "traces"):
                logs.append(
                    dict(
                        event="tool",
                        role="diagnose",
                        tool="inspect",
                        args={"source": source},
                        result={},
                    )
                )
            hint = dict(
                mode=mode,
                status="injected" if mode in {"candidate", "raw"} else mode,
                decision="rejected",
                id="example" if mode != "off" else None,
                injected=mode in {"candidate", "raw"},
            )
            logs += [
                dict(
                    role="diagnose",
                    event="context",
                    enabled=mode != "off",
                    budget=4096 if mode == "off" else 900,
                    sources=["metrics", "traces"],
                    skill=hint,
                    before_tokens=800,
                    input_tokens=620,
                ),
                dict(role="diagnose", event="generation", input_tokens=620, output_tokens=14),
            ]
            self.write(folder, logs)

    def write(self, folder, logs):
        (folder / "events.jsonl").write_text("\n".join(map(json.dumps, logs)), "utf8")

    def test_only_count_actual_injections(self):
        g = summarize(self.root)["groups"]
        self.assertEqual(g["auto"]["pass_local"], 1)
        self.assertEqual(g["auto"]["hits"], 1)
        self.assertEqual(g["auto"]["injected"], 0)
        self.assertEqual(g["candidate"]["injected"], 1)
        self.assertEqual(g["candidate"]["tools"], 2)
        self.assertEqual(g["candidate"]["input_tokens"], 620)
        self.assertEqual(g["candidate"]["passed"]["local_route"], 1)

    def test_fail_closed(self):
        p = self.root / "auto" / "s2"
        raw = (p / "events.jsonl").read_text("utf8")
        for field in ("injected", "tokens", "missing", "pair", "unobserved", "budget"):
            logs = [json.loads(s) for s in raw.splitlines()]
            if field == "injected":
                logs[-2]["skill"]["injected"] = True
            if field == "tokens":
                logs[-1]["input_tokens"] += 1
            if field == "missing":
                logs.pop(-2)
            if field == "pair":
                del logs[-2:]
            if field == "unobserved":
                logs.pop(0)
            if field == "budget":
                logs[-2]["budget"] += 1
            self.write(p, logs)
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(self.root)
            self.assertFalse((self.root / "summary.json").exists())

    def test_overflow_not_a_success(self):
        p = self.root / "candidate" / "s2"
        logs = [json.loads(s) for s in (p / "events.jsonl").read_text("utf8").splitlines()]
        logs.append(dict(role="diagnose", event="context_overflow", budget=900))
        self.write(p, logs)
        g = summarize(self.root)["groups"]
        self.assertEqual(g["candidate"]["pass_local"], 0)
        self.assertEqual(g["candidate"]["rows"][0]["failed"], ["execution"])
        self.assertTrue(g["candidate"]["rows"][0]["overflow"])

    def test_bad_plan(self):
        for cases, budget in ((["s2"], 0), (["s2"], 4097), (["s2", "s2"], 900), (["s4"], 1200)):
            with self.assertRaises(ValueError):
                validate(cases, budget)

    def test_controller_fallback_cannot_score_kind(self):
        path = self.root / "auto" / "s2" / "report.json"
        report = json.loads(path.read_text("utf8"))
        report["diagnosis"].update(suspect_service="unknown", kind="config", evidence=[])
        save(path, report)
        row = summarize(self.root)["groups"]["auto"]["rows"][0]
        self.assertFalse(row["checks"]["kind"])
        self.assertFalse(row["pass_local"])
