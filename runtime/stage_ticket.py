"""One isolated SDK ticket. The scorer and its labels are never imported here."""

import asyncio
import hashlib
import json
import time
from pathlib import Path

import claude_agent_sdk as sdk

import dual_agent as agent
import lab_policy
import lab_repair
from dual_bridge import compact
from dual_context import Context, DEFAULT
from feishu_card import notify
from s4_repo import save

EXTRA = """
线上处置与代码修复同时必要时，可选 online_op 并另填 "also_code_fix":true。单一处置无需添加该字段。"""
ALERT_ONLY = {"s_lowconf", "s6_info"}
EXTENDED = {"s7_hybrid", "s8_fix_fail", "s9_adv", "s12_race"}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_case(path):
    data = json.loads(Path(path).read_text("utf8"))
    data["description"] = data["description"].split("，怀疑")[0]
    # No previous ticket, retrieved document or answer key in the evaluation context.
    data.pop("runbook", None)
    a = data["alert"]
    return {"alertname": a["summary"], "labels": {"severity": a["severity"]}}, data


class NoticeSession(agent.Session):
    """Two fields of the same alert. No operational telemetry is available."""

    def diagnosis_task(self):
        return compact(
            {
                "告警": self.alert["alertname"],
                "可用来源": {
                    "alert": "原始告警名称和严重性",
                    "details": "上报人补充描述。两者同属告警，缺少独立监控。",
                },
            }
        )

    def check_source(self, source):
        if source not in ("alert", "details") or source in self.observed:
            raise ValueError("来源不可用或已查询")

    def inspect(self, source):
        self.check_source(source)
        row = {
            "source": "alert",
            "data": self.alert if source == "alert" else self.inputs["description"],
        }
        self.observed[source] = row
        return row


def run(folder, key, model, generate):
    scenario, trial, file = key
    start = time.monotonic()
    if scenario == "s4":
        from s4_live import demo

        report = demo(model, generate, None, folder=folder)
        first = next(
            json.loads(s)
            for s in (folder / "events.jsonl").read_text("utf8").splitlines()
            if json.loads(s)["event"] == "start"
        )
        report.update(
            input_sha256=digest(first["prompt"]),
            trial=trial,
            wall_seconds=round(time.monotonic() - start, 3),
        )
        save(folder / "report.json", report)
        return

    folder.mkdir(parents=True, exist_ok=False)

    def log(role, event, **kwargs):
        with (folder / "events.jsonl").open("a", encoding="utf8") as out:
            print(compact(dict(role=role, event=event, **kwargs)), file=out)

    case = read_case(file)
    klass = NoticeSession if scenario in ALERT_ONLY else agent.Session
    opts = {}
    if scenario in EXTENDED:
        from stage_repair import ExtendedSession

        klass = ExtendedSession
        opts["folder"] = folder
    paired = scenario == "s2" and trial == 1
    with lab_repair._worktree() as (tree, files):
        session = klass(scenario, generate, log, tree, files, case=case, **opts)
        session.diagnosis_instructions = agent.DIAG + EXTRA
        sources = (
            ["alert", "details"]
            if scenario in ALERT_ONLY
            else [s for s in lab_policy.available(case[1]) if s != "runbook"]
        )
        session.context = Context(DEFAULT, "auto", sources)
        report = asyncio.run(session.run(redeliver=paired))
        if session.bench and session.bench.diff():
            (folder / "candidate.diff").write_text(session.bench.diff(), encoding="utf8")
    verified = bool((report.get("fix") or {}).get("verified"))
    report.update(
        scenario=scenario,
        trial=trial,
        model=model,
        sdk=sdk.__version__,
        input_sha256=digest(case),
        check=session.check,
        hooks=session.hook_audit,
        memory={"mode": "off", "requested": "off"},
        verified=verified,
        live_changes=False,
        diagnosis_only=report["route"] == "feishu_online_op",
        cleanup=not tree.exists() and lab_repair._source() == files,
        wall_seconds=round(time.monotonic() - start, 3),
    )
    report["route"] = "local_fix_verified" if verified else "manual_review"
    notify(folder, report)
    if paired:
        dup = session.duplicate
        dup.update(
            scenario="s5_dup",
            trial=1,
            model=model,
            sdk=sdk.__version__,
            controller_route=dup["route"],
            input_sha256=digest(session.alert),
            hooks={},
            verified=False,
            cleanup=True,
            notifications_sent=False,
            memory={"mode": "off"},
            duplicate_of="s2-1",
        )
        twin = folder.parent / "s5_dup-1"
        twin.mkdir()
        (twin / "events.jsonl").touch()
        save(twin / "report.json", dup)
    save(folder / "report.json", report)
