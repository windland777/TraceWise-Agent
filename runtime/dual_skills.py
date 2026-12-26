"""Read-only RCAEval skill gate for the diagnostic session's actual inspect results."""

import json
from pathlib import Path
import sys

from dual_observation import latency_trigger

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/skills.json"
# Pin the validation measurements too. The library fingerprint covers development only.
REPORT_DIGEST = "d9f333a84fd115b67b099727b18e35f265e4ad09e5d0184b718ba69e66f1e9d2"
MODES = ("off", "auto", "shadow", "candidate", "raw")
SOURCES = {"trace_summary": "traces", "search_logs": "logs"}


def _load():
    # CLI scripts run with runtime/ (not its parent) on the import path.
    sys.path.insert(0, str(ROOT))
    try:
        from insights.skills import Index, _digest, admission, build
    finally:
        sys.path.pop(0)

    report = json.loads(REPORT.read_text("utf8"))
    if _digest(report) != REPORT_DIGEST:
        raise ValueError("unrecognized skill evaluation")
    library = build(report["development"])
    result = admission(report["validation"])
    if library["fingerprint"] != report["fingerprint"] or result["status"] != report["decision"]:
        raise ValueError("inconsistent skill report")
    return Index(library), library["version"], result


def _hint(row, observed, sources):
    # Both development tools correspond to sources of the single "inspect" tool here.
    steps = [(SOURCES[s["tool"]], s) for s in row["steps"] if SOURCES[s["tool"]] in sources]
    hint = {"参考": "历史延迟排查，不能作为本单证据，勿重复查询"}
    if row["id"].startswith("raw-"):
        hint["历史步骤"] = [
            dict(source=source, support=s["support"], error=s["error"]) for source, s in steps
        ]
    else:
        # Keep the compiled evidence, counterexample and exit test verbatim.
        hint.update(核验=row["evidence"], 反例=row["counterexample"], 退出=row["exit"])
    pending = [name for name, _ in steps if name not in observed]
    if pending:
        hint["可选取证"] = pending
    return hint


class SkillGate:
    """Build once per ticket. Only an explicit experiment can see rejected advice."""

    def __init__(self, mode="auto"):
        if mode not in MODES:
            raise ValueError("unknown skill mode")
        self.mode = mode
        self.index = self.version = None
        self.decision = "off" if mode == "off" else "unavailable"
        self.checks = {}
        self.error = None
        if mode != "off":
            try:
                self.index, self.version, result = _load()
                self.decision, self.checks = result["status"], result["checks"]
            except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
                self.error = type(exc).__name__

    def select(self, observed, sources):
        audit = dict(
            mode=self.mode,
            decision=self.decision,
            version=self.version,
            id=None,
            checks=self.checks.copy(),
            status=self.decision,
        )
        if self.index is None:
            if self.error:
                audit["error"] = self.error
            return None, audit
        audit["status"] = "no_match"
        if "traces" not in sources or "traces" not in observed:
            return None, audit
        try:
            trigger = latency_trigger(observed["traces"])
            if not trigger:
                return None, audit
            audit["trigger"] = trigger
            # Index uses the metric suffix only. Keep the service out of the query.
            observation = dict(
                action={"tool": "rank_anomalies"}, evidence=[{"indicator": "obs_latency"}]
            )
            row = self.index.retrieve("raw" if self.mode == "raw" else "skill", observation)
            if not row:
                return None, audit
            audit["id"] = row["id"]
            if self.mode == "shadow":
                return None, dict(audit, status="shadow")
            if self.mode == "auto" and self.decision != "admitted":
                return None, dict(audit, status="rejected")
            return _hint(row, observed, sources), dict(audit, status="eligible")
        except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            return None, dict(audit, status="unavailable", error=type(exc).__name__)
