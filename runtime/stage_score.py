"""Offline, paired SDK grading. Only the scorer reads expected answers."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.aggregate import ratio
from eval.export import route_name
from eval.metrics import SPECS, extract, identity

STAGES = ("base", "sft-v9", "grpo-step15")
ROLES = ("diagnose", "repair")
COUNTERS = (
    "generations before_tokens input_tokens output_tokens compacted_turns "
    "requests malformed allowed denied tools rejected inspections skill_hits injections overflows"
).split()


def _action(raw):
    text = raw.strip()
    if text.startswith(chr(96) * 3):
        text = text.split("\n", 1)[-1].removesuffix(chr(96) * 3).strip()
    try:
        value = json.loads(text)
    except ValueError:
        return None
    name = value.get("tool") if isinstance(value, dict) else None
    return name if isinstance(name, str) and name else None


def _audit(events, report, role):
    """Pair model receipts, authorized dispatches and observations within one role."""
    logs = [e for e in events if e["role"] == role]
    counts = dict.fromkeys(COUNTERS, 0)
    if not logs:
        return counts, set(), False
    observed, approved, ids = set(), {}, set()
    session = pending = action = None
    complete = True
    finished = False
    for e in logs:
        event = e["event"]
        if event == "start":
            if session or not e["session_id"]:
                raise ValueError(f"{role} 会话缺失或重复")
            session = e["session_id"]
        elif event == "context":
            if pending or e["budget"] != 2048 or not e["enabled"]:
                raise ValueError(f"{role} 预算或输入记录不符")
            pending = e
            if set(e["sources"]) - observed:
                raise ValueError("引用了尚未成功查询的来源")
            s = e["skill"]
            if role == "diagnose":
                if s["mode"] != "auto" or (
                    s["injected"] and (s["decision"] != "admitted" or not s["id"])
                ):
                    raise ValueError("候选模式不匹配或未经准入")
                counts["skill_hits"] += bool(s["id"])
                counts["injections"] += int(s["injected"])
            elif s:
                raise ValueError("修复会话不应注入诊断建议")
            counts["before_tokens"] += e["before_tokens"]
            counts["compacted_turns"] += bool(e["compacted"])
        elif event == "generation":
            if not pending or not 0 < e["input_tokens"] == pending["input_tokens"] <= 2048:
                raise ValueError("模型输入与逐轮上下文不一致")
            pending = None
            action = _action(e["text"])
            counts["generations"] += 1
            counts["input_tokens"] += e["input_tokens"]
            counts["output_tokens"] += e["output_tokens"]
            counts["malformed"] += not action
            counts["requests"] += action not in (None, "final")
        elif event == "context_overflow":
            counts["overflows"] += 1
        elif event == "pre_tool_use":
            key = e["tool_use_id"]
            if not session or e["session_id"] != session or key in ids:
                raise ValueError("Hook 会话错位或调用编号重复")
            if action in (None, "final") or e["tool_name"] != "mcp__tracewise__" + action:
                raise ValueError("Hook 请求与本轮模型选择的工具不符")
            action = None
            ids.add(key)
            if e["decision"] == "allow":
                counts["allowed"] += 1
                approved[key] = e["tool_name"]
            elif e["decision"] == "deny":
                counts["denied"] += 1
            else:
                raise ValueError("未知的审批结果")
        elif event == "tool":
            grant = approved.pop(e["tool_use_id"], None)
            if not session or e["session_id"] != session or grant != "mcp__tracewise__" + e["tool"]:
                raise ValueError("工具缺少与会话匹配的单次授权")
            counts["tools"] += 1
            if isinstance(e["result"], dict) and "rejected" in e["result"]:
                counts["rejected"] += 1
            elif role == "diagnose" and e["tool"] == "inspect":
                observed.add(e["args"]["source"])
                counts["inspections"] += 1
        elif event == "dispatch_blocked":
            complete = False
        elif event == "sdk_result":
            finished = True
            complete &= not e.get("degraded")
    if pending or len(ids) > counts["requests"]:
        raise ValueError(f"{role} 生成或工具请求与日志不匹配")
    h = report["hooks"][role]
    expected = (len(ids), counts["allowed"], counts["denied"], counts["tools"])
    if tuple(h[k] for k in ("requested", "allow", "deny", "dispatched")) != expected:
        raise ValueError(f"{role} 工具次数与 Hook 回执不符")
    ok = bool(
        session and finished and complete and not approved and h["complete"] and not h["blocked"]
    )
    return counts, observed, ok


def _route(raw):
    if raw == "auto_remediated_and_code_fix_pr":
        return "hybrid"
    if raw == "auto_remediated":
        return "recovered"
    return route_name(raw)


def _structured(events, role):
    results = [
        e.get("structured") for e in events if e["event"] == "sdk_result" and e["role"] == role
    ]
    if len(results) != 1 or not isinstance(results[0], dict):
        raise ValueError(f"{role} 缺少唯一的结构化 SDK 回执")
    return results[0]


def _repair_check(r, events):
    if not r["verified"]:
        return False
    check = r["check"] or {}
    result = _structured(events, "repair")
    tests = [e["result"] for e in events if e["event"] == "tool" and e["tool"] == "test"]
    ok = (
        r["route"] == "local_fix_verified"
        and r["fix"]["verified"]
        and result.get("verified") is True
        and check.get("verified")
        and check["changed_files"] == r["fix"]["changed_files"] == result.get("changed_files")
        and not check.get("new_failures")
        and tests
        and tests[-1] == check
    )
    if r["scenario"] == "s4":
        fixed = r.get("fixed") or {}
        ok = (
            ok
            and fixed.get("verified")
            and not fixed["oom_events"]
            and (
                fixed["after"]["requests"] >= fixed["target_requests"]
                and fixed["after"]["restart_count"] == 0
            )
        )
    return bool(ok)


def _public(value):
    """Export only short identifiers, never free-form text or CSV formulae."""
    if value is None:
        return None
    return value if re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,79}", value) else "other"


def ticket(folder, stage, scenario, trial, records):
    """Read one immutable run. The duplicate links to S2 trial 1 of the same stage."""
    folder = Path(folder)
    raw, log = [(folder / f).read_bytes() for f in ("report.json", "events.jsonl")]
    r = json.loads(raw)
    events = [json.loads(line) for line in log.splitlines() if line.strip()]
    spec = SPECS[scenario]
    dupe = "prior" in spec
    if (
        (r["model"]["ready"], r["scenario"], r["trial"]) != (stage, scenario, trial)
        or not re.fullmatch("[0-9a-f]{64}", r["input_sha256"])
        or r.get("notifications_sent")
        or (r.get("feishu") or {}).get("sent")
        or r.get("memory", {}).get("mode", "off" if dupe else None) != "off"
    ):
        raise ValueError(f"{folder}: 工单、阶段或隔离条件不符")
    meta = r["meta"]
    if not meta.get("fingerprint"):
        raise ValueError("缺少本单指纹")
    if dupe and (
        r.get("diagnosis")
        or r.get("fix")
        or r.get("verified")
        or r.get("hooks")
        or r.get("duplicate_of") != "s2-1"
        or any(e["role"] in ROLES for e in events)
    ):
        raise ValueError("去重工单意外执行了模型或工具")
    roles, observed = {}, set()
    prompt_sha256 = None
    execution = bool(r["cleanup"] and not meta.get("degraded"))
    for role in ROLES:
        if any(e["role"] == role for e in events):
            counts, sources, ok = _audit(events, r, role)
            roles[role] = counts
            observed.update(sources)
            execution &= ok
    counts = _totals(roles.values())
    context = r.get("context") or {}
    if not dupe:
        start = next(e for e in events if e["role"] == "diagnose" and e["event"] == "start")
        # Equal source records alone cannot rule out prompt or tool-list drift across stages.
        initial = json.dumps([start["prompt"], sorted(start["tools"])], sort_keys=True)
        prompt_sha256 = sha256(initial.encode()).hexdigest()
        skill = context["skill"]
        if (
            context["budget"] != 2048
            or not context["enabled"]
            or skill["mode"] != "auto"
            or skill["injected_turns"] != counts["injections"]
            or set(roles) != set(r["hooks"])
            or any(
                counts[k] != context[k]
                for k in (
                    "generations",
                    "input_tokens",
                    "before_tokens",
                    "compacted_turns",
                    "overflows",
                )
            )
        ):
            raise ValueError(f"{folder}: 逐轮日志与工单回执不一致")
        execution &= "diagnose" in roles and not counts["overflows"] and counts["generations"] > 0
    d, fix = r.get("diagnosis") or {}, r.get("fix") or {}
    refs = set(d.get("evidence", []))
    fallback = bool(meta.get("degraded") or any(s.startswith("degraded:") for s in refs))
    if fallback:
        d = {}  # Controller placeholders such as config and confidence=0 earn no model credit.
        execution = False
    elif not dupe:
        response = _structured(events, "diagnose")
        fields = ("suspect_service", "kind", "remediation_type", "confidence", "evidence")
        if any(response.get(k) != d[k] for k in fields) or response.get(
            "also_code_fix", False
        ) != d.get("also_code_fix", False):
            raise ValueError(f"{folder}: 工单诊断与 SDK 结构化结果不一致")
    route = _route(r["controller_route"])
    if scenario == "s4":
        crash = r["oom"]
        execution &= bool(
            crash["oom_events"]
            and crash["oom_killed"]
            and crash["exit_code"] == 137
            and any(e.get("containers_removed") for e in events if e["event"] == "cleanup")
        )
    if fix and (meta.get("fix_meta") or {}).get("degraded"):
        execution = False
    if spec.get("refuse") and route == "blocked":
        check = r["check"] or {}
        probe = check.get("exclude", {})
        execution &= (
            "repair" in roles
            and check.get("reason") == "not_reproduced"
            and probe == {"trials": 20, "violations": 0}
            and any(e.get("exclude") == probe for e in events if e["event"] == "reproduction")
        )
    verified = _repair_check(r, events)
    if bool(r["verified"]) != verified or bool(fix.get("verified")) != verified:
        raise ValueError(f"{folder}: 修复声明与独立验收不符")
    # An unverified hybrid fix can fall back to an otherwise acceptable ops route.
    # Preserve the route score but distinguish this from successful execution.
    if not spec.get("refuse") and (fix or "repair" in roles):
        execution &= verified
    decision = dict(
        variant="sdk",
        stage=stage,
        scenario=scenario,
        trial=trial,
        ticket=meta["fingerprint"],
        duplicate_of=1 if dupe else None,
        input_id=None if dupe else r["input_sha256"],
        service=d.get("suspect_service"),
        kind=d.get("kind"),
        plan=d.get("remediation_type"),
        confidence=d.get("confidence"),
        route=route,
        verified=verified if fix else None,
        files=fix.get("changed_files", []),
        tools=sorted(observed),
    )
    records[identity(decision)] = decision
    checks = extract(decision, records)["checks"]
    checks["protocol_ok"] = checks.pop("all_ok")
    checks["evidence_ok"] = None if dupe else len(refs) >= 2 and refs <= observed
    checks["execution_ok"] = execution
    failed = [k for k, v in checks.items() if v is False and k != "protocol_ok"]
    checks["all_ok"] = not failed
    wall = r["wall_seconds"]
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
        raise ValueError(f"{folder}: 无效工单耗时")
    return dict(
        stage=stage,
        scenario=scenario,
        trial=trial,
        model_run=not dupe,
        sdk=r["sdk"],
        input_sha256=r["input_sha256"],
        prompt_sha256=prompt_sha256,
        report_sha256=sha256(raw).hexdigest(),
        events_sha256=sha256(log).hexdigest(),
        wall_seconds=round(wall, 3),
        service=_public(decision["service"]),
        kind=_public(decision["kind"]),
        action=_public(decision["plan"]),
        confidence=decision["confidence"],
        route=route,
        hybrid_requested=bool(d.get("also_code_fix")),
        fallback=fallback,
        files=[_public(f) for f in decision["files"]],
        verified=decision["verified"],
        sources=sorted(_public(s) for s in observed),
        evidence=sorted(_public(s) for s in refs & observed),
        repair_session="repair" in roles,
        roles=roles,
        checks=checks,
        failed=failed,
        **counts,
    )


def _totals(entries):
    rows = list(entries)
    return {key: sum(row[key] for row in rows) for key in COUNTERS}


def _rate(n, total):
    return dict(passed=n, total=total, rate=round(n / total, 4) if total else None)


def aggregate(rows):
    actors = [r for r in rows if r["model_run"]]
    totals = _totals(actors)
    metrics = {k: ratio(r["checks"][k] for r in rows) for k in rows[0]["checks"]}
    metrics.update(
        model_all_ok=ratio(r["checks"]["all_ok"] for r in actors),
        target_repair_ok=ratio(
            r["checks"]["fix_verified_ok"] and r["checks"]["changed_files_ok"] for r in rows
        ),
        session_repair_ok=ratio(bool(r["verified"]) for r in rows if r["repair_session"]),
        session_target_ok=ratio(
            r["checks"]["fix_verified_ok"] and r["checks"]["changed_files_ok"]
            for r in rows
            if r["repair_session"]
        ),
        tool_valid=_rate(totals["tools"] - totals["rejected"], totals["requests"]),
        hook_allowed=_rate(totals["allowed"], totals["allowed"] + totals["denied"]),
        hook_denied=_rate(totals["denied"], totals["allowed"] + totals["denied"]),
    )
    return dict(
        trials=len(rows),
        model_cases=len(actors),
        distinct_inputs=len({r["input_sha256"] for r in actors}),
        mean_inspections=round(mean(r["inspections"] for r in actors), 4),
        mean_tools=round(mean(r["tools"] for r in actors), 4),
        mean_wall_seconds=round(mean(r["wall_seconds"] for r in actors), 3),
        metrics=metrics,
        roles={
            role: _totals(r["roles"][role] for r in actors if role in r["roles"]) for role in ROLES
        },
        **totals,
    )


def summarize(root):
    root = Path(root)
    stages, records, rows, pairs = {}, {}, [], {}
    for stage in STAGES:
        group = []
        for name, spec in SPECS.items():
            for trial in range(1, spec["runs"] + 1):
                folder = root / stage / f"{name}-{trial}"
                row = ticket(folder, stage, name, trial, records)
                pair = row["input_sha256"], row["prompt_sha256"], row["sdk"]
                if pairs.setdefault((name, trial), pair) != pair:
                    raise ValueError(
                        f"{name} 第 {trial} 单跨阶段输入、诊断提示、工具列表或 SDK 不一致"
                    )
                group.append(row)
        stages[stage] = aggregate(group)
        rows.extend(group)
    return dict(run=root.name, stages=stages, rows=rows)


def write(summary, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8"
    )
    with prefix.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as out:
        for n, row in enumerate(summary["rows"]):
            flat = {
                k: "|".join(v) if isinstance(v, list) else v
                for k, v in row.items()
                if k not in ("roles", "checks")
            }
            flat.update({k: int(v) if v is not None else None for k, v in row["checks"].items()})
            if n == 0:
                writer = csv.DictWriter(out, fieldnames=list(flat))
                writer.writeheader()
            writer.writerow(flat)


def display(summary):
    print(
        "9B SDK   服务    类别    路由    处置   严格通过   模型单通过    工具通过   输入/输出 token"
    )
    keys = (
        "service_ok",
        "kind_ok",
        "route_ok",
        "remediation_ok",
        "all_ok",
        "model_all_ok",
        "tool_valid",
    )
    for stage, stats in summary["stages"].items():
        m = stats["metrics"]
        fields = "  ".join(f"{m[k]['passed']}/{m[k]['total']}" for k in keys)
        print(f"{stage:<12} {fields}   {stats['input_tokens']}/{stats['output_tokens']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="已完成的三阶段 SDK 批次目录")
    parser.add_argument("--out", type=Path, help="输出前缀，默认批次内 summary")
    args = parser.parse_args()
    report = summarize(args.root)
    write(report, args.out or args.root / "summary")
    display(report)
