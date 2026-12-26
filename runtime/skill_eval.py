"""Paired SDK trials on recorded observations. Offline scoring never promotes a Skill."""

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODES = {"baseline": "off", "auto": "auto", "raw": "raw", "candidate": "candidate"}
CASES = ("s1", "s2", "s3", "s10_ranking", "s11_dedupe")
TOTALS = "pass_local tools input_tokens output_tokens before_tokens compacted_turns injected_turns"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")


def validate(cases, budget):
    if not cases or len(set(cases)) != len(cases) or not set(cases) <= set(CASES):
        raise ValueError("请选择不重复的受控工单")
    if type(budget) is not int or not 1 <= budget <= 4096:
        raise ValueError("context-budget 应为 1 到 4096")


def trial(path, group, case, budget, spec):
    r = json.loads((path / "report.json").read_text("utf8"))
    events = [json.loads(s) for s in (path / "events.jsonl").read_text("utf8").splitlines()]
    if (
        r["scenario"] != case
        or r["model"]["ready"] != "base"
        or r["notifications_sent"]
        or r["memory"]["mode"] != "off"
        or r["memory"]["requested"] != "off"
    ):
        raise ValueError(f"{path}: 非指定工单、模型或未隔离")
    contexts, generations, observed, calls = [], [], set(), 0
    overflow, proposal, denied = False, {}, 0
    for e in events:
        if e["event"] == "sdk_result" and e["role"] == "diagnose":
            proposal = e.get("structured") or {}
        elif e["event"] == "pre_tool_use" and e.get("decision") == "deny":
            denied += 1
        elif e["event"] == "context_overflow":
            overflow = True
        elif e["event"] == "tool":
            calls += 1
            if e["role"] == "diagnose" and e["tool"] == "inspect" and "rejected" not in e["result"]:
                observed.add(e["args"]["source"])
        elif e["event"] == "context":
            if len(contexts) != len(generations):
                raise ValueError(f"{path}: 缺少模型返回")
            skill = e.get("skill") or {}
            limit = 4096 if group == "baseline" else budget
            if e["budget"] != limit or e["enabled"] != (group != "baseline"):
                raise ValueError(f"{path}: 上下文预算与计划不符")
            if e["role"] == "diagnose":
                if skill["mode"] != MODES[group] or not set(e["sources"]) <= observed:
                    raise ValueError(f"{path}: 模式不符或引用了尚未检查的来源")
            if skill.get("injected") and (
                e["role"] != "diagnose"
                or not skill.get("id")
                or group == "baseline"
                or (group == "auto" and skill["decision"] != "admitted")
            ):
                raise ValueError(f"{path}: 非法注入")
            contexts.append(e)
        elif e["event"] == "generation":
            if len(contexts) != len(generations) + 1:
                raise ValueError(f"{path}: 生成与上下文记录未配对")
            ctx = contexts[-1]
            if ctx["role"] != e["role"] or ctx["input_tokens"] != e["input_tokens"]:
                raise ValueError(f"{path}: 角色或实际输入长度不匹配")
            if e["input_tokens"] > ctx["budget"]:
                raise ValueError(f"{path}: 超出上下文预算")
            generations.append(e)
    if len(contexts) != len(generations):
        raise ValueError(f"{path}: 缺少模型返回")
    skills = [c["skill"] for c in contexts if c["role"] == "diagnose"]
    inputs = sum(g["input_tokens"] for g in generations)
    before = sum(c["before_tokens"] for c in contexts)
    injected = sum(bool(s.get("injected")) for s in skills)
    receipt = r["context"]
    if (
        len(generations) != receipt["generations"]
        or inputs != receipt["input_tokens"]
        or before != receipt["before_tokens"]
        or injected != receipt["skill"]["injected_turns"]
        or receipt["skill"]["mode"] != MODES[group]
    ):
        raise ValueError(f"{path}: 生成事件与工单回执不一致")
    d = r.get("diagnosis") or {}
    # A controller fallback uses kind=config even for a missing diagnosis.
    # Never award classification credit for that placeholder.
    accepted = d.get("suspect_service") not in (None, "", "unknown")
    refs = set(d.get("evidence", []))
    target = spec.get("target")
    if target:
        verified = r["route"] == "local_fix_verified" and r["verified"]
        route = verified and target in (r.get("fix") or {}).get("changed_files", [])
    else:
        route = r["diagnosis_only"] and not r.get("fix") and r["route"] == "manual_review"
    hooks = r["hooks"]
    complete = "diagnose" in hooks and all(h["complete"] for h in hooks.values())
    clean = r["cleanup"] and not r["meta"]["degraded"]
    checks = dict(
        service=accepted and d.get("suspect_service") in spec["services"],
        kind=accepted and d.get("kind") in spec["kinds"],
        action=accepted and d.get("remediation_type") == spec["action"],
        evidence=len(refs) >= 2 and refs <= observed,
        local_route=bool(route),
        execution=bool(skills and not overflow and clean and complete),
    )
    failed = [name for name, ok in checks.items() if not ok]
    return dict(
        case=case,
        model_proposal={
            k: proposal.get(k) for k in ("suspect_service", "kind", "remediation_type", "evidence")
        },
        denied=denied,
        service=d.get("suspect_service"),
        kind=d.get("kind"),
        action=d.get("remediation_type"),
        sources=sorted(observed),
        evidence=sorted(refs),
        route=r["route"],
        checks=checks,
        failed=failed,
        pass_local=not failed,
        tools=calls,
        input_tokens=inputs,
        output_tokens=sum(g["output_tokens"] for g in generations),
        before_tokens=before,
        compacted_turns=sum(bool(c.get("compacted")) for c in contexts),
        overflow=overflow,
        ids=sorted({s["id"] for s in skills if s.get("id")}),
        injected_turns=injected,
        status=sorted({s["status"] for s in skills}),
    )


def summarize(folder):
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text("utf8"))
    cases, budget = plan["cases"], plan["context_budget"]
    validate(cases, budget)
    specs = json.loads((ROOT / "eval/expected.json").read_text("utf8"))
    result = dict(plan=plan, groups={})
    for group in MODES:
        rows = [trial(folder / group / c, group, c, budget, specs[c]) for c in cases]
        counts = {k: sum(r["checks"][k] for r in rows) for k in rows[0]["checks"]}
        stats = {k: sum(r[k] for r in rows) for k in TOTALS.split()}
        stats.update(
            n=len(rows),
            hits=sum(bool(r["ids"]) for r in rows),
            injected=sum(bool(r["injected_turns"]) for r in rows),
            passed=counts,
            rows=rows,
        )
        result["groups"][group] = stats
    save(folder / "summary.json", result)
    display(result)
    return result


def display(result):
    print("分组      工单 服务 类别 本地通过 工具次数 输入token 命中单 注入单 注入轮")
    for group, stats in result["groups"].items():
        counts = stats["passed"]
        print(
            f"{group:10} {stats['n']:2}   {counts['service']:2}   {counts['kind']:2}"
            f"     {stats['pass_local']:3}     {stats['tools']:4}    {stats['input_tokens']:6}"
            f"    {stats['hits']:3}    {stats['injected']:3}    {stats['injected_turns']:3}"
        )


def preflight(cases, budget):
    validate(cases, budget)
    import dual_agent as agent

    agent.check_controller()
    agent.lab_repair._source()
    for case in cases:
        agent.load_case(case)


def run(model, generate, cases, context_budget=1200, folder=None):
    """Use a fresh ticket and worktree per arm. Score only after all runs have ended."""
    preflight(cases, context_budget)
    from dual_agent import execute

    if model["ready"] != "base":
        raise ValueError("需要本机 base 模型")
    stamp = datetime.now().strftime("skill-eval-%Y%m%d-%H%M%S-%f")
    folder = Path(folder) if folder else ROOT / "runs" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "plan.json", dict(cases=cases, context_budget=context_budget))
    print(folder, flush=True)
    for case in cases:
        for group, mode in MODES.items():
            budget = 0 if group == "baseline" else context_budget
            args = case, folder / group / case, model, generate
            asyncio.run(execute(*args, context_budget=budget, skill_mode=mode))
    summarize(folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--case", choices=CASES, nargs="+")
    choices.add_argument("--summarize", type=Path)
    parser.add_argument("--context-budget", type=int, default=1200)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        preflight(args.case, args.context_budget)
        from dual_bridge import qwen

        with qwen("base") as worker:
            run(*worker, args.case, args.context_budget)
