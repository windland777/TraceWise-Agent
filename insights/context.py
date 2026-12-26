"""TraceWise prompt views over the existing RCAEval observations. No labels or I/O."""

from itertools import zip_longest


_ROWS = {"rank_anomalies": "ranked", "search_logs": "groups", "trace_summary": "rows"}
_PER_TOOL = 4


def _signal(tool, row):
    """The original evidence weight takes priority, then magnitude within type."""
    if tool == "rank_anomalies":
        return row["score"]
    if tool == "search_logs":
        return row["after"] - row["before"]
    return row.get("change") or 0


def _compact(tool, row):
    if tool == "rank_anomalies":
        return {"name": row["name"], "score": row["score"]}
    if tool == "search_logs":
        return {
            "service": row["service"],
            "log": (row.get("pattern") or row.get("example") or "")[:96],
            "before": row["before"],
            "after": row["after"],
        }
    before, after = row.get("before") or {}, row.get("after") or {}
    return {
        "service": row["service"],
        "operation": row.get("operation", "")[:80],
        "change": row.get("change"),
        "p90_ms": [before.get("p90_ms"), after.get("p90_ms")],
        "errors": [before.get("errors"), after.get("errors")],
        "requests": [before.get("requests"), after.get("requests")],
    }


def _facts(history):
    """Pin one peak per service and tool. Retrieve exact rows, never trust hints."""
    leaders = {}
    for step, obs in enumerate(history, 1):
        if obs.cached:
            continue
        tool = obs.action.tool
        rows = obs.result.get(_ROWS[tool], [])
        for item in obs.evidence:
            # The source index is one-based in the full, immutable tool response.
            pos = rows.index(item.detail) + 1
            key = (item.weight, _signal(tool, item.detail))
            bucket = leaders.setdefault(tool, {})
            if item.service not in bucket or key > bucket[item.service][0]:
                bucket[item.service] = (key, step, tool, pos, item)
    # Interleave modalities, preventing a single noisy tool from filling the budget.
    groups = [
        sorted(b.values(), key=lambda r: r[0], reverse=True)[:_PER_TOOL] for b in leaders.values()
    ]
    return [row for group in zip_longest(*groups) for row in group if row]


def _first_rows(case, history, remaining):
    return {
        "services": case.candidate_services,
        "window": case.standard_window,
        "remaining": remaining,
        "history": [
            {
                "action": step.action.model_dump(exclude_defaults=True),
                "observation": {
                    k: v[:8] if isinstance(v, list) else v for k, v in step.result.items()
                },
            }
            for step in history
        ],
    }


def _check(step, obs):
    tool = obs.action.tool
    return {
        "step": step,
        "tool": tool,
        "scope": obs.action.service or "all",
        "status": obs.result.get("error") or ("cached" if obs.cached else "ok"),
        "signals": len(obs.evidence),
    }


def _audit(payload, facts, tokens, budget):
    kept, omitted = [], []
    for _, step, tool, pos, item in facts:
        ref = f"{step}:{tool}:{pos}"
        if budget is None:
            rows = payload["history"][step - 1]["observation"][_ROWS[tool]]
            present = pos <= len(rows) and rows[pos - 1] == item.detail
        else:
            present = payload["evidence"].get(ref) == _compact(tool, item.detail)
        (kept if present else omitted).append(ref)
    return dict(
        tokens=tokens,
        budget=budget,
        retained=len(kept),
        total=len(facts),
        injected="past_case_advice" in payload,
        kept=kept,
        omitted=omitted,
    )


def fit_advice(base, advised, budget, count, *, base_tokens=None):
    """Try a complete hint, never sacrifice live evidence to make it fit."""
    if advised is not None:
        size = count(advised)
        if size <= budget:
            return advised, size
    return base, count(base) if base_tokens is None else base_tokens


def pack(case, history, remaining, hint, budget, count):
    """Return model payload and receipt. count must include the full chat template.

    None selects the first eight rows per observation. With a cap, reserve current
    evidence before optional memory. Do not silently send a truncated JSON string.
    """
    facts = _facts(history)
    if budget is None:
        payload = _first_rows(case, history, remaining)
        return payload, _audit(payload, facts, count(payload), None)
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive prompt token budget")
    checks = [_check(i, obs) for i, obs in enumerate(history, 1)]
    signals = {f"{s}:{tool}:{p}": _compact(tool, item.detail) for _, s, tool, p, item in facts}
    # Pending candidates are distinct source leaders, not the rule's final ranking.
    pending = {}
    for _, _, tool, _, item in facts:
        pending.setdefault(tool, item.service)
    payload = {
        "task": "Identify one faulty service. Verify leads across sources.",
        "services": case.candidate_services,
        "window": case.standard_window,
        "remaining": remaining,
        "checked": checks,
        "evidence": signals,
        "pending": pending,
    }
    advised = dict(payload, past_case_advice=hint) if hint and history else None
    payload, tokens = fit_advice(payload, advised, budget, count)
    if tokens > budget:
        # Omit redundant leads before removing any source-backed evidence.
        del payload["pending"]
        payload["checked"] = checks[-1:]
        payload["earlier_steps"] = max(0, len(checks) - 1)
        tokens = count(payload)
    if tokens > budget:
        # At most 12 rows; binary search complete prefixes without assuming a
        # character-to-token ratio. Always check the actual accepted token count.
        rows = list(signals.items())
        low, high = int(bool(rows)), len(rows) - 1
        best = None
        while low <= high:
            mid = (low + high) // 2
            payload["evidence"] = dict(rows[:mid])
            trial = count(payload)
            if trial <= budget:
                best = (payload["evidence"], trial)
                low = mid + 1
            else:
                high = mid - 1
        if best is None:
            raise ValueError("Token budget cannot fit task and minimum evidence")
        payload["evidence"], tokens = best
    return payload, _audit(payload, facts, tokens, budget)
