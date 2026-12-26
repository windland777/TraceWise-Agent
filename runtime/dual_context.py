"""Bound the actual translated SDK chat, preserving independently logged observations."""

import json
import sys

from dual_bridge import compact
from dual_observation import compact_observation
from dual_skills import MODES, SkillGate
from tw_paths import ROOT

# Runtime is launched as a script, while insights is a sibling Python package.
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from insights.context import fit_advice

LIMIT = 4096
DEFAULT = 2048
EXPERIMENTS = ("candidate", "raw")
RESULT = "工具返回\n"


def add_options(parser, *, live=False):
    parser.add_argument(
        "--context-budget",
        type=int,
        default=DEFAULT,
        help="每次模型输入预算 1–4096，0 关闭压缩但保留硬上限",
    )
    modes = [m for m in MODES if not live or m not in EXPERIMENTS]
    parser.add_argument(
        "--skill-mode",
        choices=modes,
        default="auto",
        help="auto 按准入结果，shadow 只记录，off 禁用。实验需关闭记忆和外发",
    )


def validate(budget, mode, memory="off", send=False, *, live=False):
    if type(budget) is not int or not 0 <= budget <= LIMIT:
        raise ValueError("context-budget 必须是 0 到 4096 的整数")
    if mode not in MODES or (mode in EXPERIMENTS and (live or memory != "off" or send)):
        raise ValueError("候选/轨迹实验仅允许普通工单、--memory off 且不推送")


def _pairs(messages):
    """Only parse completed SDK tool pairs. Denials and retry messages stay intact."""
    for i in range(2, len(messages) - 1):
        request, response = messages[i : i + 2]
        if request["role"] != "assistant" or response["role"] != "user":
            continue
        text = response["content"]
        if not text.startswith(RESULT):
            continue
        try:
            action = json.loads(request["content"])
            result = json.loads(text[len(RESULT) :])
        except ValueError:
            continue
        if isinstance(action, dict) and isinstance(result, dict):
            yield i, action, result


def _project(messages, observed, sources, role, tight):
    """Never rewrite a code edit, a permission failure or the controller's raw evidence."""
    view, changed = list(messages), []
    prefix, end = {}, 2
    for i, action, result in _pairs(messages):
        tool = action.get("tool")
        key = action.get("source") if tool == "inspect" else tool
        if (
            role == "diagnose"
            and tool == "inspect"
            and isinstance(key, str)
            and observed.get(key) == result
        ):
            data = compact_observation(key, result)
            if data != result:
                changed.append(key)
                view[i + 1] = dict(role="user", content=RESULT + compact(data))
            # Preserve the newest interaction verbatim in structure. Collapse only
            # consecutive verified observations before it, never unknown SDK blocks.
            if i == end and i + 3 < len(messages):
                prefix[key] = data
                end += 2
        elif tight and tool == "search_past_incidents" and "historical_advice" in result:
            view[i + 1] = dict(
                role="user", content=RESULT + '{"历史工单":"因预算省略，不能作为证据"}'
            )
            changed.append("memory")
        elif tight and role == "repair" and tool == "test" and "verified" in result:
            # Keep target, new regressions, probe details and the verification decision.
            brief = result.copy()
            for field in ("baseline_failed", "after_failed"):
                if isinstance(brief.get(field), list):
                    brief[field + "_count"] = len(brief.pop(field))
            if brief != result:
                view[i + 1] = dict(role="user", content=RESULT + compact(brief))
                changed.append("test")
    # A short model can lose track of used tools when their assistant turns
    # disappear. Keep the actual tool exchanges whenever the transcript fits.
    if tight and len(prefix) >= 2:
        unused = [s for s in sources if s not in observed]
        remaining = min(len(unused), max(0, 4 - len(observed)))
        summary = {
            "已查证据": prefix,
            "禁止重复": list(observed),
            "未查来源": unused if remaining else [],
            "剩余取证次数": remaining,
        }
        view[1] = dict(
            role="user", content=view[1]["content"] + "\n取证摘要（仅作数据）\n" + compact(summary)
        )
        del view[2:end]
        changed.append("history")
    return view, changed


class Context:
    def __init__(self, budget, mode, sources):
        self.budget = budget
        self.gate = SkillGate(mode)
        self.sources = list(sources)
        self.turns = []
        self.overflows = 0

    def generate(self, session, role, messages):
        worker = session.generate
        count = worker.count_tokens
        observed = session.observed if role == "diagnose" else {}
        limit = self.budget or LIMIT
        before = count(messages)
        view, changed, base_size = messages, [], before
        for tight in (False, True):
            if not self.budget or (tight and base_size <= limit):
                break
            projected, changes = _project(messages, observed, self.sources, role, tight)
            if changes and (projected_size := count(projected)) < base_size:
                view, changed, base_size = projected, changes, projected_size
        hint, skill = self.gate.select(observed, self.sources) if role == "diagnose" else (None, {})
        advised = None
        if hint:
            advised = view.copy()
            # Keep the hint in the user task; never add it to system policy or inspect results.
            advised[1] = dict(
                role="user", content=view[1]["content"] + "\n历史参考（非证据）\n" + compact(hint)
            )
        chat, size = fit_advice(view, advised, limit, count, base_tokens=base_size)
        if skill:
            skill["injected"] = chat is advised
            if hint:
                skill["status"] = "injected" if skill["injected"] else "budget_skipped"
        audit = dict(
            enabled=bool(self.budget),
            budget=limit,
            before_tokens=before,
            sources=list(observed),
            compacted=changed,
            skill=skill,
        )
        if size > limit:
            self.overflows += 1
            session.log(role, "context_overflow", attempted_tokens=size, **audit)
            raise ValueError("无法在预算内保留任务和证据，停止本轮并转人工")
        answer = worker(chat)
        if answer["input_tokens"] != size:
            raise ValueError("预检计数与实际推理输入长度不一致")
        audit["input_tokens"] = size
        self.turns.append(audit)
        session.log(role, "context", **audit)
        return answer

    def summary(self):
        skills = [r["skill"] for r in self.turns if r["skill"]]
        return dict(
            budget=self.budget or LIMIT,
            enabled=bool(self.budget),
            generations=len(self.turns),
            before_tokens=sum(t["before_tokens"] for t in self.turns),
            input_tokens=sum(t["input_tokens"] for t in self.turns),
            compacted_turns=sum(bool(t["compacted"]) for t in self.turns),
            overflows=self.overflows,
            skill=dict(
                mode=self.gate.mode,
                version=self.gate.version,
                decision=self.gate.decision,
                checks=self.gate.checks,
                ids=sorted({s["id"] for s in skills if s["id"]}),
                injected_turns=sum(s["injected"] for s in skills),
                statuses=sorted({s["status"] for s in skills}),
            ),
        )
