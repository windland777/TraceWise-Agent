"""Recalculate context and Skill results from compact local measurements."""

import json
from pathlib import Path
from .skills import admission, build, Index

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def measure(rows):
    # One row per (case, prefix). Token counts were measured with the model chat template.
    return {name: tuple(map(sum, zip(*observations))) for name, observations in rows.items()}


def main():
    raw = json.loads((REPORTS / "context.json").read_text("utf8"))
    totals = measure(raw)
    print("上下文   /   固定开发轨迹   /   33 个案例 × 4 个前缀")
    for name, (tokens, kept, total) in totals.items():
        saving = 1 - tokens / totals["baseline"][0]
        print(f"  {name:>9}   {tokens:,} 输入 token   节省 {saving:.1%}   选定证据 {kept}/{total}")
    data = json.loads((REPORTS / "skills.json").read_text("utf8"))
    library = build(data["development"])
    if library["fingerprint"] != data["fingerprint"]:
        raise ValueError("候选库与实验记录不一致")
    print("\n经验检索   /   仅用开发记录编译候选，以下查询为单独的示例")
    obs = dict(action={"tool": "rank_anomalies"}, evidence=[{"indicator": "shop_diskio"}])
    hint = Index(library).retrieve("skill", obs)
    print("  shop_diskio  → ", hint["id"], " → ".join(s["tool"] for s in hint["steps"]))
    print("  失败反例", hint["counterexample"])
    print("\n验证集   /   根因服务排第一的工单数")
    for r in data["validation"]:
        print(
            f"  {r['mode']:>9}   {r['correct']}/{r['n']}   工具调用 {r['tools']}   命中经验 {r['hits']}"
        )
    decision = admission(data["validation"])
    if decision["status"] != data["decision"]:
        raise ValueError("准入结果不一致")
    print(
        "  候选准入",
        decision["status"],
        "未通过的条件",
        [k for k, v in decision["checks"].items() if not v],
    )


if __name__ == "__main__":
    main()
