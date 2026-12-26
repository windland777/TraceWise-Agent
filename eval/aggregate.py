"""按告警条件与阶段汇总离线工单，每个指标只统计适用的样本。"""

import argparse
import json
from pathlib import Path
from statistics import median

from .metrics import GROUPS, REPORTS, identity, load, replay

OUTPUT = REPORTS / "metrics.json"


def ratio(values):
    known = [v for v in values if v is not None]
    hits, count = sum(known), len(known)
    return dict(passed=hits, total=count, rate=round(hits / count, 4) if count else None)


def summarize(group):
    model = [r for r in group if r["input_id"] is not None]
    calls = sum(len(r["tools"]) for r in model)
    stats = {
        "trials": len(group),
        "scenarios": len({r["scenario"] for r in group}),
        "model_cases": len(model),
        "distinct_inputs": len({r["input_id"] for r in model}),
        "total_tool_calls": calls,
        "mean_tool_calls": round(calls / len(model), 4),
        "median_recorded_latency_s": round(median(r["latency_s"] for r in model), 4),
        "failures": {f"{r['scenario']}/{r['trial']}": r["failed"] for r in group if r["failed"]},
    }
    for name in group[0]["checks"]:
        stats[name] = ratio(r["checks"][name] for r in group)
    return stats


def aggregate(scored=None):
    # 验证逐行汇总输入。拒绝重复、缺失、未知试次和手动改分。
    baseline = replay()
    rows = baseline if scored is None else scored
    if sorted(rows, key=identity) != sorted(baseline, key=identity):
        raise ValueError("成绩单与归档决策不一致，请检查完整性或重跑 eval.multi_run")
    results = {}
    for v, m in GROUPS:
        group = [r for r in rows if (r["variant"], r["stage"]) == (v, m)]
        results.setdefault(v, {})[m] = summarize(sorted(group, key=identity))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="核对 eval.multi_run 生成的完整逐单文件")
    parser.add_argument(
        "--write", action="store_true", help="更新 reports/metrics.json，默认仅核对"
    )
    args = parser.parse_args()
    stats = aggregate(load(args.input) if args.input else None)
    if args.write:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif stats != json.loads(OUTPUT.read_text(encoding="utf-8")):
        raise ValueError("复算结果与 reports/metrics.json 不一致")
    print("离线评测  每组 25 次含 1 次控制器去重。调用均值按 24 次模型参与的工单计算。")
    print("告警     阶段    服务    类别    路由    整单    平均取证")
    for v, m in GROUPS:
        group = stats[v][m]
        parts = [group[k] for k in ("service_ok", "kind_ok", "route_ok", "all_ok")]
        scores = "  ".join(f"{s['passed']:>2}/{s['total']:<2}" for s in parts)
        print(f"{v:9}{m:7}{scores}   {group['mean_tool_calls']:.2f}")


if __name__ == "__main__":
    main()
