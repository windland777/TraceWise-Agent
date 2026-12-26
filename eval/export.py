"""从本机实验目录导出必要的观测字段，逐项核对离线判定。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import EVIDENCE, SPECS, identity, load, replay, save


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def route_name(raw):
    # 统一为业务去向，不导出渠道、工单号或外部操作细节。
    if raw.startswith("online_op_and_code_fix_"):
        return "hybrid"
    if raw.startswith("code_fix_"):
        return "repair"
    for suffix, category in [
        ("_online_op", "ops"),
        ("_low_confidence", "review"),
        ("_fix_unverified", "blocked"),
    ]:
        if raw.endswith(suffix):
            return category
    return {"info_only": "inform", "skipped_duplicate": "duplicate"}[raw]


def keyed(items):
    records = {r["id"]: r for r in items}
    if len(records) != len(items):
        raise ValueError("归档里存在重复编号")
    return records


def collect(root):
    rows, checks = [], {}
    for src in sorted(root.glob("agent13-*/scores/base.json")):
        folder = src.parents[1]
        variant = "masked" if folder.name.endswith("-masked") else "original"
        cases = keyed(read(folder / "manifest.json")["cases"])
        inputs, tickets = {}, {}
        for file in sorted((folder / "routes").glob("*.jsonl")):
            stage = file.stem.split("-")[0]
            models = keyed(load(folder / "models" / file.name))
            routes = keyed(load(file))
            scored = keyed(read(src.with_name(file.stem + ".json"))["rows"])
            if not cases.keys() == models.keys() == routes.keys() == scored.keys():
                raise ValueError(f"工单与预测缺失 {file.name}")
            for key, case in cases.items():
                p, r = models[key], routes[key]
                if r["error"] or any(r[k] != case[k] for k in ("scenario", "trial")):
                    raise ValueError(f"未完成或错位的决策 {key}")
                fp, fix = r["meta"]["fingerprint"], r["fix"] or {}
                if any(value for k, value in fix.items() if k.endswith("_url")):
                    raise ValueError("存在外部执行记录")
                service = kind = content = duplicate = plan = latency = confidence = None
                tools = []
                if r["duplicate_of"]:
                    first = cases[r["duplicate_of"]]
                    if first["scenario"] != SPECS[case["scenario"]].get("prior"):
                        raise ValueError("去重关联的告警类型不匹配")
                    duplicate = first["trial"]
                    if r["diagnosis"] or p.get("duplicate_of") != r["duplicate_of"]:
                        raise ValueError("去重流程有误")
                else:
                    # 只保留等价分组。整份输入完全一致时，分配同一个本地序号。
                    text = json.dumps(read(folder / "blind" / (key + ".json")), sort_keys=True)
                    content = inputs.setdefault(text, len(inputs) + 1)
                    fields = {s["field"]: s["action"] for s in p["steps"]}
                    service, kind, plan = fields["service"], fields["kind"], fields["plan"]
                    confidence = r["diagnosis"]["confidence"]
                    tools = [
                        s["action"]
                        for s in p["steps"]
                        if s["field"] == "tool" and s["action"] != "finish"
                    ]
                    if len(tools) != p["tool_calls"]:
                        raise ValueError("取证次数不匹配")
                    latency = round(
                        r["meta"]["latency_s"] + r["meta"].get("fix_meta", {}).get("latency_s", 0),
                        4,
                    )
                row = dict(
                    variant=variant,
                    stage=stage,
                    scenario=case["scenario"],
                    trial=case["trial"],
                    input_id=content,
                    ticket=tickets.setdefault(fp, len(tickets) + 1),
                    duplicate_of=duplicate,
                    service=service,
                    kind=kind,
                    plan=plan,
                    confidence=confidence,
                    route=route_name(r["route"]),
                    verified=fix.get("verified"),
                    files=fix.get("changed_files", []),
                    tools=tools,
                    latency_s=latency,
                )
                rows.append(row)
                checks[identity(row)] = scored[key]["strict"]
    for scored in replay(rows):
        if scored["checks"] != checks[identity(scored)]:
            raise ValueError(f"判定差异 {identity(scored)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--write", action="store_true", help="更新本地脱敏决策文件")
    args = parser.parse_args()
    rows = collect(args.runs)
    if args.write:
        save(EVIDENCE, rows)
    elif rows != load():
        raise ValueError("随库决策与本机导出不一致")
    print(f"{len(rows)} 条决策的全部检查项与评分记录一致。")


if __name__ == "__main__":
    main()
