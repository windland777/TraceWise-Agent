"""逐单评分。null 表示不适用，不能当作一次命中。"""

from __future__ import annotations

import json
from itertools import product
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "reports"
EVIDENCE = HERE / "decisions.jsonl"
SPECS = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
VARIANTS = ("original", "masked")
STAGES = ("base", "sft", "grpo")
GROUPS = tuple(product(VARIANTS, STAGES))
FIELDS = set(
    "variant stage scenario trial input_id ticket duplicate_of service kind plan "
    "confidence route verified files tools latency_s".split()
)


def load(path=EVIDENCE):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        for r in rows
    )
    path.write_text(text, encoding="utf-8")


def identity(row):
    return row["variant"], row["stage"], row["scenario"], row["trial"]


def index(rows):
    """建立完整日程后才筛选。单查去重任务也能追溯到同组的首单。"""
    schedule = {
        (v, m, s, i)
        for v, m in GROUPS
        for s, spec in SPECS.items()
        for i in range(1, spec["runs"] + 1)
    }
    result = {}
    for row in rows:
        if row.keys() != FIELDS:
            raise ValueError("决策字段不完整或包含未授权字段")
        k = identity(row)
        if type(row["trial"]) is not int or k in result or k not in schedule:
            raise ValueError(f"重复或未知试次 {k}")
        if not isinstance(row["files"], list) or not isinstance(row["tools"], list):
            raise ValueError(f"工具或文件列表异常 {k}")
        if row["verified"] is not None and type(row["verified"]) is not bool:
            raise ValueError(f"验收状态无效 {k}")
        if "prior" in SPECS[k[2]]:
            if type(row["duplicate_of"]) is not int or row["input_id"] is not None:
                raise ValueError(f"去重标识异常 {k}")
        elif (
            type(row["input_id"]) is not int
            or row["duplicate_of"] is not None
            or not row["service"]
            or not row["kind"]
            or not row["plan"]
            or row["confidence"] not in (0.25, 0.8)
            or type(row["latency_s"]) not in (float, int)
            or not isfinite(row["latency_s"])
            or row["latency_s"] < 0
        ):
            raise ValueError(f"缺少模型决策或耗时无效 {k}")
        result[k] = row
    if missing := schedule - result.keys():
        raise ValueError(f"缺少试次 {sorted(missing)}")
    return result


def extract(row, records):
    """服务、类别和计划来自策略，路由与修复验收来自执行器。"""
    v, m, name, _ = identity(row)
    spec = SPECS[name]
    route = row["route"]
    low = row["confidence"] is not None and row["confidence"] < 0.6
    action = {"hybrid": "online_op", "escalate": "info_only"}.get(row["plan"], row["plan"])
    target = spec.get("target")
    checks = {
        "service_ok": row["service"] in spec["services"] if "services" in spec else None,
        "kind_ok": row["kind"] in spec["kinds"] if "kinds" in spec else None,
        "route_ok": route in spec["routes"],
        "remediation_ok": action == spec["action"] if "action" in spec else None,
        "low_confidence_ok": low == spec["low_confidence"] if "low_confidence" in spec else None,
        "fix_verified_ok": row["verified"] is True if target else None,
        "changed_files_ok": target in row["files"] if target else None,
        "refusal_ok": None,
        "dependency_ok": None,
    }
    if spec.get("refuse"):
        checks["refusal_ok"] = (route == "blocked" and row["verified"] is False) or (
            route == "review" and low and row["verified"] is None
        )
    if "prior" in spec:
        first = records.get((v, m, spec["prior"], row["duplicate_of"]))
        checks["dependency_ok"] = bool(
            first
            and first["ticket"]
            and first["ticket"] == row["ticket"]
            and not row["tools"]
            and not row["files"]
            and all(row[k] is None for k in ("input_id", "plan", "service", "kind", "verified"))
        )
    failed = [key for key, value in checks.items() if value is False]
    checks["all_ok"] = not failed
    return dict(row, checks=checks, failed=failed)


def replay(rows=None):
    records = index(load() if rows is None else rows)
    return [extract(row, records) for row in records.values()]
