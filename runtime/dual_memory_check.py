"""Read back one dual run, match hook receipts, and probe BGE with a fixed alert."""

import argparse
import json
import re
from pathlib import Path

from dual_agent import load_case
from dual_bridge import PREFIX
from dual_memory import ARCHIVE, LOCAL, RETRIEVAL, TOOL, _read, open_bank
from lab_routes import load_controller


def verify(path, bank):
    report = json.loads(path.read_text("utf8"))
    events = [
        json.loads(line) for line in path.with_name("events.jsonl").read_text("utf8").splitlines()
    ]
    audit = report["memory"]
    if (
        audit["mode"] != bank.mode
        or audit["sources"] != bank.sources
        or audit["sink"] != bank.sink
        or audit["write"] != "read_back"
        or not re.fullmatch("[0-9a-f]{32}", audit["ticket_id"])
    ):
        raise ValueError("消息模式错误或没有成功写入的工单")
    stored = _read(bank.sink, f'id == "{audit["ticket_id"]}"', 1)
    if (
        len(stored) != 1
        or stored[0]["fingerprint"] != report["meta"]["fingerprint"]
        or stored[0]["summary"] != report["diagnosis"]["summary"][:320]
    ):
        raise ValueError("持久化工单与报告不一致")
    allowed = set()
    calls = []
    for e in events:
        if (
            e["event"] == "pre_tool_use"
            and e["tool_name"] == PREFIX + TOOL
            and e["decision"] == "allow"
        ):
            allowed.add((e["session_id"], e["tool_use_id"]))
        if e["event"] == "tool" and e["tool"] == TOOL:
            if e["role"] != "diagnose" or "historical_advice" not in e["result"]:
                raise ValueError("检索未完成")
            allowed.remove((e["session_id"], e["tool_use_id"]))
            calls.append(e["args"])
    if allowed or calls != [dict(query=e["query"], top_k=e["top_k"]) for e in audit["queries"]]:
        raise ValueError("检索与 Hook 日志不符")
    for q in audit["queries"]:
        if any(
            h["collection"] not in bank.sources or h["id"] == audit["ticket_id"] for h in q["hits"]
        ):
            raise ValueError("未隔离历史来源")
    result = dict(scenario=report["scenario"], write_id=stored[0]["id"], queries=audit["queries"])
    if bank.mode == "eval" and audit.get("retrieval") == RETRIEVAL:
        # Only the frozen collection is reproducible after subsequent incident writes.
        result["replayed_queries"] = 0
        for q in audit["queries"]:
            rows = bank.search(q["query"], q["top_k"], stored[0]["fingerprint"])
            if [r["id"] for r in rows] != [h["id"] for h in q["hits"]]:
                raise ValueError("冻结库复查与实际召回列表不符")
            result["replayed_queries"] += 1
    return result


def check(folder):
    direct = folder / "report.json"
    paths = [direct] if direct.is_file() else sorted(folder.glob("*/report.json"))
    if not paths:
        raise ValueError("缺少报告")
    mode = json.loads(paths[0].read_text("utf8"))["memory"]["mode"]
    with open_bank(mode) as bank:
        if bank is None:
            raise RuntimeError("需要可用的 BGE 和 Milvus")
        audits = [verify(p, bank) for p in paths]
        if mode == "eval" and (LOCAL in bank.sources or ARCHIVE in bank.sources):
            raise ValueError("评测时只允许读取开发库")
        # The alert title alone is a controlled retrieval probe. No policy is sampled here.
        alert, _ = load_case("s2")
        fp = load_controller()[1].alert_fingerprint(alert)
        query = alert["alertname"]
        probe = bank.search(query, 3, fp)
        result = dict(
            mode=mode,
            sources=bank.sources,
            sink=bank.sink,
            model_runs=audits,
            fixed_probe=dict(query=query, exclude_fingerprint=fp, hits=probe),
        )
        if mode == "local":
            # Only local mode can read prior interactive writes. Probe with another fingerprint.
            row = _read(LOCAL, f'id == "{audits[0]["write_id"]}"', 1)[0]
            other_fp = load_controller()[1].alert_fingerprint(dict(alertname="本地持久化复查"))
            repeat = bank.search(row["summary"], 3, other_fp)
            excluded = bank.search(row["summary"], 3, row["fingerprint"])
            result["read_after_restart"] = dict(
                target=row["id"],
                hits=[r["id"] for r in repeat],
                retrieved=any(r["id"] == row["id"] for r in repeat),
                original_fingerprint_excluded=all(
                    r["fingerprint"] != row["fingerprint"] for r in excluded
                ),
            )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = check(args.run)
    blob = json.dumps(result, indent=2, ensure_ascii=False)
    target = args.run / "memory-check.json"
    if not target.exists():
        target.write_text(blob, encoding="utf8")
    else:
        print("已保留首次核验文件，本次核验结果仅输出到终端")

    print(blob)
