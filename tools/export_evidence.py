"""Project measurements only. Read local records without exporting prompts or source files."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "reports"
S4 = "s4-live-20261223-224149-390796"


def read(path):
    return json.loads(path.read_text("utf8"))


def lines(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def export_s4(folder):
    r = read(folder / "report.json")
    e = lines(folder / "events.jsonl")
    require(len(e) == 38 and r["verified"] and e[37]["containers_removed"], "incomplete execution")
    require(e[1]["session_id"] != e[19]["session_id"], "shared session")
    require(
        [x["args"]["source"] for x in e if x.get("tool") == "inspect"]
        == ["metrics", "container", "deploy"],
        "trace mismatch",
    )
    permit = set()
    for row in e:
        pair = (row.get("session_id"), row.get("tool_use_id"))
        if row["event"] == "pre_tool_use" and row["decision"] == "allow":
            permit.add((pair, row["tool_name"]))
        if row["event"] == "tool":
            permit.remove((pair, "mcp__tracewise__" + row["tool"]))
    require(not permit, "permission mismatch")
    require(e[36]["write"] == "read_back" and e[36]["queries"][0]["hits"] == [], "memory mismatch")
    require(
        [i for i, x in enumerate(e, 1) if x.get("decision") == "deny"] == [25, 27],
        "unexpected hook",
    )
    require(
        "maxlen=1000" in json.loads(e[23]["text"])["new"] and "maxlen=999" in e[29]["args"]["new"],
        "wrong repair",
    )
    out = {
        "model": r["model"]["ready"],
        "sdk": r["sdk"],
        "event_count": len(e),
        "tools": [
            {"line": i, "role": x["role"], "tool": x["tool"], "source": x["args"].get("source")}
            for i, x in enumerate(e, 1)
            if x["event"] == "tool"
        ],
        "deploy": r["deployed"],
        "change": r["change_commit"],
        "denied": [25, 27],
        "written": next(i for i, event in enumerate(e, 1) if event.get("write") == "read_back"),
    }
    for k, inspect, folder_name, stage in [
        ("leak", "leak-inspect-oom", "deployed", "before"),
        ("fixed", "fixed-inspect", "checkout", "after"),
    ]:
        state = read(folder / (inspect + ".json"))
        build = read(folder / (k + "-build.json"))
        events = read(folder / (k + "-events.json"))
        tests = read(folder / f"pytest-{stage}.json")
        sha = hashlib.sha256(
            (folder / folder_name / "recommendation_server.py").read_bytes()
        ).hexdigest()
        require(sha == tests["sha256"] == build["source_sha256"], "source mismatch")
        require(build["limit_mib"] == 128 and build["load_rps"] == 16000, "stress mismatch")
        obs = [
            [x["at"], x["memory_mib"], x["requests"], x["seen_ids"]]
            for x in lines(folder / (k + "-samples.jsonl"))
            if x["running"] and x["healthy"] and x["started_at"] == state["StartedAt"]
        ]
        require(
            max(x[1] for x in obs) == r["oom" if k == "leak" else k]["peak_mib"], "peak mismatch"
        )
        out[k] = dict(
            start=state["StartedAt"],
            source_sha256=sha,
            samples=obs,
            oom=sum(item["action"] == "oom" for item in events),
            oom_killed=state["OOMKilled"],
            exit=state["ExitCode"] if not state["Running"] else None,
            history=tests["history"]["growth"],
            failed=len(tests["failed_tests"]),
            passed=len(tests["passed_tests"]),
            target_exit=tests["target_exit"],
        )
    require(r["check"]["new_failures"] == [] and not r["agent_restart"], "unexpected recovery")
    return out


def export_context(runs):
    context = runs / "tw-context-dev"
    receipts = read(context / "receipts.json")
    result = {}
    for arm, summary in read(context / "summary.json")["arms"].items():
        rows = [
            [v[arm][k] for k in ("tokens", "retained", "total")]
            for group in receipts.values()
            for v in group
        ]
        require(
            len(rows) == 132
            and list(map(sum, zip(*rows)))
            == [summary[k] for k in ("input_tokens", "retained", "total")],
            "prefix mismatch",
        )
        result[arm] = rows
    return result


def export_skills(runs):
    # Local compiler verifies development split IDs, windows, observations and labels.
    sys.path[:0] = [str(runs.parent), str(runs.parent.parent / "upstream/RCAEval")]
    from trace_skills import _examples, build

    d = runs / "tracewise-01"
    library = build()
    require(library == read(d / "library.json"), "candidate mismatch")
    examples = [{"example": record, "support": sorted(support)} for record, support in _examples()]
    val = read(d / "validation/summary.json")
    require(val["split"] == "validation" and not val["exploratory"], "invalid split")
    fields = "mode n correct top3 hits invalid tools retained total input injected".split()
    return dict(
        development=examples,
        fingerprint=library["fingerprint"],
        validation=[{f: entry[f] for f in fields} for entry in val["rows"]],
        decision=read(d / "decision.json")["status"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    src = args.runs.resolve()
    for name, export in [
        ("s4", lambda r: export_s4(r / S4)),
        ("context", export_context),
        ("skills", export_skills),
    ]:
        item = export(src)
        dest = OUT / (name + ".json")
        if args.write:
            OUT.mkdir(exist_ok=True)
            dest.write_text(
                json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf8"
            )
        require(read(dest) == item, f"{name} output mismatch")
        print("checked", name)
