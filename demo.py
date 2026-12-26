"""Follow one real incident from container samples to independent patch validation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROOF = ROOT / "reports/s4.json"


def incident():
    return json.loads(PROOF.read_text(encoding="utf8"))


def show():
    row = incident()
    start, end = row["leak"], row["fixed"]
    print("TraceWise  /  推荐服务内存告警  /  离线回放")
    print("01  先确认服务为何退出")
    print(
        f"    故障容器采样从 {start['samples'][0][1]} 升至 {max(p[1] for p in start['samples'])} MiB。"
        f"OOMKilled={start['oom_killed']}，退出码 {start['exit']}。"
    )
    print("02  谁决定查什么")
    for role, label in [("diagnose", "诊断"), ("repair", "修复")]:
        calls = [x["source"] or x["tool"] for x in row["tools"] if x["role"] == role]
        print(f"    {label}会话   " + " → ".join(calls))
    print(f"    诊断会话读取 {row['change'][:7]} 的代码差异。历史工单查询没有命中。")
    print(
        f"    Hook 在 events.jsonl 第 {'、'.join(map(str, row['denied']))} 行拒绝了两次编辑。第三次按当前文件内容完成修改。"
    )
    print("03  修改有没有解决问题")
    print(f"    5,000 次调用后的历史增量由 {start['history']:,} 条变为 {end['history']:,} 条。")
    print(
        f"    修复容器完成 {end['samples'][-1][2]:,} 次内部调用，采样峰值 {max(p[1] for p in end['samples'])} MiB，"
        f"观测到 {end['oom']} 次 OOM。"
    )
    print(
        f"    完整套件通过 {end['passed']}/{end['passed'] + end['failed']}，仍有 {end['failed']} 项既有失败。"
    )
    print("数字可从 reports/s4.json 复核。本次没有调用模型或启动容器。")


def show_run(path):
    """Inspect a local run without contacting the model or exposing transcripts."""
    events = [json.loads(line) for line in (path / "events.jsonl").read_text("utf8").splitlines()]
    print(f"TraceWise  /  本机运行记录  /  {path.name}")
    for i, item in enumerate(events, 1):
        title = f"{i:02d}  {item['role']:<10}"
        if item["event"] == "oom":
            print(title, f"采样峰值 {item['peak']} MiB，OOM 事件 {item['events']} 次")
        elif item["event"] == "context":
            skill = item["skill"]
            print(
                title,
                f"输入 {item['before_tokens']} → {item['input_tokens']} token",
                skill.get("id") or "",
                skill.get("status", "仅检查预算"),
            )
        elif item["event"] == "context_overflow":
            print(title, "上下文超出预算，阻止生成")
        elif item["event"] == "tool":
            print(title, "执行", item["tool"], item["args"].get("source", ""))
        elif item.get("decision") == "deny":
            print(title, "拒绝", item["reason"])
        elif item["event"] == "sdk_result":
            res = item.get("structured") or {}
            status = res.get("kind") or f"申报验收 {res.get('verified')}"
            print(title, item.get("degraded") or status)
    file = path / "report.json"
    if not file.exists():
        raise SystemExit("尚无正式报告，无法判定验收结果。")
    r = json.loads(file.read_text("utf8"))
    if "agent_restart" in r:
        print("模型主动重启回执", bool(r["agent_restart"]))
    if r.get("fixed"):
        fixed = r["fixed"]
        print("修复容器", fixed["after"]["requests"], "次内部调用，峰值", fixed["peak_mib"], "MiB")
    print("记忆写入", r["memory"].get("write", "无"))
    if r.get("trial") and r.get("controller_route"):
        from runtime.stage_score import _route

        print("控制器业务路由", _route(r["controller_route"]))
        if r.get("fix"):
            print("隔离修复验收", r["verified"])
        else:
            print("本单没有补丁验收。")
    elif r.get("diagnosis_only"):
        print("仅输出诊断和处置建议，本单未执行修复。路由", r["route"])
    else:
        print("修复验收", r["verified"], "  路由", r["route"])
    if r.get("scenario") == "s4":
        print("容器清理回执", events[-1].get("containers_removed", False))
    else:
        print("隔离工作区已清理", r.get("cleanup"))


def show_stages():
    data = json.loads((ROOT / "reports/sdk_stages.json").read_text("utf8"))
    print("TraceWise  /  Qwen3.5-9B 双 Agent  /  本机实测记录  /", data["run"])
    print("各组使用相同的告警与权限。S4 单独启动隔离容器，其他场景使用受控材料。")
    print("指标            " + "".join(f"{name:>18}" for name in data["stages"]))
    for key, label in [
        ("all_ok", "整单严格通过"),
        ("model_all_ok", "剔除去重工单"),
        ("service_ok", "根因服务定位"),
        ("kind_ok", "故障类型识别"),
        ("remediation_ok", "模型处置动作"),
        ("route_ok", "控制器的路由"),
        ("target_repair_ok", "指定修复验收"),
        ("evidence_ok", "证据引用合规"),
        ("tool_valid", "有效工具请求"),
    ]:
        values = []
        for stats in data["stages"].values():
            m = stats["metrics"][key]
            rate = f"{m['rate']:.2%}" if m["total"] else "N/A"
            values.append(f"{m['passed']}/{m['total']}  {rate}".rjust(18))
        print(label + "    " + "".join(values))
    print("每阶段有 24 张模型工单和 1 张去重工单。诊断兜底只可能获得系统分流分。")
    print("首轮保留超时。SFT 与 GRPO 的差异集中在 S9，单独运行时该题结果反转。")
    print("详见 docs/sdk-stages.md 和 reports/sdk_stages.csv，空白单元格表示不适用。")


def show_context():
    from runtime.skill_eval import display

    data = json.loads((ROOT / "reports/agent_context.json").read_text("utf8"))
    print("TraceWise  /  本地 9B 实验回放  /  录制观测  /", data["run"])
    display(data)
    print("baseline 原始输入，auto 压缩与自动准入，raw 历史轨迹，candidate 隔离试用候选")
    for row in data["groups"]["auto"]["rows"]:
        print(
            row["case"],
            row["service"],
            row["kind"],
            row["status"],
            "未通过项",
            row["failed"] or "无",
        )
    print("两单探索性对照。候选准入仍取决于独立验证集。")


def show_card(path, send):
    """Use saved evidence only. Never write to the original run."""
    from runtime.feishu_card import notify

    if path:
        report = json.loads((path / "report.json").read_text("utf8"))
    else:
        row = incident()
        leak, fixed = row["leak"], row["fixed"]
        ok = fixed["target_exit"] == 0 and fixed["oom"] == 0 and leak["target_exit"] != 0
        report = {
            "alert": {"alertname": "推荐服务内存告警"},
            "diagnosis": {
                "suspect_service": "recommendation",
                "summary": f"5,000 次调用后，历史记录增量从 {leak['history']:,} 降至 {fixed['history']:,} 条。",
                "evidence": [t["source"] for t in row["tools"] if t.get("source")],
            },
            "oom": {"peak_mib": max(s[1] for s in leak["samples"]), "oom_events": leak["oom"]},
            "fixed": {
                "verified": ok,
                "after": {"requests": fixed["samples"][-1][2]},
                "oom_events": fixed["oom"],
            },
            "verified": ok,
            "route": "local_fix_verified" if ok else "manual_review",
        }
    folder = ROOT / "runs" / "card-preview" / (path.name if path else "s4")
    result = notify(folder, report, send=send, replay=True)
    if result["status"] not in {"accepted", "preview_only"}:
        raise SystemExit(1)


def test_service():
    # Verify every service and test file before invoking pytest in the saved checkouts.
    data = incident()
    assets = Path(os.environ.get("TW_ASSETS", ROOT.parent / "aiops-rca-agent"))
    folder = assets / "runs" / "s4-live-20261223-224149-390796"
    if not folder.is_dir():
        raise SystemExit("本机需有 S4 实验目录。请设置 TW_ASSETS，或用 python demo.py 离线查看。")
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
    print("现场复测   /   pytest   /   仅运行两项推荐服务测试", flush=True)
    for key, name, label, expected in [
        ("leak", "deployed", "触发告警的服务", 1),
        ("fixed", "checkout", "应用补丁后的服务", 0),
    ]:
        run = folder / name
        hashes = json.loads((folder / f"{key}-build.json").read_text("utf8"))["files"]
        if hashes["recommendation_server.py"] != data[key]["source_sha256"]:
            raise ValueError("服务文件摘要与实测不一致")
        for filename, sha in hashes.items():
            if (
                Path(filename).name != filename
                or hashlib.sha256((run / filename).read_bytes()).hexdigest() != sha
            ):
                raise ValueError(f"构建文件不一致 {filename}")
        print(f"\n{label}", flush=True)
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--color=no",
            "-q",
            "--tb=short",
            "test_recommendation.py",
        ]
        p = subprocess.run(
            cmd, cwd=run, env=env, text=True, encoding="utf8", capture_output=True, timeout=60
        )
        print(p.stdout, p.stderr)
        ok = (
            ("test_memory_is_bounded" in p.stdout and "1 failed, 1 passed" in p.stdout)
            if expected
            else "2 passed" in p.stdout
        )
        if p.returncode != expected or not ok:
            raise SystemExit("结果与预期不符，请核对上方测试输出。")
    print("目标回归测试符合预期，内存增长检查由失败转为通过。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--test", action="store_true", help="本机重新执行目标回归测试")
    modes.add_argument("--run", type=Path, help="阅读指定工单的逐轮事件和最终验收结果")
    modes.add_argument("--context", action="store_true", help="回放本机 9B 上下文与 Skill 对照")
    modes.add_argument("--stages", action="store_true", help="查看 9B 双 Agent 三阶段实测")
    parser.add_argument("--card", action="store_true", help="生成飞书卡片预览，可配合 --run 选工单")
    parser.add_argument(
        "--send-feishu", action="store_true", help="将 --card 生成的回放卡片推送至飞书群"
    )
    args = parser.parse_args()
    if args.send_feishu and not args.card:
        parser.error("--send-feishu 需要指定 --card")
    if args.card and (args.test or args.context or args.stages):
        parser.error("--card 与 --test、--context 或 --stages 不能同时使用")
    if args.stages:
        show_stages()
    elif args.context:
        show_context()
    elif args.card:
        show_card(args.run, args.send_feishu)
    elif args.run:
        show_run(args.run)
    elif args.test:
        test_service()
    else:
        show()
