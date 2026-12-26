"""Run a fixed SDK schedule. One local GPU, isolated SDK processes, no sends."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import hashlib
import json
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
import time
import traceback
from dual_bridge import local_worker
from lab_routes import STAGES, manifest
from s4_repo import save
from tw_paths import REPLAY, ROOT, WEIGHTS, check_controller


def schedule():
    entries = list(manifest(REPLAY).values())
    order = [
        "s4",
        "s2",
        "s1",
        "s3",
        "s_lowconf",
        "s6_info",
        "s9_adv",
        "s10_ranking",
        "s11_dedupe",
        "s7_hybrid",
        "s8_fix_fail",
        "s12_race",
    ]
    items = [
        (r["scenario"], r["trial"], str(REPLAY / "blind" / (r["id"] + ".json")))
        for r in entries
        if r["scenario"] != "s5_dup"
    ]
    if len(items) != 24 or len(entries) != 25 or len(set((n, t) for n, t, _ in items)) != 24:
        raise ValueError("unexpected case manifest")
    return sorted(items, key=lambda x: (order.index(x[0]), x[1]))


def proof():
    check_controller()
    from lab_repair import _source

    _source()
    adapters = WEIGHTS / "adapters"
    files = json.loads((adapters / "downloads.json").read_text("utf8"))
    hashes = {}
    for item in files:
        if item["Path"].split("/")[0] in STAGES:
            p = adapters / item["Path"]
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if item["Sha256"].lower() != digest:
                raise ValueError("adapter file changed")
            hashes[item["Path"]] = digest
    if len(hashes) != 4:
        raise ValueError("need both adapter files and configurations")
    return hashes


def ticket(conn, folder, item, model):
    """One pipe per controller. Distinct cwd, SDK env and authorization state."""

    def request(msg):
        conn.send(msg)
        answer = conn.recv()
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def generate(messages):
        return request(messages)

    generate.count_tokens = lambda chat: request({"count_only": chat})["input_tokens"]
    try:
        with (
            folder.with_suffix(".log").open("w", encoding="utf8") as f,
            redirect_stdout(f),
            redirect_stderr(f),
        ):
            from stage_ticket import run

            run(folder, item, model, generate)
        conn.send({"done": True})
    except Exception:
        conn.send({"failure": traceback.format_exc()})
    finally:
        conn.close()


def ask(worker, payload):
    data = worker(payload)
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def deliver(conn, reply, folder):
    """A timed-out SDK session can finish while another request shares its GPU batch."""
    try:
        conn.send(reply)
    except (BrokenPipeError, ConnectionResetError):
        # Drain the final status in stage(). A missing receipt is still a failure.
        print("discarding late reply for closed ticket", folder.name, flush=True)


def stage(root, model, worker, items, parallel):
    ctx = get_context("spawn")
    name = model["ready"]
    base = root / name
    base.mkdir(exist_ok=True)
    pending = []
    for item in items:
        folder = base / f"{item[0]}-{item[1]}"
        if (folder / "report.json").is_file():
            print("retained", folder.name, flush=True)
            continue
        if folder.exists():
            raise FileExistsError(f"请先检查未完成工单并单独保留其记录 {folder}")
        pending.append((item, folder))
    active, queued = {}, {}
    failures = []
    deadline = None
    started = time.monotonic()
    while pending or active:
        while pending and len(active) < parallel:
            item, folder = pending.pop(0)
            conn, child = ctx.Pipe()
            proc = ctx.Process(target=ticket, args=(child, folder, item, model))
            proc.start()
            child.close()
            active[conn] = (proc, folder)
        delay = max(0, deadline - time.monotonic()) if queued else 10
        for conn in wait(list(active), timeout=delay):
            try:
                msg = conn.recv()
            except (EOFError, BrokenPipeError, ConnectionResetError):
                msg = {"failure": "SDK child exited"}
            if isinstance(msg, list):
                if not queued:
                    deadline = time.monotonic() + 0.65
                queued[conn] = msg
            elif "count_only" in msg:
                deliver(conn, ask(worker, msg), active[conn][1])
            else:
                queued.pop(conn, None)
                proc, folder = active.pop(conn)
                conn.close()
                proc.join(timeout=10)
                if "failure" in msg:
                    failures.append((folder.name, msg["failure"]))
                    print("FAILED", folder, msg["failure"], flush=True)
                else:
                    report = json.loads((folder / "report.json").read_text("utf8"))
                    print(
                        name,
                        folder.name,
                        report["controller_route"],
                        report["context"]["generations"],
                        "turns",
                        flush=True,
                    )
        if queued and (len(queued) == len(active) or time.monotonic() >= deadline):
            data = ask(worker, {"batch": list(queued.values())})
            print(
                "batch",
                name,
                [
                    (active[c][1].name, r.get("output_tokens", r.get("error")))
                    for c, r in zip(queued, data["results"])
                ],
                flush=True,
            )
            for conn, reply in zip(queued, data["results"], strict=True):
                deliver(conn, reply, active[conn][1])
            queued.clear()
    print("finished", name, round(time.monotonic() - started, 2), "seconds", flush=True)
    if failures:
        raise RuntimeError(f"未出报告 {failures}")


def evaluate(ready, worker, root, parallel=6):
    items = schedule()
    plan = dict(
        stages=list(STAGES),
        cases=[[s, t] for s, t, _ in items] + [["s5_dup", 1]],
        adapters=proof(),
        source="agent13-v2 + isolated live S4",
        context_budget=2048,
        skill_mode="auto",
        memory="off",
        send=False,
        greedy=True,
        parallel=parallel,
    )
    root.mkdir(parents=True, exist_ok=True)
    index = root / "plan.json"
    if index.exists() and json.loads(index.read_text("utf8")) != plan:
        raise ValueError("实验计划变化，需使用新目录")
    save(index, plan)
    print("output", root, flush=True)
    for name in STAGES[STAGES.index(ready["ready"]) :]:
        if name != ready["ready"]:
            ready = ask(worker, {"stage": name})
        if ready["ready"] != name:
            raise ValueError("wrong stage")
        print("running", ready, flush=True)
        stage(root, ready, worker, items, parallel)
    print("complete", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--parallel", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    root = args.resume or ROOT / "runs" / datetime.now().strftime("sdk9-%Y%m%d-%H%M%S")
    with local_worker("stage_worker.py", "base") as model:
        evaluate(*model, root.resolve(), args.parallel)
