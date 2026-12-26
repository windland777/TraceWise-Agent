"""Test a fixed set of patch operations on disposable recommendation fixtures."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from tw_paths import ASSETS  # noqa: E402
from tw_paths import HERE as ROOT
from tw_paths import SERVICE as SOURCE

SOURCE_DIGEST = "6a726576fc09212d8dfbf89082f99fcf532352132d03ceb7929991099adece45"
TARGETS = {
    "bound_history": ("recommendation_server.py", "test_memory_is_bounded"),
    "rank_desc": ("ranking.py", "test_rank_by_score_orders_most_popular_first"),
    "dedupe": ("dedupe.py", "test_dedupe_removes_exact_duplicates"),
}


def _source() -> dict[str, str]:
    modules = {
        p.name: p.read_text(encoding="utf8")
        for p in sorted(SOURCE.glob("*.py"), key=lambda p: p.name)
        if p.is_file() and not p.is_symlink()
    }
    h = hashlib.sha256()
    for name, body in modules.items():
        h.update(name.encode() + b"\0" + body.encode() + b"\0")
    if h.hexdigest() != SOURCE_DIGEST:
        raise RuntimeError("TW_SERVICE source or tests do not match the expected digest")
    return modules


@contextmanager
def _worktree():
    files = _source()
    root = ROOT / "runs"
    root.mkdir(exist_ok=True)
    if root.resolve() != root:
        raise RuntimeError("Expected a local runs directory")
    with tempfile.TemporaryDirectory(dir=root, prefix="repair-temp-") as temp:
        tree = Path(temp)
        for name, text in files.items():
            (tree / name).write_text(text, encoding="utf8", newline="\n")
        yield tree, files


def _measure() -> dict:
    # Only imported in a short-lived subprocess after running the original test suite.
    import dedupe
    import ranking
    import recommendation_server as server
    import stats

    importlib.reload(server)
    start = server.seen_count()
    for i in range(5000):
        server.get_recommendations([f"PRODUCT-{i % 20}"])
    history = {"requests": 5000, "growth": server.seen_count() - start}
    excluded = ["PRODUCT-0", "PRODUCT-1"]
    violations = sum(
        bool(set(excluded) & set(server.get_recommendations(excluded, 5))) for _ in range(20)
    )
    scores = {"p1": 1, "p2": 9, "p3": 5}
    ordered = ranking.rank_by_score(list(scores.items()))
    candidates = ["PRODUCT-1", "PRODUCT-1", "product-1", "PRODUCT-2"]
    observed = []
    sys.setswitchinterval(1e-6)
    for trial in range(3):
        category = f"counter-probe-{trial}"

        def worker():
            for _ in range(200):
                stats.record_hit(category)

        workers = [threading.Thread(target=worker) for _ in range(50)]
        for thread in workers:
            thread.start()
        for thread in workers:
            thread.join()
        observed.append(stats.hit_count(category))

    return {
        "history": history,
        "ranking": {
            "scores": list(scores.values()),
            "ordered_scores": [scores[k] for k in ordered],
        },
        "dedupe": {"input": candidates, "output": dedupe.dedupe_ids(candidates)},
        "counter": {"expected": 10000, "observed": min(observed), "rounds": observed},
        "exclude": {"trials": 20, "violations": violations},
    }


def _worker():
    import pytest

    sys.path.insert(0, str(Path.cwd()))
    import stats

    # Exercise a legal interleaving even when a fast interpreter completes all 200
    # increments in one time slice. Apply the same schedule to both test runs.
    def yield_on_first_hit(frame, event, arg):
        if frame.f_code is not stats.record_hit.__code__:
            return None
        if event == "line":
            time.sleep(0.001)
        elif event == "return":
            sys.settrace(None)  # stop tracing only this worker thread
        return yield_on_first_hit

    if os.name != "nt":
        threading.settrace(yield_on_first_hit)
    failed, passed = [], []

    class Results:
        def pytest_runtest_logreport(self, report):
            if report.failed:
                failed.append(report.nodeid.split("::")[-1])
            elif report.when == "call" and report.passed:
                passed.append(report.nodeid.split("::")[-1])

    status = pytest.main(
        ["-p", "no:cacheprovider", "-q", "--tb=no", "--disable-warnings", "."],
        plugins=[Results()],
    )
    if status not in (0, 1) or len(set(failed + passed)) != 11:
        raise RuntimeError("Fixture suite did not run all eleven tests")
    result = dict(_measure(), failed_tests=sorted(failed), passed_tests=sorted(passed))
    if os.name != "nt":
        result["counter_schedule"] = "first_hit_line_yield_1ms"
    print(json.dumps(result))


def _check(tree: Path) -> dict:
    python = ASSETS / (
        ".repro/Scripts/python.exe" if os.name == "nt" else ".repro/aiops-linux/bin/python3"
    )
    if not python.is_file():
        python = Path(sys.executable)
    env = {
        k: os.environ[k]
        for k in ("SYSTEMROOT", "TEMP", "TMP", "PATH", "LANG", "WINDIR")
        if k in os.environ
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [
            str(python),
            "-I",
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            "--worker",
        ],
        env=env,
        cwd=tree,
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=45,
    )
    if proc.returncode:
        raise RuntimeError(f"Fixture runner failed ({proc.returncode}) {proc.stderr[-360:]}")
    return json.loads(proc.stdout.splitlines()[-1])


def _healthy(action: str, evidence: dict) -> bool:
    if action == "rank_desc":
        return evidence["ranking"]["ordered_scores"] == [9, 5, 1]
    if action == "dedupe":
        return evidence["dedupe"]["output"] == ["PRODUCT-1", "PRODUCT-2"]
    raise ValueError("Unknown service check")


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
