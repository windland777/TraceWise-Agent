"""Restricted SDK repair surface for the public recommendation fixture at ae6d209."""

import ast
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import lab_repair

MODULE, TARGET = lab_repair.TARGETS["bound_history"]
NAME = "_seen_product_ids"
APPEND = "_seen_product_ids.extend(input_product_ids)"
IMPORTS = {"from collections import deque": "deque", "import collections": "collections.deque"}
EXTRAS = {".gitignore", "BUGS.md", "Dockerfile", "requirements.txt", "README.md"}


def _sections(text):
    """Only the import/history block and the lines around the analytics update may vary."""
    try:
        head, rest = text.split("from __future__ import annotations\n")
        declarations, middle = rest.split("# demo catalog:")
        middle, body = middle.split("    _request_count += 1\n")
        update, tail = body.split('    stats.record_hit("catalog")')
    except ValueError as exc:
        raise ValueError("Only edit the history declaration, imports and analytics update") from exc
    return (head, middle, tail), declarations, update


def _statements(block):
    return [ast.unparse(s) for s in ast.parse(block).body]


def _validate(original, text):
    """AST allowlist. The SDK supplies the actual replacement, including the numeric bound."""
    protected, imports, _ = _sections(original)
    parts, declarations, update = _sections(text)
    if protected != parts or len(text) > len(original) + 900:
        raise ValueError("Only history tracking may change")
    try:
        compile(text, MODULE, "exec")
        items = _statements(declarations)
        (fn,) = ast.parse("def update():\n" + update).body
        ops = [ast.unparse(s) for s in fn.body]
    except (ValueError, SyntaxError, RecursionError, AttributeError) as exc:
        raise ValueError("Expected valid Python in the permitted sections") from exc

    expected = _statements(imports)[:-1]
    allowed = []
    limit = None
    history = items.pop() if items else ""
    for stmt in items:
        if stmt in IMPORTS and not allowed:
            allowed.append(IMPORTS[stmt])
        elif limit is None and (
            m := re.fullmatch(r"(_?[A-Z][A-Z_0-9]*)(?:: int)? = ([1-9]\d{0,2})", stmt)
        ):
            limit = m[1]
        elif not expected or stmt != expected.pop(0):
            raise ValueError(
                "Preserve existing imports, only the standard collections module may be added"
            )
    if expected or not ops or ops[0] != APPEND:
        raise ValueError("Preserve all imports and the existing history extend call")
    match = re.fullmatch(
        rf"{NAME}(?:: ((?:collections\.)?deque|list)(?:\[str\])?)? = (.+)", history
    )
    if not match:
        raise ValueError("Expected a history declaration")
    annotation, expr = match.groups()
    cap = r"[1-9]\d{0,2}" + ("|" + limit if limit else "")
    if expr == "[]":
        # Permit importing the container first, in a separate SDK edit.
        if annotation not in (None, "list"):
            raise ValueError("History annotation must agree with the assigned type")
        if len(ops) > 1:
            trim = rf"del {NAME}\[:-(?:{cap})\]"
            guard = rf"if len\({NAME}\) > (?:{cap}):\n    "
            if len(ops) != 2 or not re.fullmatch(rf"(?:{guard})?{trim}", ops[1]):
                raise ValueError("Only a bounded eviction of old entries may follow extend")
    else:
        call = re.fullmatch(
            rf"((?:collections\.)?deque)(?:\[str\])?\((?:maxlen=|\[\], (?:maxlen=)?)(?:{cap})\)",
            expr,
        )
        if not call or call[1] not in allowed or len(ops) != 1:
            raise ValueError("Import the standard container and specify maxlen in 1..999")
        if annotation not in (None, call[1]):
            raise ValueError("Update the type annotation to match the container")
    # Keep unrelated source and imports byte-for-byte stable, including their comments.
    for line in imports.splitlines():
        if line.startswith(("import ", "from ")) and line not in declarations.splitlines():
            raise ValueError("Preserve the existing import lines")


PROBE = """
import json, sys, os, pytest
sys.path.insert(0, os.getcwd())
status = pytest.main(["test_recommendation.py", "-q", "-p", "no:cacheprovider", "--tb=short"])
if status not in (0, 1):
    raise SystemExit(int(status))
import importlib, recommendation_server as rs
importlib.reload(rs)
ids = [f"SKU-{i}" for i in range(5000)]
for item in ids:
    rs.get_recommendations([item])
capacity = rs.seen_count()
recent = 1 <= capacity < 1000 and list(rs._seen_product_ids) == ids[-capacity:]
for batch in ([], ["id-A", "id-A", "id-B"], [f"j-{i}" for i in range(1400)], ["tail"]):
    rs.get_recommendations(batch)
    ids.extend(batch)
    recent &= rs.seen_count() == capacity and list(rs._seen_product_ids) == ids[-capacity:]
print(json.dumps(dict(target_exit=int(status), history=dict(requests=5000, growth=capacity,
      capacity=getattr(rs._seen_product_ids, 'maxlen', None), recent_ok=recent))))
"""


def _evaluate(tree):
    python = lab_repair.ASSETS / ".repro/Scripts/python.exe"
    env = {
        k: os.environ[k]
        for k in ("SYSTEMROOT", "TEMP", "TMP", "PATH", "LANG", "WINDIR")
        if k in os.environ
    }
    proc = subprocess.run(
        [
            str(python) if python.is_file() else sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            PROBE,
        ],
        cwd=tree,
        env=dict(env, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
        capture_output=True,
        check=True,
        timeout=40,
        encoding="utf8",
    )
    *log, line = proc.stdout.splitlines()
    suite = lab_repair._check(tree)
    return dict(
        **json.loads(line),
        target_log="\n".join(log),
        failed_tests=suite["failed_tests"],
        passed_tests=suite["passed_tests"],
        sha256=hashlib.sha256((tree / MODULE).read_bytes()).hexdigest(),
    )


def _snapshot(tree):
    files = {}
    for path in tree.iterdir():
        if path.name == ".git":
            continue
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Unexpected entry in the checkout")
        files[path.name] = path.read_bytes()
    return files


class S4Bench:
    filename = MODULE
    target = TARGET

    def __init__(self, tree: Path, folder: Path):
        self.tree = Path(tree).resolve()
        self.folder = Path(folder).resolve()
        if self.folder.is_relative_to(self.tree):
            raise ValueError("Store evidence outside the checkout")
        self.files = _snapshot(self.tree)
        pinned = lab_repair._source()
        if self.files.keys() - EXTRAS != pinned.keys() or any(
            self.files[k].decode("utf8").replace("\r\n", "\n") != v for k, v in pinned.items()
        ):
            raise ValueError("Expected the pinned recommendation source and unmodified tests")
        self.original = self.text = pinned[MODULE]
        self.eol = "\r\n" if b"\r\n" in self.files[MODULE] else "\n"
        self._verified = False
        self.folder.mkdir(parents=True, exist_ok=True)
        self.before = self._measure("before")

    def _check_files(self):
        if _snapshot(self.tree) != self.files:
            raise ValueError("Checkout changed outside the repair tool")

    def _measure(self, stage):
        self._check_files()
        result = _evaluate(self.tree)
        self._check_files()
        (self.folder / f"pytest-{stage}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return result

    @property
    def verified(self):
        if self._verified:
            self._check_files()
        return self._verified

    def read_source(self):
        self._check_files()
        _, declarations, _ = _sections(self.text)
        return (
            "recommendation_server.py（节选）\n"
            + declarations.strip()
            + "\n\n"
            + self.text[
                self.text.index("def get_recommendations(") : self.text.index(
                    '    stats.record_hit("catalog")'
                )
            ]
            + "    # ... 其余推荐逻辑略\n\ndef seen_count() -> int:\n    return len(_seen_product_ids)\n"
            + "基线 5000 次请求后历史长度增长 "
            + str(self.before["history"]["growth"])
            + "。保留最近 1 到 999 个 ID，顺序及重复项不变。只允许修改历史声明、对应注释、"
            "在 extend 后原地限长或新增 collections 标准库导入。可一次替换多行，old 必须匹配原文。"
        )

    def preview_edit(self, old, new):
        self._check_files()
        if (
            not isinstance(old, str)
            or not isinstance(new, str)
            or not old.strip()
            or max(len(old), len(new)) > 1200
        ):
            raise ValueError("Expected a short exact replacement")
        if self.text.count(old) != 1:
            raise ValueError("Original text must match exactly once")
        updated = self.text.replace(old, new, 1)
        if updated == self.text:
            raise ValueError("No change")
        _validate(self.original, updated)
        return updated

    def edit(self, old, new):
        candidate = self.preview_edit(old, new)
        self._verified = False
        data = candidate.replace("\n", self.eol).encode("utf8")
        (self.tree / MODULE).write_bytes(data)
        self.files[MODULE] = data
        self.text = candidate
        return candidate

    def diff(self):
        self._check_files()
        return "".join(
            difflib.unified_diff(
                self.original.splitlines(keepends=True),
                self.text.splitlines(keepends=True),
                fromfile=f"a/{MODULE}",
                tofile=f"b/{MODULE}",
            )
        )

    def test(self):
        self._verified = False
        after = self._measure("after")
        baseline, failures = self.before["failed_tests"], after["failed_tests"]
        new = sorted(set(failures) - set(baseline))
        if (
            self.before["target_exit"] != 1
            or TARGET not in baseline
            or self.before["history"]["growth"] != 5000
        ):
            reason = "not_reproduced"
        elif not self.diff():
            reason = "unchanged"
        elif new:
            reason = "regression"
        elif after["target_exit"] or TARGET not in after["passed_tests"]:
            reason = "target_failed"
        elif not after["history"]["recent_ok"]:
            reason = "history_probe_failed"
        else:
            reason = "verified"
        self._verified = reason == "verified"
        return dict(
            verified=self._verified,
            changed_files=[MODULE] if self.diff() else [],
            reason=reason,
            target_test=TARGET,
            baseline_failed=baseline,
            after_failed=failures,
            new_failures=new,
            history=after["history"],
        )
