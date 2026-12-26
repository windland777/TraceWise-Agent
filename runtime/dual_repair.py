"""Repair a ranking or deduplication function inside a disposable fixture copy."""

import ast
import difflib
from pathlib import Path

import lab_repair

MODULE, TARGET = lab_repair.TARGETS["rank_desc"]
DEDUPE, DEDUPE_TEST = lab_repair.TARGETS["dedupe"]


def _valid_key(node):
    """Allow a score projection, including negated scores. No calls or captures."""
    if not isinstance(node, ast.Lambda):
        return False
    args = node.args
    if (
        len(args.args) != 1
        or args.defaults
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
    ):
        return False
    body = node.body
    if isinstance(body, ast.UnaryOp) and isinstance(body.op, ast.USub):
        body = body.operand
    return (
        isinstance(body, ast.Subscript)
        and isinstance(body.value, ast.Name)
        and body.value.id == args.args[0].arg
        and isinstance(body.slice, ast.Constant)
        and type(body.slice.value) is int
        and body.slice.value == 1
    )


def _validate_ranking(line):
    try:
        (statement,) = ast.parse(line).body
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise ValueError("Expected one assignment") from exc
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id == "ordered"
    ):
        raise ValueError("Only the ordered assignment may change")
    call = statement.value
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "sorted"
        and len(call.args) == 1
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == "scored_candidates"
    ):
        raise ValueError("Only sorted(scored_candidates, ...) is allowed")
    seen = set()
    for arg in call.keywords:
        valid = (
            arg.arg == "key"
            and _valid_key(arg.value)
            or arg.arg == "reverse"
            and isinstance(arg.value, ast.Constant)
            and type(arg.value.value) is bool
        )
        if arg.arg in seen or not valid:
            raise ValueError("Only a score key and a literal boolean reverse are allowed")
        seen.add(arg.arg)


def _normalized(expr, names):
    """Only the existing local names, optionally normalized with a string method."""
    if isinstance(expr, ast.Call):
        method = expr.func
        if (
            expr.args
            or expr.keywords
            or not isinstance(method, ast.Attribute)
            or method.attr not in {"lower", "upper", "casefold"}
        ):
            return False
        expr = method.value
    return isinstance(expr, ast.Name) and expr.id in names


def _validate_dedupe(assignment, condition, insertion):
    try:
        assign, branch = ast.parse(f"{assignment}\n{condition}\n    {insertion}").body
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise ValueError("Expected key assignment, membership check and set insertion") from exc
    if not (
        isinstance(assign, ast.Assign)
        and len(assign.targets) == 1
        and isinstance(assign.targets[0], ast.Name)
        and assign.targets[0].id == "key"
        and _normalized(assign.value, {"pid"})
        and isinstance(branch, ast.If)
        and not branch.orelse
        and len(branch.body) == 1
        and isinstance(branch.test, ast.Compare)
        and len(branch.test.ops) == 1
        and isinstance(branch.test.ops[0], ast.NotIn)
        and isinstance(branch.test.comparators[0], ast.Name)
        and branch.test.comparators[0].id == "seen"
        and _normalized(branch.test.left, {"pid", "key"})
        and isinstance(branch.body[0], ast.Expr)
    ):
        raise ValueError("Only case normalization in the existing dedupe loop is allowed")
    add = branch.body[0].value
    if not (
        isinstance(add, ast.Call)
        and isinstance(add.func, ast.Attribute)
        and isinstance(add.func.value, ast.Name)
        and add.func.value.id == "seen"
        and add.func.attr == "add"
        and not add.keywords
        and len(add.args) == 1
        and _normalized(add.args[0], {"pid", "key"})
    ):
        raise ValueError("Only seen.add with an ID or normalized ID is allowed")


def _validate_edit(filename, original, updated):
    lines = original.splitlines(keepends=True)
    candidate = updated.splitlines(keepends=True)
    if filename == MODULE:
        marker, indent, validate = "    ordered = sorted(", (4,), _validate_ranking
    else:
        marker, indent, validate = "        key = pid", (8, 8, 12), _validate_dedupe
    i = next(i for i, line in enumerate(lines) if line.startswith(marker))
    j = i + len(indent)
    if len(candidate) != len(lines) or candidate[:i] != lines[:i] or candidate[j:] != lines[j:]:
        raise ValueError("Edit outside the permitted lines")
    edited = [s.strip() for s in candidate[i:j]]
    if any(len(s) > 320 or not s.isascii() or not s.isprintable() for s in edited):
        raise ValueError("Expected short Python statements")
    validate(*edited)
    lines[i:j] = [" " * n + s + "\n" for n, s in zip(indent, edited, strict=True)]
    try:
        ast.parse("".join(lines))
    except SyntaxError as exc:
        raise ValueError("Invalid syntax in edited function") from exc
    return "".join(lines)


class RepairBench:
    """The caller owns the lab_repair._worktree() context and its cleanup."""

    def __init__(self, tree: Path, files: dict[str, str], filename: str = MODULE):
        if filename not in (MODULE, DEDUPE):
            raise ValueError("Unsupported module")
        self.filename = filename
        self.action, self.target = (
            ("rank_desc", TARGET) if filename == MODULE else ("dedupe", DEDUPE_TEST)
        )
        self.tree = Path(tree).resolve()
        runs = (lab_repair.ROOT / "runs").resolve()
        if self.tree.parent != runs or files != lab_repair._source():
            raise ValueError("Expected an isolated copy of the pinned fixture")
        self.files = dict(files)
        self.original = files[filename]
        self._verified = False
        self._check_files()
        self.before = lab_repair._check(self.tree)

    def _check_files(self):
        if {p.name for p in self.tree.iterdir()} != self.files.keys():
            raise ValueError("Unexpected fixture file set")
        for name, text in self.files.items():
            path = self.tree / name
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_nlink != 1
                or path.read_bytes() != text.encode("utf8")
            ):
                raise ValueError("Fixture changed outside the repair tool")

    @property
    def verified(self):
        if self._verified:
            self._check_files()
        return self._verified

    def read_source(self):
        self._check_files()
        return self.files[self.filename]

    def preview_edit(self, old: str, new: str) -> str:
        """Run identical source and AST checks at preflight and again before writing."""
        source = self.read_source()
        if not isinstance(old, str) or not isinstance(new, str) or not old.strip():
            raise ValueError("Supply nonempty original text and its replacement")
        if source.count(old) != 1:
            old, new = old.strip(), new.strip()
        if source.count(old) != 1:
            raise ValueError("Original text must match exactly once")
        updated = _validate_edit(self.filename, self.original, source.replace(old, new, 1))
        if source == updated:
            raise ValueError("Edit made no change")
        return updated

    def edit(self, old: str, new: str) -> str:
        updated = self.preview_edit(old, new)
        self._verified = False
        (self.tree / self.filename).write_text(updated, encoding="utf8", newline="\n")
        self.files[self.filename] = updated
        return updated

    def diff(self) -> str:
        delta = difflib.unified_diff(
            self.original.splitlines(keepends=True),
            self.read_source().splitlines(keepends=True),
            fromfile=f"a/{self.filename}",
            tofile=f"b/{self.filename}",
        )
        return "".join(delta)

    def test(self) -> dict:
        self._verified = False
        self._check_files()
        after = lab_repair._check(self.tree)
        self._check_files()
        baseline = self.before["failed_tests"]
        new = sorted(set(after["failed_tests"]) - set(baseline))
        if self.target not in baseline or lab_repair._healthy(self.action, self.before):
            reason = "not_reproduced"
        elif self.files[self.filename] == self.original:
            reason = "unchanged"
        elif new:
            reason = "regression"
        elif self.target not in after["passed_tests"] or not lab_repair._healthy(
            self.action, after
        ):
            reason = "target_failed"
        else:
            reason = "verified"
        self._verified = reason == "verified"
        if self.filename == MODULE:
            probe = {"ordered_scores": after["ranking"]["ordered_scores"]}
        else:
            probe = {
                "dedupe_input": after["dedupe"]["input"],
                "dedupe_output": after["dedupe"]["output"],
            }
        return dict(
            verified=self._verified,
            reason=reason,
            target_test=self.target,
            baseline_failed=baseline,
            after_failed=after["failed_tests"],
            new_failures=new,
            changed_files=[self.filename] if self.diff() else [],
            **probe,
        )
