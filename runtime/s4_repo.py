import hashlib
import json
import os
import subprocess

BASE = "ae6d20970391c6cd888bf2b8185bfecf00bcb259"
MODULE = "recommendation_server.py"


def git(tree, *args, timeout=60):
    if not args or args[0] not in {"log", "show"}:
        raise ValueError("仅可查看本地服务历史和变更")
    opts = ["-c", "core.autocrlf=false", "-c", "core.hooksPath=NUL"]
    proc = subprocess.run(
        ["git", *opts, *args],
        cwd=tree,
        capture_output=True,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never", GIT_PAGER="cat"),
        timeout=timeout,
    )
    if proc.returncode:
        raise RuntimeError(f"Git {args[0]} failed (exit {proc.returncode})")
    return proc.stdout.decode("utf8").strip()


def source_hash(tree):
    # Match the LF-normalized Docker build context even with a Windows checkout.
    data = (tree / MODULE).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
