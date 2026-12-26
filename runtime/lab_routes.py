import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

from tw_paths import CONTROLLER as BASE
from tw_paths import check_controller

STAGES = ("base", "sft-v9", "grpo-step15")


def manifest(folder: Path) -> dict:
    cases = json.loads((folder / "manifest.json").read_text("utf8"))["cases"]
    by_id = {}
    for row in cases:
        key, scenario = row["id"], row["scenario"]
        if not re.fullmatch("[0-9a-f]+", key) or key in by_id:
            raise ValueError("Invalid or duplicate manifest id")
        if not re.fullmatch(r"s[a-z0-9_]+", scenario) or type(row["trial"]) is not int:
            raise ValueError("Invalid scenario or trial")
        by_id[key] = {k: row[k] for k in ("id", "scenario", "trial")}
    return by_id


def load_controller():
    check_controller()
    env = dict(
        AIOPS_RAG_ENABLED="0",
        AIOPS_REMEDIATION_ENABLED="0",
        GITHUB_TOKEN="",
        FEISHU_WEBHOOK_URL="",
    )
    with patch.dict(os.environ, env), patch("dotenv.load_dotenv", return_value=False):
        sys.path.insert(0, str(BASE))
        try:
            from agent import run as controller
            from agent.integrations import ingest
        finally:
            sys.path.pop(0)
    if Path(controller.__file__).resolve() != BASE / "agent/run.py":
        raise RuntimeError("Wrong controller module")
    return controller, ingest
