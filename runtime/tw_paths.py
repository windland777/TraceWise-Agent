"""外部依赖入口。路径检查只读本机文件，不启动容器或模型。"""

import hashlib
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WSL_DISTRO = os.getenv("TW_WSL_DISTRO", "Ubuntu-24.04")
ASSETS = Path(os.getenv("TW_ASSETS", ROOT.parent / "aiops-rca-agent")).resolve()
CONTROLLER = Path(
    os.getenv("TW_CONTROLLER", ROOT.parent / "upstream/aiops-agentic-rl/AIops-agent")
).resolve()
CONTROLLER_HASH = "caae094cd01104879d344bc41db531712aea683a642b01400a734d4c16837bab"
WEIGHTS = ASSETS / "data/weights"
REPLAY = ASSETS / "runs/agent13-v2"
DEV = ASSETS / "runs/study90/dev/adaptive-3"


def _service():
    if os.getenv("TW_SERVICE"):
        return Path(os.environ["TW_SERVICE"]).resolve()
    for path in sorted((ASSETS / "runs").glob("s4-live-*/deployed"), reverse=True):
        if (path / "recommendation_server.py").is_file():
            return path
    return ASSETS / "recommendation"


SERVICE = _service()


def check_controller():
    if not (CONTROLLER / "agent/run.py").is_file():
        raise FileNotFoundError("请设置 TW_CONTROLLER 指向包含 agent/run.py 的授权控制器目录")
    h = hashlib.sha256()
    for f in sorted((CONTROLLER / "agent").rglob("*.py")):
        name = f.relative_to(CONTROLLER).as_posix()
        h.update(name.encode() + b"\0" + f.read_text("utf8").encode() + b"\0")
    if h.hexdigest() != CONTROLLER_HASH:
        raise ValueError("TW_CONTROLLER 内容与适配的控制器摘要不符")


def worker_command(script, *args):
    """Explicitly map the host assets path and find the Linux user's Python."""
    wsl = ["wsl.exe", "-d", WSL_DISTRO, "--exec"]

    def linux(*cmd):
        return subprocess.check_output(wsl + list(cmd), cwd=HERE, timeout=15).decode().strip()

    python = (
        os.getenv("TW_WSL_PYTHON")
        or linux("printenv", "HOME") + "/.local/share/aiops-01/qwen35/bin/python"
    )
    assets = linux("wslpath", "-u", str(ASSETS))
    return [*wsl, "env", f"TW_ASSETS={assets}", python, "-B", "-u", script, *args]


def preflight():
    try:
        check_controller()
        controller_ok = True
    except (OSError, ValueError):
        controller_ok = False
    checks = {
        "Agent SDK": importlib.util.find_spec("claude_agent_sdk") is not None,
        "Git Bash": shutil.which("git.exe") is not None,
        "WSL launcher": shutil.which("wsl.exe") is not None,
        "TW_CONTROLLER": controller_ok,
        "TW_SERVICE": (SERVICE / "recommendation_server.py").is_file(),
        "TW_ASSETS / 9B": (WEIGHTS / "base/model.safetensors.index.json").is_file(),
        "TW_ASSETS / cases": (REPLAY / "manifest.json").is_file(),
        "TW_ASSETS / BGE": (WEIGHTS / "bge-small-zh-v1.5/model.safetensors").is_file(),
        "TW_ASSETS / history": len(list(DEV.glob("re2-ob-*.json"))) == 33,
    }
    for name, ok in checks.items():
        print("OK" if ok else "MISSING", name)
    print("仅检查文件和启动器。BGE 和历史工单仅在启用记忆时需要。")
    return all(checks.values())


if __name__ == "__main__":
    raise SystemExit(0 if preflight() else 1)
