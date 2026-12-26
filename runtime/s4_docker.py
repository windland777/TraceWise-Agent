"""One bounded, private Docker OOM experiment on the public recommendation service."""

import hashlib
import io
import json
import re
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tw_paths import WSL_DISTRO

SERVER = "recommendation_server.py"
DOCKERFILE_SHA256 = "7d47067f48950bbd054657f205cf7b3e0199113f33e0a6b182e7fb16625a9c75"
WSL = ["wsl.exe", "-d", WSL_DISTRO, "-u", "root", "--exec"]
LABEL = "tracewise.s4.run"
LOAD_RPS = 16000
LIMIT_MIB = 128
# Each call to the public workload retains a unique padded session ID of >= 256 B.
# Test beyond the sampled last counter, even when the final scrape loses the OOM race.
TARGET = LIMIT_MIB * 1024 * 1024 // 256
# Only the first boot of this disposable container receives the stress profile.
# /tmp lives in its private writable layer. The server executes as PID 1.
START = (
    "if test -e /tmp/s4-first; then export LOAD_RPS=200; "
    "else touch /tmp/s4-first || exit 1; fi; exec python -B recommendation_server.py"
)


def _run(*args, data=None, timeout=30):
    return subprocess.run(
        args,
        input=data,
        capture_output=True,
        timeout=timeout,
        check=True,
    ).stdout


def _docker(*args, data=None, timeout=30):
    return _run(*WSL, "docker", *args, data=data, timeout=timeout).decode().strip()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sources(tree, sha):
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("Expected the full base commit")
    archive = _run(
        "git", "-C", str(tree), "-c", "core.autocrlf=false", "archive", "--format=tar", sha
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        files = {
            p.name: tar.extractfile(p).read()
            for p in tar
            if p.isfile() and re.fullmatch(r"(?:Dockerfile|[a-zA-Z0-9_]+\.py)", p.name)
        }
    if _sha(files["Dockerfile"]) != DOCKERFILE_SHA256 or SERVER not in files:
        raise ValueError("Unsupported recommendation image recipe")
    return files


def _context(files, tree, fixed):
    # Never pass a working directory, .git metadata, credentials or untracked files to Docker.
    result = io.BytesIO()
    hashes = {}
    with tarfile.open(fileobj=result, mode="w") as tar:
        for name, original in files.items():
            path = Path(tree) / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or unsafe {name}")
            data = path.read_bytes().replace(b"\r\n", b"\n")
            if data != original and not (fixed and name == SERVER):
                raise ValueError(f"{name} differs from the deployment commit")
            hashes[name] = _sha(data)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    if fixed and hashes[SERVER] == _sha(files[SERVER]):
        raise ValueError("Candidate did not change the service")
    return result.getvalue(), hashes


def _memory(stats):
    m = re.match(r"^([\d.]+)([KMG]?i?B)\s*/", stats, re.I)
    if not m:
        return None
    units = {
        "b": 1,
        "kib": 1024,
        "mib": 1024**2,
        "gib": 1024**3,
        "kb": 1000,
        "mb": 1000**2,
        "gb": 1000**3,
    }
    return round(float(m[1]) * units[m[2].lower()] / 1024**2, 3)


def _scrape(pid):
    # Use the host's curl in the container's network namespace. No host port and
    # no probe process inside the 128 MiB cgroup that could itself cause an OOM.
    out = _run(
        *WSL,
        "nsenter",
        "-t",
        str(pid),
        "-n",
        "--",
        "/usr/bin/curl",
        "-q",
        "-fsS",
        "--noproxy",
        "*",
        "--max-time",
        "2",
        "http://127.0.0.1:8080/healthz",
        "http://127.0.0.1:8080/metrics",
        timeout=6,
    ).decode()
    health, _ = json.JSONDecoder().raw_decode(out)
    counters = dict(re.findall(r"^recommendation_(requests|seen_ids)_total (\d+)$", out, re.M))
    return dict(
        healthy=health.get("status") == "ok",
        requests=int(counters["requests"]),
        seen_ids=int(counters["seen_ids"]),
    )


class LiveService:
    def __init__(self, tree: Path, sha: str, folder: Path):
        self.tree, self.sha, self.folder = Path(tree), sha, Path(folder)
        self.files = _sources(tree, sha)
        self.run = uuid4().hex
        self.owned = {}
        self.oom = None
        self.used_restart = False

    def _save(self, name, obj):
        (self.folder / f"{name}.json").write_text(
            json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return obj

    def _start(self, tree, fixed):
        key = "fixed" if fixed else "leak"
        archive, hashes = _context(self.files, tree, fixed)
        name = f"tw-s4-{self.run[:12]}-{key}"
        tag = f"{name}:{self.sha}" if not fixed else f"{name}:{hashes[SERVER][:16]}"
        image_id = _docker(
            "build",
            "--quiet",
            "--pull=false",
            "--network=none",
            "--label",
            f"{LABEL}={self.run}",
            "--tag",
            tag,
            "-",
            data=archive,
            timeout=150,
        )
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise ValueError("Unexpected build result")
        cid = _docker(
            "create",
            "--name",
            name,
            "--network=none",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=32",
            "--cpus=1",
            "--memory=128m",
            "--memory-swap=128m",
            "--restart=no",
            "--label",
            f"{LABEL}={self.run}",
            "-e",
            f"LOAD_RPS={LOAD_RPS}",
            tag,
            "sh",
            "-ec",
            START,
        )
        if not re.fullmatch(r"[0-9a-f]{64}", cid):
            raise ValueError("Invalid container ID")
        self.owned[cid] = dict(
            key=key,
            image_id=image_id,
            tag=tag,
            source_sha256=hashes[SERVER],
            container_id=cid,
            sha=self.sha,
            load_rps=LOAD_RPS,
            limit_mib=LIMIT_MIB,
        )
        host = self._inspect(cid)["HostConfig"]
        if (
            host["Memory"] != LIMIT_MIB * 1024**2
            or host["MemorySwap"] != host["Memory"]
            or host["NetworkMode"] != "none"
        ):
            raise RuntimeError("Expected the isolated S4 memory and network profile")
        self._save(
            key + "-build",
            dict(
                **self.owned[cid],
                files=hashes,
                command=START,
                memory_bytes=host["Memory"],
                swap_inclusive_bytes=host["MemorySwap"],
                network=host["NetworkMode"],
            ),
        )
        _docker("start", cid)
        return cid

    def _inspect(self, cid):
        target = self.owned[cid]
        info = json.loads(_docker("inspect", "--type=container", cid))[0]
        if (
            info["Id"] != cid
            or info["Config"]["Labels"].get(LABEL) != self.run
            or info["Image"] != target["image_id"]
            or info["Config"]["Image"] != target["tag"]
        ):
            raise RuntimeError("Container is outside this S4 run")
        return info

    def _events(self, cid):
        created = self._inspect(cid)["Created"]
        end = int(_run(*WSL, "date", "+%s")) + 1
        lines = _docker(
            "events",
            "--filter",
            "container=" + cid,
            "--since",
            created,
            "--until",
            str(end),
            "--format",
            "{{json .}}",
            timeout=8,
        )
        events = []
        for line in lines.splitlines():
            e = json.loads(line)
            if e["Actor"]["ID"] == cid:
                events.append(
                    dict(
                        at_ns=e["timeNano"],
                        action=e["Action"],
                        exit_code=e["Actor"]["Attributes"].get("exitCode"),
                    )
                )
        self._save(self.owned[cid]["key"] + "-events", events)
        return sum(e["action"] == "oom" for e in events)

    def _sample(self, cid):
        info = self._inspect(cid)
        if info["State"]["Running"]:
            try:
                stats = _docker("stats", "--no-stream", "--format", "{{.MemUsage}}", cid)
            except subprocess.CalledProcessError:
                if self._inspect(cid)["State"]["Running"]:
                    raise
                stats = ""  # Process exited while Docker was opening the statistics stream.
            info = self._inspect(cid)
        else:
            stats = ""
        state = info["State"]
        row = dict(
            at=datetime.now(timezone.utc).isoformat(),
            running=state["Running"],
            restart_count=info["RestartCount"],
            started_at=state["StartedAt"],
            memory_mib=_memory(stats),
            stats=stats,
            healthy=False,
            requests=None,
            seen_ids=None,
        )
        if state["Running"] and state["Pid"] > 0:
            try:
                row.update(_scrape(state["Pid"]))
            except (subprocess.SubprocessError, KeyError, ValueError):
                pass
        with (self.folder / (self.owned[cid]["key"] + "-samples.jsonl")).open(
            "a", encoding="utf8"
        ) as stream:
            print(json.dumps(row), file=stream)
        return row

    def _ready(self, cid):
        for _ in range(5):
            row = self._sample(cid)
            if row["healthy"] and row["memory_mib"]:
                return row
            if not row["running"]:
                break
        raise RuntimeError("Service did not pass readiness probe")

    def __enter__(self):
        self.folder.mkdir(exist_ok=True, parents=True)
        self.hold = subprocess.Popen(
            [*WSL, "cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL
        )
        try:
            self.cid = self._start(self.tree, False)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        errors = []
        try:
            for cid in reversed(self.owned):
                try:
                    self._inspect(cid)
                    _docker("rm", "-f", cid)
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    errors.append(exc)
        finally:
            self.hold.stdin.close()
            self.hold.wait(timeout=10)
        if errors:
            raise RuntimeError("S4 container cleanup incomplete") from errors[0]

    def snapshot(self):
        return self._sample(self.cid)

    def observe_oom(self):
        if self.oom:
            return self.oom
        first = last = self._ready(self.cid)
        peak = first["memory_mib"]
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            row = self.snapshot()
            if not row["running"]:
                break
            peak = max(peak, row["memory_mib"] or 0)
            if row["healthy"]:
                last = row
        state = self._inspect(self.cid)["State"]
        self._save("leak-inspect-oom", state)
        events = self._events(self.cid)
        if not (state["OOMKilled"] and state["ExitCode"] == 137 and events):
            raise RuntimeError("Could not verify OOM via inspect and Docker events")
        _docker("start", self.cid)
        after = self._ready(self.cid)
        if after["started_at"] == last["started_at"]:
            raise RuntimeError("Cannot confirm service restart")
        self._events(self.cid)
        self.oom = self._save(
            "oom",
            dict(
                **self.owned[self.cid],
                oom_killed=True,
                exit_code=137,
                oom_events=events,
                peak_mib=peak,
                requests_before_oom=last["requests"],
                restarted=True,
                restart_load_rps=200,
                first=first,
                before=last,
                after=after,
            ),
        )
        return self.oom

    def restart(self):
        if self.used_restart or not self.oom:
            raise PermissionError("Only one restart after a verified OOM")
        before = self._ready(self.cid)
        self._inspect(self.cid)
        self.used_restart = True
        _docker("restart", "--timeout=3", self.cid)
        after = self._ready(self.cid)
        self._events(self.cid)
        verified = after["started_at"] != before["started_at"] and after["healthy"]
        return self._save(
            "restart", dict(container_id=self.cid, verified=verified, before=before, after=after)
        )

    def verify_fixed(self, tree: Path):
        if not self.oom:
            raise RuntimeError("Observe the original defect first")
        cid = self._start(tree, True)
        target = max(TARGET, self.oom["requests_before_oom"])
        first = last = self._ready(cid)
        peak = first["memory_mib"]
        healthy = True
        deadline = time.monotonic() + 220
        while last["requests"] < target and time.monotonic() < deadline:
            sample = self._sample(cid)
            if not sample["healthy"] or sample["started_at"] != first["started_at"]:
                healthy = False
                break
            last = sample
            peak = max(peak, last["memory_mib"] or 0)
        state = self._inspect(cid)["State"]
        self._save("fixed-inspect", state)
        events = self._events(cid)
        verified = (
            healthy
            and last["requests"] >= target
            and state["Running"]
            and not state["OOMKilled"]
            and not events
            and 0 < last["seen_ids"] < 1000
            and last["restart_count"] == 0
        )
        return self._save(
            "fixed",
            dict(
                **self.owned[cid],
                verified=verified,
                target_requests=target,
                peak_mib=peak,
                first=first,
                after=last,
                oom_events=events,
            ),
        )
