"""Local BGE + Milvus ticket memory, with independent evaluation and interactive stores."""

import hashlib
import json
import math
import re
import subprocess
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from uuid import uuid4

from tw_paths import DEV, HERE, WSL_DISTRO

from dual_bridge import local_worker
from lab_rag import _post, _tokens
from lab_routes import load_controller

TOOL = "search_past_incidents"
BGE = "bge-small-zh-v1.5"
LOCAL = "tw_bge_local_v1"
ARCHIVE = "tw_bge_eval_archive_v1"
FIELDS = [
    "id",
    "fingerprint",
    "summary",
    "suspect_service",
    "kind",
    "route",
    "remediation_detail",
    "evidence",
]
DEV_DIGEST = "3f448533b115930e837b6e8f7015ddbf1c01c62eb83ece041750ed68aed229f3"
RETRIEVAL = "bge-symptoms-v2"
GENERIC = re.compile("服务|异常|接口|故障|日志|请求|排查|历史|首选|假设|出现|问题")


def symptom_tokens(text):
    # Split first so adjacent boilerplate cannot create spurious bigrams like 务异.
    return _tokens(GENERIC.sub(" ", text))


def select_hits(hits, query, top_k):
    """Require a shared symptom beyond the service name, then cover distinct query cues."""
    cues = symptom_tokens(query)
    covered, seen = set(), set()
    selected, extra = [], []
    for hit in sorted(hits, key=lambda h: (-h["score"], h["id"])):
        if hit["score"] <= 0 or hit["fingerprint"] in seen:
            continue
        shared = cues & (symptom_tokens(hit["summary"]) - _tokens(hit["suspect_service"]))
        if not shared:
            continue
        seen.add(hit["fingerprint"])
        (selected if shared - covered else extra).append(hit)
        covered.update(shared)
    return sorted((selected + extra)[:top_k], key=lambda h: -h["score"])


def digest(value):
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def development():
    """Only the pre-existing, hash-pinned development trajectories. Never read answers."""
    root = DEV
    logs = {p.stem: json.loads(p.read_text("utf8")) for p in sorted(root.glob("re2-ob-*.json"))}
    if digest({key: digest(log) for key, log in logs.items()}) != DEV_DIGEST:
        raise ValueError("开发轨迹与固定版本不一致")
    rows = []
    for key, log in logs.items():
        first = log["prediction"]["ranks"][0]
        service, _, metric = first.partition("_")
        names = {
            "cpu": "CPU 高负载，处理器使用率异常",
            "latency": "请求延迟异常",
            "diskio": "磁盘 I/O 异常",
        }
        steps = log["observations"]
        signal = next((e["detail"] for e in steps[0]["evidence"] if e["indicator"] == first), None)
        evidence = [f"{first} 异常分 {signal['score']}"] if signal else []
        for step in steps[1:]:
            tool = "日志" if step["action"]["tool"] == "search_logs" else "链路"
            scope = step["action"]["service"] or "全局"
            evidence.append(f"{tool}({scope})发现{len(step['evidence'])}项信号")
        rows.append(
            dict(
                id="dev_" + key,
                fingerprint="dev_" + key,
                suspect_service=service,
                kind=metric or "unknown",
                route="历史排查，未核实",
                summary=f"{service} {names.get(metric, '服务异常')}（历史首选假设）",
                remediation_detail="排查记录：" + "；".join(evidence),
                evidence=",".join(s["action"]["tool"] for s in steps),
            )
        )
    return rows


def _docker(*args):
    result = subprocess.run(
        ["wsl.exe", "-d", WSL_DISTRO, "-u", "root", "--exec", "docker", *args],
        cwd=HERE,
        capture_output=True,
        timeout=60,
        check=True,
    )
    return result.stdout.decode("utf8").splitlines()


@contextmanager
def milvus():
    """Reuse an existing server, or temporarily start only this project's stopped containers."""
    started = []
    try:
        try:
            _post("collections/list")
        except (OSError, RuntimeError):
            for name in ("aiops-milvus-etcd", "aiops-milvus-minio", "aiops-milvus"):
                labels = json.loads(
                    _docker("inspect", "--format", "{{json .Config.Labels}}", name)[0]
                )
                if labels.get("com.docker.compose.project") != "aiops01":
                    raise RuntimeError("Unexpected Docker project")
                if _docker("inspect", "--format", "{{.State.Running}}", name) == ["false"]:
                    _docker("start", name)
                    started.append(name)
            for _ in range(50):
                try:
                    _post("collections/list")
                    break
                except (OSError, RuntimeError):
                    time.sleep(1)
            else:
                raise RuntimeError("Milvus 未就绪")
        yield
    finally:
        for name in reversed(started):
            _docker("stop", "--timeout", "30" if name == "aiops-milvus" else "10", name)


def _collection(name):
    if name not in _post("collections/list"):
        _post(
            "collections/create",
            collectionName=name,
            dimension=512,
            metricType="COSINE",
            autoID=False,
            idType="VarChar",
            primaryFieldName="id",
            vectorFieldName="vector",
            params={"max_length": "64", "enableDynamicField": "true"},
        )
    # REST can list collections before the query node has replayed its channels.
    # Loading is idempotent. Never replay a timed-out insert.
    deadline = time.monotonic() + 90
    while True:
        try:
            _post("collections/load", collectionName=name)
            _post(
                "entities/query",
                collectionName=name,
                filter="",
                outputFields=["id"],
                consistencyLevel="Strong",
                limit=1,
            )
            return
        except (OSError, RuntimeError) as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Milvus 集合 {name} 未恢复可读状态") from exc
            print(f"等待 Milvus 恢复读取 {name} ({exc})", flush=True)
            time.sleep(2)


def _read(name, expression, minimum=0):
    for _ in range(24):
        rows = _post(
            "entities/query",
            collectionName=name,
            filter=expression,
            outputFields=FIELDS,
            consistencyLevel="Strong",
            limit=64,
        )
        if len(rows) >= minimum:
            return rows
        time.sleep(0.2)
    raise TimeoutError("Milvus 未回读到已写入的工单")


class Bank:
    def __init__(self, mode, encode):
        if mode not in ("local", "eval"):
            raise ValueError("未知工单库模式")
        self.mode, self.encode = mode, encode
        self.memory = load_controller()[0].memory
        rows = development()
        self.seed = "tw_bge_dev_" + digest(rows)[:20]
        self.sink = LOCAL if mode == "local" else ARCHIVE
        self.sources = [self.seed, LOCAL] if mode == "local" else [self.seed]
        _collection(self.seed)
        _collection(self.sink)
        found = _read(self.seed, "")
        if not found:
            self._insert(self.seed, rows)
            found = _read(self.seed, "", len(rows))
        if sorted(found, key=lambda x: x["id"]) != rows:
            raise ValueError("开发工单库与冻结快照不一致")

    def _vectors(self, texts):
        rows = self.encode(texts)
        if len(rows) != len(texts) or any(
            len(row) != 512 or not math.isclose(math.hypot(*row), 1.0, abs_tol=1e-4) for row in rows
        ):
            raise ValueError("BGE 返回异常")
        return rows

    def _insert(self, name, rows):
        texts = [self.memory._ticket_text(dict(r, evidence=[r["evidence"]])) for r in rows]
        data = [dict(r, vector=v) for r, v in zip(rows, self._vectors(texts), strict=True)]
        result = _post("entities/insert", collectionName=name, data=data)
        if result.get("insertCount") != len(rows):
            raise RuntimeError("Milvus 写入不完整")

    def store(self, report, fingerprint):
        d = report["diagnosis"]
        approved = bool((report.get("fix") or {}).get("verified"))
        row = dict(
            id=uuid4().hex,
            fingerprint=fingerprint,
            suspect_service=d["suspect_service"][:80],
            summary=d["summary"][:320],
            kind=d["kind"],
            remediation_detail=(d.get("remediation_detail") or "")[:300],
            route="隔离补丁已验收" if approved else "待人工复核",
            evidence=",".join(d["evidence"])[:300],
        )
        self._insert(self.sink, [row])
        if _read(self.sink, f'id == "{row["id"]}"', 1) != [row]:
            raise RuntimeError("Milvus 回读核对失败")
        return row["id"]

    def search(self, query, top_k, fingerprint):
        if not re.fullmatch("[a-f0-9]{16}", fingerprint):
            raise ValueError("无效工单指纹")
        vectors = self._vectors(["为这个句子生成表示以用于检索相关文章：" + query])
        hits = []
        for name in self.sources:
            data = _post(
                "entities/search",
                collectionName=name,
                annsField="vector",
                data=vectors,
                limit=48,
                outputFields=FIELDS,
                consistencyLevel="Strong",
                filter=f'fingerprint != "{fingerprint}"',
            )
            for row in data:
                if row["fingerprint"] == fingerprint:
                    raise RuntimeError("未能隔离当前告警")
                hits.append(
                    dict(
                        **{k: row[k] for k in FIELDS},
                        score=round(row["distance"], 5),
                        collection=name,
                    )
                )
        return select_hits(hits, query, top_k)


class Ticket:
    """Read capability for the diagnostician. Only the controller calls remember()."""

    def __init__(self, bank, alert, log):
        self.bank, self.log = bank, log
        self.fingerprint = load_controller()[1].alert_fingerprint(alert)
        self.queries = []
        self.audit = dict(
            mode=bank.mode,
            embedding=BGE,
            retrieval=RETRIEVAL,
            sources=bank.sources,
            sink=bank.sink,
            queries=self.queries,
            write="pending",
        )

    def validate(self, query, top_k):
        if type(top_k) is not int or not 1 <= top_k <= 3:
            raise ValueError("top_k 仅允许 1 到 3")
        if not isinstance(query, str) or not query.strip() or len(query) > 160:
            raise ValueError("请提供 1 到 160 字的症状描述")
        if len(self.queries) >= 2 or any(x["query"].strip() == query.strip() for x in self.queries):
            raise ValueError("历史工单最多检索两次，且不可重复相同查询")

    async def search(self, query, top_k):
        from agent.integrations import rag_tool

        self.validate(query, top_k)
        entry = dict(query=query, top_k=top_k, hits=[])
        self.queries.append(entry)

        def lookup(query, top_k):
            rows = self.bank.search(query, top_k, self.fingerprint)
            entry["hits"] = [
                {k: r[k] for k in ("id", "collection", "score", "suspect_service", "kind")}
                for r in rows
            ]
            return rows

        try:
            # Reuse the MCP handler and result formatter with our isolated REST backend.
            with patch.object(rag_tool.memory, "search_tickets", lookup):
                response = await rag_tool.search_past_incidents.handler(
                    dict(query=query, top_k=top_k)
                )
            return {"historical_advice": response["content"][0]["text"]}
        except Exception as exc:
            entry["error"] = type(exc).__name__
            return {"error": "历史检索不可用，继续依据本次观测判断"}

    def remember(self, report):
        diag = report.get("diagnosis") or {}
        refs = diag.get("evidence", [])
        if (
            report.get("meta", {}).get("degraded")
            or len(set(refs)) < 2
            or report.get("meta", {}).get("fingerprint") != self.fingerprint
        ):
            self.audit["write"] = "skipped"
        else:
            try:
                self.audit["ticket_id"] = self.bank.store(report, self.fingerprint)
                self.audit["write"] = "read_back"
            except Exception as exc:
                self.audit.update(write="failed", error=type(exc).__name__)
        self.log("controller", "ticket", **self.audit)


@contextmanager
def open_bank(mode):
    if mode == "off":
        yield None
        return
    with ExitStack() as stack:
        try:
            _, encode = stack.enter_context(local_worker("dual_bge.py", BGE))
            stack.enter_context(milvus())
            bank = Bank(mode, encode)
        except Exception as exc:
            print("工单库不可用，降级为无记忆诊断", type(exc).__name__, str(exc)[:200], flush=True)
            bank = None
        yield bank
