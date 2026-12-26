"""TraceWise development-only compiler and read-only hint retrieval for RCAEval."""

import hashlib
import json
import math
import time
from collections import defaultdict
from copy import deepcopy


METRICS = ("cpu", "mem", "diskio", "latency", "workload", "socket", "error")
TRACE, LOG = "trace_summary", "search_logs"


def _digest(data):
    packed = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode()).hexdigest()


def _skill(metric, examples):
    hits = [s for row, s in examples if row["outcome"] == "hit"]
    misses = [row for row, s in examples if row["outcome"] == "miss"]
    if not hits or not misses:
        return None
    counts = {tool: sum(tool in s for s in hits) for tool in (TRACE, LOG)}
    order = sorted(counts, key=counts.get, reverse=True)
    empty = sum(
        any(
            step["tool"] == LOG and step["target"] == "leader" and not step["support"]
            for step in row["steps"]
        )
        for row in misses
    )
    return dict(
        id="skill-" + metric,
        when=[metric],
        hits=len(hits),
        misses=len(misses),
        steps=[dict(tool=t, target="all" if t == TRACE else "leader") for t in order],
        evidence=(
            f"Root evidence in correct cases: traces {counts[TRACE]}/{len(hits)}, "
            f"logs {counts[LOG]}/{len(hits)}. Check error rate and new errors."
        ),
        counterexample=(
            f"{empty}/{len(misses)} misses had no log support. "
            "Empty targeted logs cannot clear other services."
        ),
        exit="Submit on agreement across sources or budget exhaustion.",
    )


def build(development):
    """仅使用开发集的指标序列与每次取证结果编译候选。"""
    groups = defaultdict(list)
    raw = []
    for example in development:
        row, support = example["example"], set(example["support"])
        groups[row["when"][0]].append((row, support))
        raw.append(row)
    # IDs and tie breaks don't reveal source case order.
    raw = [dict(id=f"raw-{i:02d}", **row) for i, row in enumerate(sorted(raw, key=_digest), 1)]
    skills = [_skill(key, groups[key]) for key in sorted(groups)]
    data = dict(source="dev/adaptive-3", raw=raw, skill=[s for s in skills if s])
    digest = _digest(data)
    return dict(version="v2-" + digest[:12], fingerprint=digest, **data)


def _vector(when):
    # Positional one-hot metric types. The first metric is also an exact filter.
    return [float(when[i : i + 1] == [term]) for i in range(4) for term in METRICS]


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(a) * sum(b))


class Index:
    """Only the 28 numeric features and surrogate IDs enter local Milvus."""

    def __init__(self, library, backend="local"):
        data = {k: library[k] for k in ("source", "raw", "skill")}
        digest = _digest(data)
        if (
            library["fingerprint"] != digest
            or library["version"] != "v2-" + digest[:12]
            or data["source"] != "dev/adaptive-3"
        ):
            raise ValueError("Invalid skill library fingerprint or origin")
        if backend not in ("local", "milvus"):
            raise ValueError("Unknown index backend")
        self.rows = deepcopy(data["raw"] + data["skill"])
        self.vectors = [_vector(row["when"]) for row in self.rows]
        self.collection = None
        if backend == "milvus":
            self.collection = "tracewise_v2_" + digest[:24]
            self._prepare()

    def _prepare(self):
        from runtime.lab_rag import _post

        name = self.collection
        if name in _post("collections/list"):
            _post("collections/load", collectionName=name)
        else:
            _post(
                "collections/create",
                collectionName=name,
                dimension=len(self.vectors[0]),
                metricType="COSINE",
                autoID=False,
                primaryFieldName="id",
                vectorFieldName="vector",
            )
            rows = [{"id": i, "vector": v} for i, v in enumerate(self.vectors, 1)]
            result = _post("entities/insert", collectionName=name, data=rows)
            if result["insertCount"] != len(rows):
                raise RuntimeError("Incomplete skill collection")
        deadline = time.monotonic() + 25
        while True:
            try:
                self._scores(self.vectors[0])
                return
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)

    def _scores(self, vector):
        if self.collection is None:
            return [_cosine(vector, v) for v in self.vectors]
        from runtime.lab_rag import _post

        # Tiny corpus: retrieve every vector so equal-score ties are reproducible.
        hits = _post(
            "entities/search",
            collectionName=self.collection,
            annsField="vector",
            data=[vector],
            limit=len(self.rows),
            consistencyLevel="Strong",
        )
        by_id = {int(hit["id"]): float(hit["distance"]) for hit in hits}
        if len(hits) != len(self.rows) or set(by_id) != set(range(1, len(self.rows) + 1)):
            raise RuntimeError("Incomplete Milvus results")
        scores = [by_id[i] for i in range(1, len(self.rows) + 1)]
        if any(
            not math.isclose(score, _cosine(vector, v), abs_tol=1e-5)
            for score, v in zip(scores, self.vectors)
        ):
            raise ValueError("Milvus scores differ from the frozen library")
        return scores

    def retrieve(self, mode, first_observation):
        if mode == "none":
            return None
        if mode not in ("raw", "skill"):
            raise ValueError("Unknown hint mode")
        obs = first_observation
        if not isinstance(obs, dict):
            obs = obs.model_dump()
        if obs["action"]["tool"] != "rank_anomalies":
            return None
        when = [(ev.get("indicator") or "").partition("_")[2] for ev in obs["evidence"][:4]]
        choices = [
            i
            for i, row in enumerate(self.rows)
            if row["id"].startswith(mode + "-") and row["when"][:1] == when[:1]
        ]
        if not choices:
            return None
        scores = self._scores(_vector(when))
        match = max(choices, key=lambda i: round(scores[i], 5))
        return deepcopy(self.rows[match])


def admission(rows):
    by_mode = {r["mode"]: r for r in rows}
    skill, none, raw = (by_mode[k] for k in ("skill", "none", "raw"))
    checks = {
        "beat_none": skill["correct"] > none["correct"],
        "beat_raw": skill["correct"] > raw["correct"],
        "tools": skill["tools"] <= none["tools"],
        "complete": skill["invalid"] == 0 and skill["hits"] > 0,
        "evidence": skill["retained"] == skill["total"] > 0,
    }
    return {"status": "admitted" if all(checks.values()) else "rejected", "checks": checks}
