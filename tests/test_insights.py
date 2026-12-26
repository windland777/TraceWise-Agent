"""Portable checks. The small deterministic counter tests packing, not token savings."""

import json
from types import SimpleNamespace as Obj
import unittest

from demo import incident
from insights.__main__ import REPORTS, measure
from insights.context import pack
from insights.skills import Index, admission, build


def size(payload):
    return len(json.dumps(payload, sort_keys=True))


class Packing(unittest.TestCase):
    def setUp(self):
        self.case = Obj(candidate_services=["shop"], standard_window=[1, 2])
        rows = [dict(name="other", score=i) for i in range(8)]
        rows.append(dict(name="shop_diskio", score=21))
        self.obs = Obj(
            action=Obj(tool="rank_anomalies", service=None, model_dump=lambda **_: {}),
            cached=False,
            result={"ranked": rows},
            evidence=[Obj(service="shop", weight=1, detail=rows[-1])],
        )

    def test_preserve_ninth_row_before_optional_hint(self):
        args = (self.case, [self.obs], 1)
        _, before = pack(*args, None, None, size)
        self.assertEqual(before["omitted"], ["1:rank_anomalies:9"])
        required, _ = pack(*args, None, 2000, size)
        view, after = pack(*args, "unrelated" * 500, size(required), size)
        self.assertEqual(view, required)
        self.assertFalse(after["injected"])
        self.assertEqual(after["kept"], before["omitted"])
        self.assertEqual(len(self.obs.result["ranked"]), 9)

    def test_missing_evidence_and_tiny_budget_fail_closed(self):
        with self.assertRaises(ValueError):
            pack(self.case, [self.obs], 1, None, 1, size)
        self.obs.result["ranked"].pop()
        with self.assertRaises(ValueError):
            pack(self.case, [self.obs], 1, None, 2000, size)

    def test_counts(self):
        rows = json.loads((REPORTS / "context.json").read_text("utf8"))
        self.assertEqual({len(v) for v in rows.values()}, {132})
        totals = measure(rows)
        self.assertEqual(totals["640"], (49160, 451, 451))
        self.assertEqual(totals["baseline"], (71876, 449, 451))


class Skills(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((REPORTS / "skills.json").read_text("utf8"))
        self.library = build(self.data["development"])
        self.index = Index(self.library)

    def test_only_matching_skill_and_return_a_copy(self):
        self.assertEqual(self.library["fingerprint"], self.data["fingerprint"])
        obs = dict(action={"tool": "rank_anomalies"}, evidence=[{"indicator": "shop_diskio"}])
        hint = self.index.retrieve("skill", obs)
        hint["steps"].clear()
        self.assertTrue(self.index.retrieve("skill", obs)["steps"])
        self.assertIsNone(self.index.retrieve("none", obs))
        obs["evidence"][0]["indicator"] = "shop_unseen"
        self.assertIsNone(self.index.retrieve("skill", obs))

    def test_do_not_promote_weaker_candidate(self):
        result = admission(self.data["validation"])
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(result["checks"]["beat_none"])


class Incident(unittest.TestCase):
    def test_evidence_chain(self):
        row = incident()
        self.assertTrue(row["leak"]["oom_killed"])
        self.assertEqual(row["leak"]["exit"], 137)
        self.assertEqual(row["fixed"]["oom"], 0)
        self.assertGreater(row["fixed"]["samples"][-1][2], row["leak"]["samples"][-1][2])
        edits = [t["line"] for t in row["tools"] if t["tool"] == "edit"]
        self.assertTrue(max(row["denied"]) < edits[0] < row["written"])
        self.assertNotEqual(row["leak"]["source_sha256"], row["fixed"]["source_sha256"])


if __name__ == "__main__":
    unittest.main()
