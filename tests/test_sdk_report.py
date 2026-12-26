"""Check the portable report without access to models, Docker or private receipts."""

import csv
import json
from pathlib import Path
import unittest

from runtime.stage_score import aggregate, SPECS, STAGES

PREFIX = Path(__file__).resolve().parents[1] / "reports" / "sdk_stages"


class PairedSDKReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(PREFIX.with_suffix(".json").read_text("utf8"))

    def test_aligned_inputs_and_aggregates(self):
        schedule = [(n, i + 1) for n, spec in SPECS.items() for i in range(spec["runs"])]
        self.assertEqual(list(self.data["stages"]), list(STAGES))
        self.assertEqual(len(self.data["rows"]), len(STAGES) * len(schedule))
        pairs = {}
        for stage in STAGES:
            rows = [r for r in self.data["rows"] if r["stage"] == stage]
            self.assertEqual([(r["scenario"], r["trial"]) for r in rows], schedule)
            self.assertEqual(aggregate(rows), self.data["stages"][stage])
            for row in rows:
                key = row["scenario"], row["trial"]
                proof = row["input_sha256"], row["prompt_sha256"], row["sdk"]
                self.assertEqual(pairs.setdefault(key, proof), proof)
                self.assertEqual(row["model_run"], "prior" not in SPECS[key[0]])
                self.assertEqual(row["checks"]["all_ok"], not row["failed"])
                if row["fallback"]:
                    self.assertIsNone(row["service"])
                    self.assertFalse(row["checks"]["all_ok"])

    def test_csv_status_and_omissions_match(self):
        with PREFIX.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as file:
            for flat, row in zip(csv.DictReader(file), self.data["rows"], strict=True):
                for key in ("stage", "scenario", "trial", "report_sha256", "events_sha256"):
                    self.assertEqual(flat[key], str(row[key]))
                for key, value in row["checks"].items():
                    self.assertEqual(flat[key], "" if value is None else str(int(value)))
