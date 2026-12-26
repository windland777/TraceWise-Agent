import unittest
from copy import deepcopy

from dual_observation import compact_observation
from lab_policy import observe


def snapshot():
    services = ["baseline", "peak", "rising", "errors", "idle", "queue"]

    def window():
        return {
            s: dict(cpu_cores=0.05, stdout_error_lines=0, server_spans=20, error_spans=0, max_ms=9)
            for s in services
        }

    before, during = window(), window()
    before["peak"].update(cpu_cores=3.5, max_ms=200)
    during["peak"].update(cpu_cores=3.9, max_ms=210)
    during["rising"].update(cpu_cores=2.2, max_ms=180)
    during["errors"].update(stdout_error_lines=7, error_spans=4)
    before["queue"]["orders_consumer_lag"] = 0
    during["queue"]["orders_consumer_lag"] = 99
    for row in (before, during):
        row["idle"].update(server_spans=0, max_ms=None)
    return {"snapshot": dict(services=services, before=before, during=during)}


class ObservationTests(unittest.TestCase):
    def test_preserve_complete_paired_evidence_and_column_definitions(self):
        for source, expected in (
            ("metrics", {"peak", "rising", "queue"}),
            ("traces", {"peak", "rising", "errors"}),
            ("logs", {"errors"}),
        ):
            full = observe(snapshot(), source)
            original = deepcopy(full)
            view = compact_observation(source, full)
            self.assertEqual(view["columns"], full["columns"])
            self.assertEqual(view["source"], "recorded")
            self.assertEqual(view["omitted"], 6 - len(expected))
            self.assertEqual(view["data"], {s: full["data"][s] for s in expected})
            view["data"]["queue" if source == "metrics" else "errors"].clear()
            self.assertEqual(full, original)

    def test_missing_spans_are_distinct_from_zero_errors(self):
        full = observe(snapshot(), "traces")
        full["data"]["baseline"][1] = [0, 0, None, None]
        view = compact_observation("traces", full)
        self.assertEqual(view["no_spans"], ["idle"])
        self.assertEqual(view["data"]["baseline"], full["data"]["baseline"])
        self.assertEqual(view["data"]["errors"][1][2], 0.2)

    def test_latency_trigger_survives_even_if_not_a_peak(self):
        full = observe(snapshot(), "traces")
        full["data"] = {
            k: [[2, 0, 0, a], [2, 0, 0, b]]
            for k, a, b in (("match", 50, 140), ("ratio", 2, 20), ("peak", 500, 700), ("ok", 2, 2))
        }
        view = compact_observation("traces", full)
        self.assertIn("match", view["data"])
        self.assertNotIn("ok", view["data"])

    def test_zero_log_counts_and_missing_readings_are_distinct(self):
        full = observe(snapshot(), "logs")
        full["data"]["errors"] = [0, 0]
        view = compact_observation("logs", full)
        self.assertEqual(view["omitted_counts"], [0, 0])
        self.assertEqual(view["omitted"], 6)
        full["data"]["errors"] = [None, None]
        self.assertIn("errors", compact_observation("logs", full)["data"])

    def test_live_sample_preserves_oom_and_time_series(self):
        now = dict(at="t", started_at="boot", healthy=True, stats="15MiB / 128MiB", memory_mib=15)
        crash = dict(limit_mib=128, oom_killed=True, oom_events=1, exit_code=137, now=now)
        view = compact_observation("container", crash)
        self.assertEqual(view["exit_code"], 137)
        self.assertTrue(view["oom_killed"])
        self.assertEqual(view["now"], dict(started_at="boot", healthy=True, memory_mib=15))
        series = dict(samples=[[17.46, 8142, 24426], [127.5, 249863, 749589]], now=now)
        self.assertEqual(compact_observation("metrics", series)["samples"], series["samples"])
        self.assertEqual(crash["now"]["at"], "t")

    def test_unhandled_and_malformed_results_are_lossless(self):
        for name, result in (
            ("deploy", {"change": "x" * 5000, "commit": "head"}),
            ("failed_tests", dict(source="fixture", data=["a", "b", "c"])),
            ("metrics", dict(source="recorded", data={"service": [{}]})),
            ("traces", dict(rejected="missing input")),
        ):
            self.assertEqual(compact_observation(name, result), result)
