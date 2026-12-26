"""SDK stage order, replay isolation and malformed workers. No GPU."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import stage_run
from tw_paths import REPLAY


class ScheduleTests(unittest.TestCase):
    def test_fixed_order_and_plan_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = {"ready": "base"}

            def worker(req):
                return {"ready": req["stage"]}

            with (
                patch.object(stage_run, "schedule", return_value=[("s1", 2, "ticket.json")]),
                patch.object(stage_run, "proof", return_value={}),
                patch.object(stage_run, "stage") as stage,
            ):
                stage_run.evaluate(ready, worker, Path(tmp))
                self.assertEqual(
                    [x.args[1]["ready"] for x in stage.call_args_list], list(stage_run.STAGES)
                )
                with self.assertRaises(ValueError):
                    stage_run.evaluate(ready, worker, Path(tmp), parallel=2)
                with self.assertRaises(ValueError):
                    stage_run.evaluate(ready, lambda req: ready, Path(tmp))

    @unittest.skipUnless(REPLAY.is_dir(), "local replay required")
    def test_real_schedule_has_distinct_trials(self):
        cases = stage_run.schedule()
        self.assertEqual(len(cases), 24)
        self.assertEqual(sum(k[0] == "s4" for k in cases), 1)
        self.assertFalse(any(k[0] == "s5_dup" for k in cases))
        self.assertEqual(len({p for name, _, p in cases if name == "s2"}), 3)
        self.assertTrue(all(Path(p).exists() for _, _, p in cases))

    @unittest.skipUnless(find_spec("claude_agent_sdk") and REPLAY.is_dir(), "local SDK required")
    def test_notice_origins(self):
        from stage_ticket import NoticeSession, read_case

        scenario, _, path = next(r for r in stage_run.schedule() if r[0] == "s_lowconf")
        case = read_case(path)
        self.assertNotIn("runbook", case[1])
        s = NoticeSession(scenario, None, None, None, {}, case=case)
        self.assertNotIn("s_lowconf", s.diagnosis_task())
        for source in ("alert", "details"):
            self.assertEqual(s.inspect(source)["source"], "alert")
            with self.assertRaises(ValueError):
                s.inspect(source)
        with self.assertRaises(ValueError):
            s.inspect("metrics")

    def test_worker_error_is_not_an_answer(self):
        with self.assertRaisesRegex(RuntimeError, "bad batch"):
            stage_run.ask(lambda _: {"error": "bad batch"}, {})

    def test_late_reply_does_not_interrupt_other_tickets(self):
        expired, active = Mock(), Mock()
        expired.send.side_effect = BrokenPipeError("closed during generation")
        for conn in (expired, active):
            stage_run.deliver(conn, {"text": "reply"}, Path("ticket"))
        active.send.assert_called_once_with({"text": "reply"})
        active.send.side_effect = ValueError("bad payload")
        with self.assertRaisesRegex(ValueError, "bad payload"):
            stage_run.deliver(active, {}, Path("ticket"))
