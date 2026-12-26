import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime import feishu_card as cards


class CardTests(unittest.TestCase):
    def test_menu_routing_flag_is_not_a_probability(self):
        self.report.update(
            confidence_source="controller_gate_only",
            stage="base",
            policy_decisions={"patch": "abstain"},
        )
        page = cards.preview(cards.build_card(self.report))
        self.assertIn("Qwen3-1.7B · BASE", page)
        self.assertIn("拒绝提交补丁", page)
        self.assertNotIn("模型置信度", page)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.report = {
            "alert": {"alertname": "ad CPU 告警"},
            "diagnosis": {"summary": "<script>bad()</script>", "confidence": 0.8},
            "verified": False,
            "route": "manual_review",
            "meta": {"token": "not-for-chat"},
        }
        env = patch.dict(
            os.environ,
            {
                "FEISHU_WEBHOOK_URL": "https://open.feishu.cn/open-apis/bot/v2/hook/test",
                "FEISHU_SECRET": "unit-test-secret",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        connection = patch.object(cards, "HTTPSConnection")
        self.http = connection.start()
        self.addCleanup(connection.stop)

    def test_offline_by_default(self):
        result = cards.notify(self.path, self.report, replay=True)
        self.http.assert_not_called()
        self.assertEqual(result, {"sent": False, "status": "preview_only"})
        page = (self.path / "feishu-card.html").read_text("utf8")
        self.assertIn("待人工复核", page)
        self.assertIn("历史工单回放", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("not-for-chat", page)

    def test_signed_post_requires_business_success(self):
        conn = self.http.return_value
        resp = conn.getresponse.return_value
        resp.status = 200
        resp.read.return_value = b'{"code":0}'
        self.report.update(route="local_fix_verified", verified=True)
        cards.notify(self.path, self.report, send=True)
        self.assertTrue(self.report["notifications_sent"])
        conn.request.assert_called_once()
        payload = json.loads(conn.request.call_args.args[2])
        self.assertEqual(payload["msg_type"], "interactive")
        self.assertEqual(payload["card"]["header"]["template"], "green")
        self.assertIn("sign", payload)
        on_disk = json.loads((self.path / "feishu-card.json").read_text("utf8"))
        self.assertNotIn("sign", on_disk)
        self.assertEqual(payload["card"], on_disk["card"])
        resp.read.return_value = b'{"code":19024}'
        result = cards.notify(self.path, self.report, send=True)
        self.assertEqual(result, {"sent": False, "status": "rejected_19024"})
        self.assertFalse(self.report["notifications_sent"])
        self.assertTrue(self.report["verified"])

    def test_invalid_url_and_timeout_are_nonfatal(self):
        with patch.dict(os.environ, FEISHU_WEBHOOK_URL=""):
            result = cards.notify(self.path, self.report, send=True)
        self.http.assert_not_called()
        self.assertFalse(result["sent"])
        self.http.return_value.request.side_effect = TimeoutError("unit-test-secret")
        result = cards.notify(self.path, self.report, send=True)
        self.assertEqual(result, {"sent": False, "status": "error_TimeoutError"})
        self.assertTrue((self.path / "feishu-card.html").is_file())
        self.assertNotIn("unit-test-secret", str(self.report))
