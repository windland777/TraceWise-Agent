"""Build one notification from the final controller result. Offline by default."""

import base64
import hmac
import html
import json
import os
import re
import time
from http.client import HTTPSConnection

KINDS = {
    "resource": "资源异常",
    "config": "配置问题",
    "dependency": "依赖故障",
    "deploy_regression": "发布回归",
}


def build_card(report, *, replay=False):
    d = report.get("diagnosis") or {}
    alert = report.get("alert") or {}
    ok = report.get("verified") is True and report.get("route") == "local_fix_verified"
    state, color = ("隔离验证通过", "green") if ok else ("待人工复核", "orange")
    name = alert.get("alertname") or d.get("suspect_service") or "故障诊断"
    title = f"TraceWise · {state} ｜ {str(name)[:90]}"
    rows = []

    def add(label, value):
        if value:
            content = f"{label}　{str(value)[:360]}"
            rows.append({"tag": "div", "text": {"tag": "plain_text", "content": content}})

    add("疑似服务", d.get("suspect_service"))
    add("故障类型", KINDS.get(d.get("kind"), d.get("kind")))
    menu_policy = report.get("confidence_source") == "controller_gate_only"
    if menu_policy:
        add("诊断模型", f"Qwen3-1.7B · {report['stage'].upper()}")
        if report.get("repair_model"):
            add("修复模型", report["repair_model"]["model"])
    elif isinstance(d.get("confidence"), (int, float)):
        add("模型置信度", f"{d['confidence']:.0%}")
    add("诊断摘要", d.get("summary"))
    add("证据来源", " · ".join(map(str, (d.get("evidence") or [])[:8])))
    rows.append({"tag": "hr"})
    if report.get("oom"):
        crash = report["oom"]
        add("故障容器", f"内存峰值 {crash['peak_mib']} MiB，OOM {crash['oom_events']} 次")
    fixed = report.get("fixed")
    if ok and fixed and fixed.get("verified"):
        add("补丁验证", f"{fixed['after']['requests']:,} 次内部调用，OOM {fixed['oom_events']} 次")
    if ok:
        add("处置结果", "候选补丁已通过本地验证，尚未发布。")
    elif menu_policy and (report.get("policy_decisions") or {}).get("patch") == "abstain":
        add("处置结果", "模型选择了代码修复类别，但拒绝提交补丁。已转人工复核。")
    else:
        add("模型建议", d.get("remediation_detail") or "请人工核对告警及诊断证据。")
    add("记录来源", "历史工单回放" if replay else "本机演练")
    return {
        "msg_type": "interactive",
        "card": {
            "header": {"template": color, "title": {"tag": "plain_text", "content": title}},
            "elements": rows,
        },
    }


def preview(payload):
    card = payload["card"]
    title = html.escape(card["header"]["title"]["content"])
    parts = []
    for item in card["elements"]:
        if item["tag"] == "hr":
            parts.append("<hr>")
        else:
            label, _, value = item["text"]["content"].partition("　")
            parts.append(f"<dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd>")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5f8;color:#202636;
font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}}
main{{width:min(92%,560px);margin:8vh auto}}aside{{display:flex;align-items:center;
gap:10px;margin-bottom:14px;color:#606b7b;font-size:14px}}b{{background:#265bc8;color:white;
border-radius:9px;padding:4px 7px;font-size:14px}}small{{margin-left:auto;color:#596779}}
article{{border:1px solid #dee3eb;background:white;border-radius:14px;overflow:hidden;
box-shadow:0 7px 28px #33486b0a;overflow-wrap:anywhere}}
h1{{margin:0;font-size:17px;padding:17px 22px;background:#fff2dc;color:#9b5100}}
.green{{background:#e0f6ed;color:#086448}}dl{{display:grid;grid-template-columns:6em 1fr;
padding:20px 22px;gap:11px 12px;margin:0}}dt{{color:#687489}}dd{{margin:0}}
hr{{grid-column:1/-1;border:0;border-top:1px solid #e8ebf0;width:100%}}
footer{{font-size:13px;color:#687489;margin-top:14px;text-align:center}}
@media(max-width:430px){{dl{{padding:16px;gap:8px;font-size:14px}}}}
</style><main><aside><b>TW</b>TraceWise 运维助手<small>飞书卡片预览</small></aside>
<article><h1 class="{card["header"]["template"]}">{title}</h1>
<dl>{"".join(parts)}</dl></article><footer>本地预览 · 不代表飞书送达回执</footer></main></html>"""


def post(payload):
    url = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    if not re.fullmatch(r"https://open\.feishu\.cn/open-apis/bot/v2/hook/[\w-]+", url):
        return "missing_or_invalid_webhook"
    secret = os.environ.get("FEISHU_SECRET")
    if secret:
        stamp = str(int(time.time()))
        signature = hmac.digest(f"{stamp}\n{secret}".encode(), b"", "sha256")
        payload = dict(payload, timestamp=stamp, sign=base64.b64encode(signature).decode())
    conn = HTTPSConnection("open.feishu.cn", timeout=5)
    try:
        conn.request(
            "POST",
            url.removeprefix("https://open.feishu.cn"),
            json.dumps(payload, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            return f"http_{resp.status}"
        body = json.loads(resp.read(16384))
        code = body.get("code", body.get("StatusCode"))
        if type(code) is not int:
            return "invalid_response"
        return "accepted" if code == 0 else f"rejected_{code}"
    finally:
        conn.close()


def notify(folder, report, *, send=False, replay=False):
    """A notification failure must not invalidate the incident or log credentials."""
    try:
        payload = build_card(report, replay=replay)
        folder.mkdir(exist_ok=True, parents=True)
        (folder / "feishu-card.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), "utf8"
        )
        path = folder / "feishu-card.html"
        path.write_text(preview(payload), "utf8")
        print("飞书卡片预览", path)
        status = post(payload) if send else "preview_only"
    except Exception as exc:
        status = f"error_{type(exc).__name__}"
    report["feishu"] = {"sent": status == "accepted", "status": status}
    report["notifications_sent"] = status == "accepted"
    print("飞书通知", status)
    return report["feishu"]
