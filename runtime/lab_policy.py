TOOLS = {
    "details": "读取当班工程师的症状描述，可能含误导线索",
    "runbook": "检索运维手册，取证建议不能当现场事实",
    "metrics": "对照正常与故障窗口的 CPU 和消费积压",
    "traces": "比较服务端调用量、错误率与延迟",
    "logs": "查询各服务日志错误行计数",
    "history": "检查多次请求后跟踪数据结构增长量",
    "ranking": "实测热度分数与推荐顺序",
    "dedupe": "实测合并列表是否重复",
    "counter": "并发压力测试计数器",
    "exclude": "回归测试是否返回用户已排除的商品",
    "failed_tests": "列出代码副本回归失败项，可能包含与告警无关的已知问题",
    "finish": "证据已足够，提交诊断",
}


def available(inputs):
    tools = ["details", "runbook"]
    if "snapshot" in inputs:
        tools += ["metrics", "traces", "logs"]
    if "probe" in inputs:
        tools += ["history", "ranking", "dedupe", "counter", "exclude", "failed_tests"]
    return tools


def observe(inputs, tool):
    if tool not in available(inputs):
        raise ValueError("Tool outside session allowlist")
    if tool in ("details", "runbook"):
        return {
            "source": "alert" if tool == "details" else "milvus",
            "data": inputs["description" if tool == "details" else "runbook"],
        }
    if tool in ("metrics", "traces", "logs"):
        data = inputs["snapshot"]

        def view(x):
            if tool == "metrics":
                return {k: x[k] for k in ("cpu_cores", "orders_consumer_lag") if k in x}
            if tool == "logs":
                return x["stdout_error_lines"]
            n = x["server_spans"]
            return [
                n,
                x["error_spans"],
                round(x["error_spans"] / n, 3) if n else None,
                x["max_ms"],
            ]

        rows = {k: [view(data[t][k]) for t in ("before", "during")] for k in data["services"]}
        return {
            "source": "recorded",
            "columns": "before,during"
            + (" [spans, errors, error_fraction, max_ms]" if tool == "traces" else ""),
            "data": rows,
        }
    return {"source": "fixture", "data": inputs["probe"][tool]}
