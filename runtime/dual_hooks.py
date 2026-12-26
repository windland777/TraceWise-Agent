"""PreToolUse enforcement for a single SDK session with one tool per model turn."""

from dual_bridge import PREFIX

SPECS = {
    "diagnose": {"inspect": ("查一项已录制的证据", {"source": str})},
    "repair": {
        "read_source": ("读取授权副本中的模块", {"file": str}),
        "edit": ("替换刚读过的代码中的一处原文", {"old": str, "new": str}),
        "test": ("运行固定回归和行为探针", {}),
    },
}


class ToolGate:
    def __init__(self, role, session_id, check, log, *, memory=False):
        self.role, self.session_id = role, session_id
        self.specs = dict(SPECS[role])
        if role == "diagnose" and memory:
            self.specs["search_past_incidents"] = (
                "按症状语义检索历史工单，只作排查建议",
                {"query": str, "top_k": int},
            )
        self.check, self.log = check, log
        self.pending = self.permit = None
        self.counts = dict(requested=0, allow=0, deny=0, dispatched=0, blocked=0)

    def expect(self, block):
        # The bridge emits exactly one block per turn. Invalidate any unused permit.
        self.pending = self.permit = None
        if block["name"].startswith(PREFIX):
            self.pending = (block["id"], block["name"], block["input"])
            self.counts["requested"] += 1

    async def pre_tool_use(self, data, tool_use_id, context):
        pending, self.pending, self.permit = self.pending, None, None
        name = data.get("tool_name")
        args = data.get("tool_input")
        call_id = data.get("tool_use_id") or tool_use_id
        decision, reason = "deny", "调用与本会话的待审请求不匹配"
        try:
            if (
                data.get("hook_event_name") != "PreToolUse"
                or data.get("session_id") != self.session_id
                or not call_id
                or (tool_use_id and call_id != tool_use_id)
                or pending != (call_id, name, args)
            ):
                raise ValueError(reason)
            tool = name.removeprefix(PREFIX)
            if tool not in self.specs:
                raise ValueError("角色无此工具权限")
            _, fields = self.specs[tool]
            if (
                not isinstance(args, dict)
                or args.keys() != fields.keys()
                or any(type(args[k]) is not kind for k, kind in fields.items())
            ):
                raise ValueError("工具参数与声明不一致")
            self.check(tool, args)
            decision, reason = "allow", "角色、参数和当前工单状态校验通过"
        except ValueError as exc:
            reason = str(exc)[:200]
        except Exception:
            reason = "权限检查异常，已拒绝"
        self.log(
            self.role,
            "pre_tool_use",
            session_id=self.session_id,
            tool_use_id=call_id,
            tool_name=name,
            decision=decision,
            reason=reason,
        )
        self.counts[decision] += 1
        if decision == "allow":
            self.permit = pending
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": decision,
                "permissionDecisionReason": reason,
            }
        }

    def consume(self, tool, args):
        # The SDK MCP callback receives arguments only, without the SDK's tool_use_id.
        permit, self.permit = self.permit, None
        if not permit or permit[1:] != (PREFIX + tool, args):
            self.counts["blocked"] += 1
            self.log(
                self.role,
                "dispatch_blocked",
                session_id=self.session_id,
                tool=tool,
                reason="缺失或不匹配的单次 Hook 授权",
            )
            return None
        self.counts["dispatched"] += 1
        return permit[0]

    @property
    def complete(self):
        c = self.counts
        return (
            not c["blocked"]
            and c["requested"] == c["allow"] + c["deny"]
            and c["allow"] == c["dispatched"]
        )
