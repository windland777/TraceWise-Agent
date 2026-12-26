"""Loopback-only Messages adapter for the two Claude Agent SDK calls.

The real SDK CLI owns the conversation and calls the role's MCP tools. Each
request is translated to compact Qwen chat, with no sample answers or replayed
completions. The adapter never dispatches a tool itself.
"""

import json
import secrets
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from tw_paths import HERE, worker_command

PREFIX = "mcp__tracewise__"


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def qwen(stage):
    return local_worker("dual_model.py", stage, stage)


@contextmanager
def local_worker(script, expected, *args):
    cmd = worker_command(script, *args)
    with subprocess.Popen(
        cmd, cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"
    ) as proc:
        try:
            line = proc.stdout.readline()
            if not line or (ready := json.loads(line)).get("ready") != expected:
                raise RuntimeError(f"{script} 启动失败，请检查 WSL、权重和可用内存")
            print(script, ready, flush=True)

            def generate(messages):
                proc.stdin.write(json.dumps(messages) + "\n")
                proc.stdin.flush()
                answer = proc.stdout.readline()
                if not answer:
                    raise RuntimeError("本地生成进程已退出")
                result = json.loads(answer)
                if script == "dual_model.py" and "error" in result:
                    raise ValueError(result["error"])
                return result

            if script == "dual_model.py":
                # Count with the same tokenizer, template and settings used for inference.
                generate.count_tokens = lambda chat: generate({"count_only": chat})["input_tokens"]
            yield ready, generate
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                proc.terminate()


def translate(request, system, prompt):
    """Drop CLI boilerplate. Retain the current SDK task and its own tool transcript."""
    messages = [{"role": "system", "content": system}]
    for entry in request["messages"]:
        blocks = entry["content"]
        if isinstance(blocks, str):
            blocks = [dict(type="text", text=blocks)]
        for b in blocks:
            if b["type"] == "text":
                if entry["role"] == "user" and len(messages) == 1 and prompt in b["text"]:
                    messages.append(dict(role="user", content=prompt))
            elif b["type"] == "tool_use":
                name = b["name"].removeprefix(PREFIX)
                messages.append(
                    dict(role="assistant", content=compact(dict(tool=name, **b["input"])))
                )
            elif b["type"] == "tool_result":
                obs = b["content"]
                if isinstance(obs, list):
                    obs = "\n".join(x.get("text", "") for x in obs)
                messages.append(dict(role="user", content="工具返回\n" + obs))
    if len(messages) < 2 or messages[1].get("content") != prompt:
        raise ValueError("missing role-specific SDK prompt")
    return messages


def tool_block(raw, enabled, advertised):
    text = raw.strip()
    if text.startswith(chr(96) * 3):
        text = text.split("\n", 1)[-1].removesuffix(chr(96) * 3).strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("expected one JSON object")
    name = obj.pop("tool", None)
    if name == "final":
        full = "StructuredOutput"
    elif isinstance(name, str) and name in enabled:
        full = PREFIX + name
    else:
        raise ValueError("tool outside the role allowlist")
    if full not in advertised:
        raise ValueError("tool not advertised by the SDK: " + full)
    return dict(type="tool_use", name=full, input=obj, id="toolu_" + secrets.token_hex(10))


def events(model, block, stats):
    usage = dict(input_tokens=stats["input_tokens"], output_tokens=stats["output_tokens"])
    msg = dict(
        type="message",
        id="msg_" + secrets.token_hex(10),
        role="assistant",
        model=model,
        content=[],
        stop_reason=None,
        stop_sequence=None,
        usage=usage,
    )
    yield dict(type="message_start", message=msg)
    yield dict(type="content_block_start", index=0, content_block={**block, "input": {}})
    yield dict(
        type="content_block_delta",
        index=0,
        delta=dict(type="input_json_delta", partial_json=compact(block["input"])),
    )
    yield dict(type="content_block_stop", index=0)
    yield dict(
        type="message_delta",
        delta=dict(stop_reason="tool_use", stop_sequence=None),
        usage=dict(output_tokens=usage["output_tokens"]),
    )
    yield dict(type="message_stop")


@contextmanager
def endpoint(generate, role, system, prompt, enabled, log, expect):
    token = secrets.token_hex(24)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if (
                self.headers.get("Host") != authority
                or urlsplit(self.path).path != "/v1/messages"
                or not self.path.startswith("/")
                or self.headers.get("Authorization") != "Bearer " + token
            ):
                self.send_error(403)
                return
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2_000_000:
                self.send_error(413)
                return
            try:
                data = json.loads(self.rfile.read(size))
                if data["model"] != "local-qwen" or not data["stream"]:
                    raise ValueError("expected local streaming Messages request")
                allowed = {t["name"] for t in data["tools"]}
                messages = translate(data, system, prompt)
                with lock:
                    for attempt in range(2):
                        answer = generate(messages)
                        log(role, "generation", **answer)
                        try:
                            block = tool_block(answer["text"], enabled, allowed)
                            expect(block)
                            break
                        except ValueError as err:
                            if attempt:
                                raise
                            messages.extend(
                                [
                                    dict(role="assistant", content=answer["text"]),
                                    dict(
                                        role="user",
                                        content=f"格式错误 {err}。请只返回规定的工具 JSON。",
                                    ),
                                ]
                            )
            except Exception as exc:
                log(role, "error", reason=str(exc)[:240])
                self.send_error(400)
                return
            body = "".join(
                f"event: {e['type']}\ndata: {compact(e)}\n\n"
                for e in events(data["model"], block, answer)
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        authority = f"127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield "http://" + authority, token
        finally:
            server.shutdown()
            thread.join()
