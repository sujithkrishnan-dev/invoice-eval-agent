"""Exercises the real OpenAI SDK against a local FAKE OpenAI-compatible server.

This tests our client code (request shape, image data URL, tool-call parsing, token and
latency capture). It does not test any real model.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from invoice_eval.generator import generate_invoice
from invoice_eval.llm import OpenAIChat, OpenAIVision, Settings

SEEN = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        last = body["messages"][-1]
        if isinstance(last["content"], list):  # image request
            text = json.dumps(generate_invoice(1).model_dump())
            msg = {"role": "assistant", "content": f"```json\n{text}\n```"}
        elif body.get("tools"):
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "check_totals", "arguments": "{}"}}]}
        else:
            msg = {"role": "assistant", "content": "hi"}
        out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
               "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def settings():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Settings(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="test", model="test-model")
    server.shutdown()


def test_vision_sends_image_data_url_and_reads_tokens(settings):
    SEEN.clear()
    result = OpenAIVision(settings).read(b"\x89PNGfake", "read it")
    parts = SEEN[0]["messages"][0]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert (result.prompt_tokens, result.completion_tokens) == (11, 7) and result.latency_s > 0
    assert "vendor_name" in result.text


def test_chat_parses_tool_calls_and_builds_history_message(settings):
    SEEN.clear()
    result = OpenAIChat(settings).chat([{"role": "user", "content": "go"}], [{"type": "function",
        "function": {"name": "check_totals", "parameters": {"type": "object", "properties": {}}}}])
    assert [c.name for c in result.tool_calls] == ["check_totals"]
    assert result.assistant_message["tool_calls"][0]["function"]["name"] == "check_totals"
    assert SEEN[0]["model"] == "test-model" and SEEN[0]["tools"]


def test_missing_key_gives_clear_error():
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        OpenAIChat(Settings(api_key=""))
