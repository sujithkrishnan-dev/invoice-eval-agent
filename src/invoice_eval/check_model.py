"""One-command check of the model endpoint: does vision work, and does tool calling work?

python -m invoice_eval.check_model

Sends one synthetic invoice image through the configured OpenAI-compatible endpoint
(the endpoint set in .env) and compares what the model reads with the known ground truth.
Exit code 0 only if both checks pass.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from .generator import generate_invoice
from .grading import is_correct
from .llm import OpenAIChat, OpenAIVision, load_settings, load_vision_settings
from .questions import AnswerType
from .render import render_invoice
from .tools import EXTRACT_PROMPT, FOCUS_HINT, TOOL_SCHEMAS, parse_json_object


def check_vision(vision: OpenAIVision) -> bool:
    invoice = generate_invoice(1)
    with tempfile.TemporaryDirectory() as tmp:
        png = render_invoice(invoice, Path(tmp) / "inv.png").read_bytes()
    result = vision.read(png, EXTRACT_PROMPT.format(focus=FOCUS_HINT["all"]))
    print(f"vision: {result.latency_s:.1f}s, tokens {result.prompt_tokens}+{result.completion_tokens}")
    try:
        fields = parse_json_object(result.text)
    except ValueError:
        print(f"vision: FAIL, reply was not JSON: {result.text[:200]!r}")
        return False
    checks = {"vendor_name": (invoice.vendor_name, AnswerType.TEXT),
              "total": (f"{invoice.total:.2f}", AnswerType.NUMBER),
              "subtotal": (f"{invoice.subtotal:.2f}", AnswerType.NUMBER)}
    ok = True
    for key, (expected, kind) in checks.items():
        good = fields.get(key) is not None and is_correct(expected, str(fields[key]), kind)
        print(f"vision: {key:<12} expected={expected!r} got={fields.get(key)!r} {'ok' if good else 'WRONG'}")
        ok &= good
    print(f"vision: {'PASS' if ok else 'FAIL'}")
    return ok


def check_tool_calling(chat: OpenAIChat) -> bool:
    result = chat.chat([{"role": "user", "content": "Call the check_totals tool now."}], TOOL_SCHEMAS)
    names = [c.name for c in result.tool_calls]
    print(f"tools: {result.latency_s:.1f}s, tool calls returned: {names}")
    ok = "check_totals" in names
    print(f"tools: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    s, v = load_settings(), load_vision_settings()
    print(f"agent model {s.model!r} at {s.base_url}; vision model {v.model!r} at {v.base_url}")
    try:
        vision_ok = check_vision(OpenAIVision(v))
        tools_ok = check_tool_calling(OpenAIChat(s))
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1
    return 0 if vision_ok and tools_ok else 1


if __name__ == "__main__":
    sys.exit(main())
