"""The agent's three tools and their OpenAI-style schemas.

Tools share an InvoiceState (the latest extracted fields and the latest check result)
so the model does not have to pass big JSON blobs back and forth.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .grading import parse_number
from .llm import Vision

FIELD_NAMES = ("vendor_name", "vendor_gstin", "invoice_no", "date", "line_items",
               "subtotal", "cgst", "sgst", "total")
TOTAL_FIELDS = ("subtotal", "cgst", "sgst", "total")
GST_RATES = (5, 12, 18)
TOLERANCE = 0.01

# Fractions of image height (top, bottom) for focused re-reads. Generous on purpose,
# so rotated photos are not cut off.
FOCUS_BANDS = {"header": (0.0, 0.32), "items": (0.22, 0.62), "totals": (0.30, 0.80)}

EXTRACT_PROMPT = (
    "You are reading an Indian GST tax invoice image. Return ONLY a JSON object with keys: "
    "vendor_name, vendor_gstin, invoice_no, date (DD/MM/YYYY), "
    "line_items (list of {{name, qty, unit_price, amount}}), subtotal, cgst, sgst, total. "
    "Numbers must be plain numbers without the rupee sign or commas. "
    "If you cannot read a value, use null. Never guess or calculate a value that is not printed. "
    "{focus}"
)
FOCUS_HINT = {
    "all": "",
    "header": "This is the top part of the invoice: read vendor_name, vendor_gstin, invoice_no, date; use null for the rest.",
    "items": "This is the line-item table: read line_items; use null for the rest.",
    "totals": "This is the totals area: read subtotal, cgst, sgst, total; use null for the rest.",
}


def _num(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return parse_number(str(value))


def parse_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates code fences and chatter)."""
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object in reply")
    return json.loads(match.group())


@dataclass
class InvoiceState:
    image_path: Path
    vision: Vision
    fields: dict = field(default_factory=dict)
    extract_count: int = 0
    last_check: dict | None = None  # result of the latest check_totals, cleared on new extraction
    report: dict | None = None  # set by flag_issues, ends the run
    nested_calls: list[dict] = field(default_factory=list)  # vision calls made inside tools


def _crop(image_path: Path, focus: str) -> bytes:
    img = Image.open(image_path).convert("RGB")
    if focus != "all":
        top, bottom = FOCUS_BANDS[focus]
        img = img.crop((0, int(img.height * top), img.width, int(img.height * bottom)))
        img = img.resize((int(img.width * 1.6), int(img.height * 1.6)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def extract_fields(state: InvoiceState, focus: str = "all") -> dict:
    if focus not in FOCUS_HINT:
        return {"error": f"focus must be one of {sorted(FOCUS_BANDS) + ['all']}"}
    focus_note = None
    if state.extract_count == 0 and focus != "all":
        # Guardrail in code: the first read is always the whole invoice. Focus is for re-reads.
        focus_note = f"focus={focus!r} ignored: the first read always covers the whole invoice"
        focus = "all"
    result = state.vision.read(_crop(state.image_path, focus),
                               EXTRACT_PROMPT.format(focus=FOCUS_HINT[focus]))
    state.nested_calls.append({"tool": "extract_fields", "focus": focus,
                               "prompt_tokens": result.prompt_tokens,
                               "completion_tokens": result.completion_tokens,
                               "latency_s": round(result.latency_s, 3)})
    try:
        new = parse_json_object(result.text)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"error": f"vision model reply was not valid JSON ({exc})", "raw": result.text[:300]}
    state.extract_count += 1
    changed = {}
    for key in FIELD_NAMES:
        if key in new and new[key] is not None:
            if key in state.fields and state.fields[key] != new[key]:
                changed[key] = {"before": state.fields[key], "after": new[key]}
            state.fields[key] = new[key]
    state.last_check = None
    out = {"focus": focus, "fields": state.fields,
           "missing": [k for k in FIELD_NAMES if state.fields.get(k) in (None, "", [])]}
    if changed:
        out["changed_by_this_read"] = changed
    if focus_note:
        out["note"] = focus_note
    return out


def check_totals(state: InvoiceState) -> dict:
    """Deterministic arithmetic on the latest extracted fields. No model involved."""
    f = state.fields
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    missing = [k for k in FIELD_NAMES if f.get(k) in (None, "", [])]
    add("fields_present", not missing, "all fields read" if not missing else f"missing: {missing}")

    items = f.get("line_items") or []
    bad_lines = []
    for item in items:
        qty, price, amount = _num(item.get("qty")), _num(item.get("unit_price")), _num(item.get("amount"))
        if None in (qty, price, amount) or abs(qty * price - amount) > TOLERANCE:
            bad_lines.append(item.get("name", "?"))
    add("line_amounts", not bad_lines and bool(items),
        "qty x unit_price = amount for every line" if not bad_lines and items
        else f"mismatch or unreadable: {bad_lines or 'no line items'}")

    sub, cgst, sgst, total = (_num(f.get(k)) for k in TOTAL_FIELDS)
    if items and None not in [_num(i.get("amount")) for i in items] and sub is not None:
        line_sum = round(sum(_num(i["amount"]) for i in items), 2)
        add("subtotal_is_sum_of_lines", abs(line_sum - sub) <= TOLERANCE,
            f"lines add to {line_sum}, subtotal printed {sub}")
    if None not in (sub, cgst, sgst) and sub:
        rate = (cgst + sgst) / sub * 100
        ok = any(abs(rate - r) <= 0.2 for r in GST_RATES)
        add("gst_rate_valid", ok, f"effective rate {rate:.2f}% (valid: {GST_RATES})")
        add("cgst_equals_sgst", abs(cgst - sgst) <= TOLERANCE, f"cgst {cgst}, sgst {sgst}")
    if None not in (sub, cgst, sgst, total):
        expected = round(sub + cgst + sgst, 2)
        add("total_is_subtotal_plus_tax", abs(expected - total) <= TOLERANCE,
            f"subtotal + cgst + sgst = {expected}, total printed {total}"
            + ("" if abs(expected - total) <= TOLERANCE else f" (difference {round(total - expected, 2)})"))

    result = {"passed": all(c["ok"] for c in checks), "checks": checks}
    state.last_check = result
    return result


def flag_issues(state: InvoiceState, verdict: str, issues: list[str], summary: str = "") -> dict:
    """Ends the run. Guardrails live in code, not in the prompt."""
    if verdict not in ("ok", "needs_review"):
        return {"error": "verdict must be 'ok' or 'needs_review'"}
    if state.last_check is None:
        return {"error": "call check_totals on the latest extraction before flag_issues"}
    if verdict == "ok" and not state.last_check["passed"]:
        return {"error": "cannot mark ok: the latest check_totals failed. Use needs_review and list the issues."}
    state.report = {"verdict": verdict, "issues": issues, "summary": summary,
                    "fields": state.fields, "checks": state.last_check["checks"]}
    return {"recorded": True}


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "extract_fields",
        "description": "Read the invoice image with a vision model and update the extracted fields. "
                       "Use focus='totals', 'items' or 'header' to re-read one region enlarged.",
        "parameters": {"type": "object", "properties": {
            "focus": {"type": "string", "enum": ["all", "header", "items", "totals"]}}}}},
    {"type": "function", "function": {
        "name": "check_totals",
        "description": "Run exact arithmetic checks on the latest extracted fields (no model). Takes no arguments.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "flag_issues",
        "description": "Finish the run with a verdict. 'ok' is only allowed if the latest check_totals passed.",
        "parameters": {"type": "object", "properties": {
            "verdict": {"type": "string", "enum": ["ok", "needs_review"]},
            "issues": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"}},
            "required": ["verdict", "issues"]}}},
]


def run_tool(state: InvoiceState, name: str, args: dict) -> dict:
    try:
        if name == "extract_fields":
            return extract_fields(state, args.get("focus", "all"))
        if name == "check_totals":
            return check_totals(state)
        if name == "flag_issues":
            return flag_issues(state, args.get("verdict", ""), list(args.get("issues", [])),
                               args.get("summary", ""))
    except Exception as exc:  # a tool failure goes back to the model, it does not crash the run
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"error": f"unknown tool {name}"}
