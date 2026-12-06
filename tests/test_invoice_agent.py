"""Loop mechanics, tools and guardrails, using a scripted fake model and fake vision.

These tests prove the loop and the guardrails work. They say nothing about how well a real
model behaves; that is measured by the golden set.
"""
import json

import pytest

from invoice_eval.generator import generate_invoice
from invoice_eval.invoice_agent import run_agent
from invoice_eval.llm import ChatResult, ToolCall, VisionResult
from invoice_eval.render import render_invoice
from invoice_eval.tools import InvoiceState, check_totals, extract_fields, flag_issues


class FakeVision:
    name = "fake-vision"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def read(self, png_bytes, prompt):
        self.calls += 1
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return VisionResult(reply if isinstance(reply, str) else json.dumps(reply), 100, 20, 0.01)


class ScriptedModel:
    name = "scripted"

    def __init__(self, script):
        self.script, self.i = script, 0

    def chat(self, messages, tools=None):
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        calls = [ToolCall(f"c{self.i}_{n}", name, args) for n, (name, args) in enumerate(step)]
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
            for c in calls]}
        return ChatResult(None, calls, msg, 50, 10, 0.02)


def _fields(invoice):
    return invoice.model_dump()


@pytest.fixture
def clean(tmp_path):
    inv = generate_invoice(1)
    return inv, render_invoice(inv, tmp_path / "inv.png")


@pytest.fixture
def mismatch(tmp_path):
    inv = generate_invoice(2, mismatch=True)
    return inv, render_invoice(inv, tmp_path / "bad.png")


def test_happy_path_ok_and_trace(clean, tmp_path):
    inv, img = clean
    script = [[("extract_fields", {})], [("check_totals", {})],
              [("flag_issues", {"verdict": "ok", "issues": []})]]
    run = run_agent(img, ScriptedModel(script), FakeVision([_fields(inv)]), trace_dir=tmp_path / "t")
    assert run.report["verdict"] == "ok" and run.trace["status"] == "finished"
    assert run.trace["totals"]["steps"] == 3 and run.trace["totals"]["tool_calls"] == 3
    assert run.trace["totals"]["vision_calls"] == 1
    assert run.trace["totals"]["prompt_tokens"] == 3 * 50 + 100
    saved = json.loads(run.trace_path.read_text())
    assert saved["steps"][0]["model_call"]["latency_s"] == 0.02
    assert saved["steps"][1]["tool_results"][0]["result"]["passed"] is True


def test_mismatch_reread_then_needs_review(mismatch, tmp_path):
    inv, img = mismatch
    script = [[("extract_fields", {})], [("check_totals", {})],
              [("extract_fields", {"focus": "totals"})], [("check_totals", {})],
              [("flag_issues", {"verdict": "needs_review", "issues": ["total differs"]})]]
    vision = FakeVision([_fields(inv), {k: getattr(inv, k) for k in ("subtotal", "cgst", "sgst", "total")}])
    run = run_agent(img, ScriptedModel(script), vision, trace_dir=None)
    assert run.report["verdict"] == "needs_review" and vision.calls == 2
    failed = [c for c in run.report["checks"] if not c["ok"]]
    assert failed and failed[0]["check"] == "total_is_subtotal_plus_tax"
    assert "difference" in failed[0]["detail"]


def test_ok_is_rejected_when_checks_failed(mismatch):
    inv, img = mismatch
    script = [[("extract_fields", {})], [("check_totals", {})],
              [("flag_issues", {"verdict": "ok", "issues": []})],
              [("flag_issues", {"verdict": "needs_review", "issues": ["total differs"]})]]
    run = run_agent(img, ScriptedModel(script), FakeVision([_fields(inv)]), trace_dir=None)
    rejected = run.trace["steps"][2]["tool_results"][0]["result"]
    assert "cannot mark ok" in rejected["error"]
    assert run.report["verdict"] == "needs_review"


def test_flag_before_check_is_rejected(clean):
    inv, img = clean
    script = [[("extract_fields", {})], [("flag_issues", {"verdict": "ok", "issues": []})],
              [("check_totals", {})], [("flag_issues", {"verdict": "ok", "issues": []})]]
    run = run_agent(img, ScriptedModel(script), FakeVision([_fields(inv)]), trace_dir=None)
    assert "call check_totals" in run.trace["steps"][1]["tool_results"][0]["result"]["error"]
    assert run.report["verdict"] == "ok"


def test_max_steps_stops_with_needs_review(clean):
    inv, img = clean
    run = run_agent(img, ScriptedModel([[("extract_fields", {})]]), FakeVision([_fields(inv)]),
                    max_steps=3, trace_dir=None)
    assert run.trace["status"] == "max_steps" and run.trace["totals"]["steps"] == 3
    assert run.report["verdict"] == "needs_review"
    assert "step limit" in run.report["issues"][0]


def test_vision_garbage_is_an_error_result_not_a_crash(clean):
    inv, img = clean
    script = [[("extract_fields", {})], [("check_totals", {})],
              [("flag_issues", {"verdict": "needs_review", "issues": ["could not read"]})]]
    run = run_agent(img, ScriptedModel(script), FakeVision(["sorry, I cannot read this"]), trace_dir=None)
    assert "not valid JSON" in run.trace["steps"][0]["tool_results"][0]["result"]["error"]
    assert run.report["verdict"] == "needs_review"


def test_unknown_tool_returns_error(clean):
    inv, img = clean
    script = [[("delete_everything", {})], [("extract_fields", {})], [("check_totals", {})],
              [("flag_issues", {"verdict": "ok", "issues": []})]]
    run = run_agent(img, ScriptedModel(script), FakeVision([_fields(inv)]), trace_dir=None)
    assert run.trace["steps"][0]["tool_results"][0]["result"]["error"] == "unknown tool delete_everything"


# --- check_totals on its own -------------------------------------------------

def _state(fields, tmp_path):
    s = InvoiceState(tmp_path / "x.png", FakeVision([]))
    s.fields = fields
    return s


@pytest.mark.parametrize("seed", range(10))
def test_check_totals_passes_for_every_clean_invoice(seed, tmp_path):
    assert check_totals(_state(_fields(generate_invoice(seed)), tmp_path))["passed"]


def test_check_totals_catches_one_rupee_error_and_reads_strings(tmp_path):
    f = _fields(generate_invoice(3))
    f["total"] = f"₹{f['total'] + 1:,.2f}"
    result = check_totals(_state(f, tmp_path))
    assert not result["passed"]
    assert [c["check"] for c in result["checks"] if not c["ok"]] == ["total_is_subtotal_plus_tax"]


def test_check_totals_flags_missing_and_bad_line(tmp_path):
    f = _fields(generate_invoice(4))
    f["cgst"] = None
    f["line_items"][0]["amount"] += 5
    failed = {c["check"] for c in check_totals(_state(f, tmp_path))["checks"] if not c["ok"]}
    assert {"fields_present", "line_amounts", "subtotal_is_sum_of_lines"} <= failed


def test_reread_reports_what_changed(clean, tmp_path):
    inv, img = clean
    f = _fields(inv)
    wrong = {**f, "total": f["total"] + 100}
    s = InvoiceState(img, FakeVision([wrong, {"total": f["total"]}]))
    extract_fields(s)
    out = extract_fields(s, focus="totals")
    assert out["changed_by_this_read"]["total"]["after"] == f["total"]
    assert s.fields["total"] == f["total"] and s.extract_count == 2


def test_flag_issues_validates_verdict(tmp_path):
    s = _state({}, tmp_path)
    s.last_check = {"passed": True, "checks": []}
    assert "verdict must be" in flag_issues(s, "maybe", [])["error"]


def test_first_read_is_always_full_even_if_model_asks_for_a_region(clean):
    inv, img = clean
    s = InvoiceState(img, FakeVision([_fields(inv)]))
    out = extract_fields(s, focus="items")
    assert out["focus"] == "all" and "ignored" in out["note"]
    assert out["missing"] == []
    out2 = extract_fields(s, focus="totals")  # second read honours focus
    assert out2["focus"] == "totals" and "note" not in out2
