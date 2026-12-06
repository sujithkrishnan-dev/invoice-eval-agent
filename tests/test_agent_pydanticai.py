"""PydanticAI version of the agent, driven by a scripted FunctionModel (no real model).

Proves wiring, guardrails and trace shape. Real-model behaviour is measured by the golden set.
"""
import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from invoice_eval.agent_pydanticai import run_agent_pydanticai
from invoice_eval.generator import generate_invoice
from invoice_eval.llm import VisionResult
from invoice_eval.render import render_invoice


class FakeVision:
    name = "fake-vision"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def read(self, png_bytes, prompt):
        self.calls += 1
        r = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return VisionResult(json.dumps(r), 100, 20, 0.01)


def scripted(script):
    """script: list of (tool_name, args); the last entry repeats."""
    i = {"n": 0}

    def fn(messages, info):
        step = script[min(i["n"], len(script) - 1)]
        i["n"] += 1
        names = {t.name for t in info.function_tools} | {t.name for t in info.output_tools}
        name = step[0]
        assert name in names, f"{name} not advertised, have {names}"
        return ModelResponse(parts=[ToolCallPart(tool_name=name, args=step[1])])

    return FunctionModel(fn)


FLAG_OK = ("flag_issues", {"verdict": "ok", "issues": []})
FLAG_REVIEW = ("flag_issues", {"verdict": "needs_review", "issues": ["total differs"]})


@pytest.fixture
def clean(tmp_path):
    inv = generate_invoice(1)
    return inv, render_invoice(inv, tmp_path / "c.png")


@pytest.fixture
def mismatch(tmp_path):
    inv = generate_invoice(2, mismatch=True)
    return inv, render_invoice(inv, tmp_path / "m.png")


def test_happy_path(clean, tmp_path):
    inv, img = clean
    run = run_agent_pydanticai(img, FakeVision([inv.model_dump()]),
                               scripted([("extract_fields", {}), ("check_totals", {}), FLAG_OK]),
                               trace_dir=tmp_path / "t")
    assert run.report["verdict"] == "ok" and run.trace["status"] == "finished"
    t = run.trace["totals"]
    assert (t["steps"], t["vision_calls"], t["tool_calls"]) == (3, 1, 3)
    saved = json.loads(run.trace_path.read_text())
    assert saved["framework"] == "pydantic-ai"
    assert saved["steps"][0]["model_call"]["tool_calls"][0]["name"] == "extract_fields"
    assert saved["steps"][0]["model_call"]["latency_s"] is not None


def test_mismatch_reread_then_needs_review(mismatch):
    inv, img = mismatch
    vision = FakeVision([inv.model_dump(), {k: getattr(inv, k) for k in ("subtotal", "cgst", "sgst", "total")}])
    run = run_agent_pydanticai(img, vision, scripted([
        ("extract_fields", {}), ("check_totals", {}), ("extract_fields", {"focus": "totals"}),
        ("check_totals", {}), FLAG_REVIEW]), trace_dir=None)
    assert run.report["verdict"] == "needs_review" and vision.calls == 2
    assert any(not c["ok"] and c["check"] == "total_is_subtotal_plus_tax" for c in run.report["checks"])


def test_premature_ok_is_rejected_and_run_recovers(mismatch):
    inv, img = mismatch
    run = run_agent_pydanticai(img, FakeVision([inv.model_dump()]), scripted([
        ("extract_fields", {}), FLAG_OK, ("check_totals", {}), FLAG_REVIEW]), trace_dir=None)
    flags = [r for s in run.trace["steps"] for r in s["tool_results"] if r["tool"] == "flag_issues"]
    assert "call check_totals" in str(flags[0]["result"])  # first attempt rejected by the guardrail
    assert len(flags) == 2
    assert run.report["verdict"] == "needs_review"


def test_step_limit_gives_needs_review(clean):
    inv, img = clean
    run = run_agent_pydanticai(img, FakeVision([inv.model_dump()]), scripted([("extract_fields", {})]),
                               max_steps=3, trace_dir=None)
    assert run.trace["status"] == "max_steps"
    assert run.report["verdict"] == "needs_review" and "step limit" in run.report["issues"][0]
