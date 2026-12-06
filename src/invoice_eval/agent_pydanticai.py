"""The same invoice agent, rebuilt on PydanticAI. Same tools, same guardrails, same trace shape.

What the framework gives us over the raw loop: tool schemas from type hints, argument validation,
retry-on-rejection (ModelRetry), usage accounting, and a request limit. What we keep in our code:
the tool logic and the guardrails (tools.py), so both versions behave the same.

python -m invoice_eval.invoice_agent --framework pydanticai path/to/invoice.png
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, RetryPromptPart
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits

from . import tools as T
from .invoice_agent import DEFAULT_MAX_STEPS, SYSTEM_PROMPT, AgentRun
from .llm import Vision, load_settings


def build_agent() -> Agent:
    def flag_issues(ctx: RunContext[T.InvoiceState], verdict: str, issues: list[str], summary: str = "") -> dict:
        """Finish the run with a verdict. 'ok' is only allowed if the latest check_totals passed."""
        out = T.flag_issues(ctx.deps, verdict, issues, summary)
        if "error" in out:
            raise ModelRetry(out["error"])  # goes back to the model, run continues
        return ctx.deps.report

    agent = Agent(deps_type=T.InvoiceState, instructions=SYSTEM_PROMPT,
                  output_type=[ToolOutput(flag_issues, name="flag_issues")], retries=3)

    @agent.tool
    def extract_fields(ctx: RunContext[T.InvoiceState], focus: str = "all") -> dict:
        """Read the invoice image with a vision model. focus: all, header, items or totals (re-read one region enlarged)."""
        return T.extract_fields(ctx.deps, focus)

    @agent.tool
    def check_totals(ctx: RunContext[T.InvoiceState]) -> dict:
        """Run exact arithmetic checks on the latest extracted fields (no model). Takes no arguments."""
        return T.check_totals(ctx.deps)

    return agent


def default_model() -> Model:
    s = load_settings()
    if not s.api_key:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return OpenAIChatModel(s.model, provider=OpenAIProvider(base_url=s.base_url, api_key=s.api_key))


def _steps_from_messages(messages, node_durations: list[float]) -> list[dict]:
    steps: list[dict] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            idx = len(steps)
            steps.append({"step": idx + 1, "model_call": {
                "content": "".join(p.content for p in msg.parts if isinstance(p, TextPart)) or None,
                "tool_calls": [{"name": p.tool_name, "arguments": p.args_as_dict()}
                               for p in msg.parts if isinstance(p, ToolCallPart)],
                "prompt_tokens": msg.usage.input_tokens, "completion_tokens": msg.usage.output_tokens,
                "latency_s": round(node_durations[idx], 3) if idx < len(node_durations) else None},
                "tool_results": []})
        elif isinstance(msg, ModelRequest) and steps:
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    steps[-1]["tool_results"].append({"tool": part.tool_name, "result": part.content})
                elif isinstance(part, RetryPromptPart):
                    steps[-1]["tool_results"].append({"tool": part.tool_name or "output",
                                                      "result": {"error": str(part.content)}})
    return steps


async def _run(image_path: Path, model: Model, vision: Vision, max_steps: int):
    state = T.InvoiceState(Path(image_path), vision)
    agent = build_agent()
    durations: list[float] = []
    stamps: list[tuple[str, float]] = []
    status, messages, usage = "finished", [], None
    try:
        async with agent.iter(f"Check the invoice image file: {Path(image_path).name}", deps=state,
                              model=model, usage_limits=UsageLimits(request_limit=max_steps)) as run:
            async for node in run:
                stamps.append((type(node).__name__, time.perf_counter()))
            messages, usage = run.result.all_messages(), run.usage
            end = time.perf_counter()
    except UsageLimitExceeded:
        status = "max_steps"
        end = time.perf_counter()
        messages = list(run.ctx.state.message_history) if "run" in dir() else []
    stamps.append(("end", end))
    for i, (name, t) in enumerate(stamps[:-1]):
        if name == "ModelRequestNode":
            durations.append(stamps[i + 1][1] - t)
    return state, messages, usage, durations, status


def run_agent_pydanticai(image_path: Path, vision: Vision, model: Model | None = None,
                         max_steps: int = DEFAULT_MAX_STEPS, trace_dir: Path | None = Path("traces")) -> AgentRun:
    model = model or default_model()
    t0 = time.perf_counter()
    state, messages, usage, durations, status = asyncio.run(_run(image_path, model, vision, max_steps))
    steps = _steps_from_messages(messages, durations)
    if state.report is None:
        state.report = {"verdict": "needs_review", "issues": ["agent stopped at the step limit without a verdict"],
                        "summary": "", "fields": state.fields,
                        "checks": (state.last_check or {}).get("checks", [])}
    vision_calls = state.nested_calls
    trace = {"framework": "pydantic-ai", "image": str(image_path), "model": getattr(model, "model_name", "?"),
             "vision_model": vision.name, "max_steps": max_steps, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "status": status, "steps": steps, "report": state.report,
             "totals": {"steps": len(steps), "agent_model_calls": len(steps), "vision_calls": len(vision_calls),
                        "tool_calls": sum(len(s["tool_results"]) for s in steps),
                        "prompt_tokens": sum((s["model_call"]["prompt_tokens"] or 0) for s in steps)
                                         + sum((v["prompt_tokens"] or 0) for v in vision_calls),
                        "completion_tokens": sum((s["model_call"]["completion_tokens"] or 0) for s in steps)
                                             + sum((v["completion_tokens"] or 0) for v in vision_calls),
                        "wall_time_s": round(time.perf_counter() - t0, 3)}}
    path = None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_pai_{Path(image_path).stem}.json"
        path.write_text(json.dumps(trace, indent=2, default=str))
    return AgentRun(state.report, trace, path)
