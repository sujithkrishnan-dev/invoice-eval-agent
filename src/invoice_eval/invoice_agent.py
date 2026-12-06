"""The invoice-checking agent: a raw tool loop, no framework.

model call -> tool call(s) -> tool result(s) -> repeat, until flag_issues or max steps.
Every run writes a JSON trace (model calls, tool calls, results, tokens, latency).

python -m invoice_eval.invoice_agent path/to/invoice.png
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .llm import ChatModel, OpenAIChat, OpenAIVision, Vision
from .tools import TOOL_SCHEMAS, InvoiceState, run_tool

DEFAULT_MAX_STEPS = 8

SYSTEM_PROMPT = """You check Indian GST invoices for an accounts team. You have three tools:
extract_fields (reads the image), check_totals (exact arithmetic), flag_issues (finish).

Process:
1. Call extract_fields with focus="all" first, then check_totals.
2. If every check passes, call flag_issues with verdict "ok".
3. If a check fails, decide whether the vision model misread a number or the invoice itself is wrong.
   Re-read the relevant region with extract_fields(focus=...) at most twice, then run check_totals again.
   If the numbers stay the same after a re-read, the invoice is wrong: verdict "needs_review".
4. If a value cannot be read, say it is unreadable. Never invent a number.
Finish only by calling flag_issues. Issues must be short and specific (what, and by how much)."""


@dataclass
class AgentRun:
    report: dict
    trace: dict
    trace_path: Path | None = None


def run_agent(image_path: Path, model: ChatModel, vision: Vision,
              max_steps: int = DEFAULT_MAX_STEPS, trace_dir: Path | None = Path("traces")) -> AgentRun:
    state = InvoiceState(Path(image_path), vision)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Check the invoice image file: {Path(image_path).name}"}]
    trace = {"image": str(image_path), "model": model.name, "vision_model": vision.name,
             "max_steps": max_steps, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}
    run_start = time.perf_counter()
    status = "max_steps"

    for step in range(1, max_steps + 1):
        result = model.chat(messages, TOOL_SCHEMAS)
        messages.append(result.assistant_message)
        record = {"step": step,
                  "model_call": {"content": result.content,
                                 "tool_calls": [{"name": c.name, "arguments": c.arguments}
                                                for c in result.tool_calls],
                                 "prompt_tokens": result.prompt_tokens,
                                 "completion_tokens": result.completion_tokens,
                                 "latency_s": round(result.latency_s, 3)},
                  "tool_results": []}
        trace["steps"].append(record)

        if not result.tool_calls:
            messages.append({"role": "user", "content": "Finish by calling flag_issues."})
            record["note"] = "no tool call; reminded model to call flag_issues"
            continue

        for call in result.tool_calls:
            nested_before = len(state.nested_calls)
            t0 = time.perf_counter()
            output = run_tool(state, call.name, call.arguments)
            record["tool_results"].append({
                "tool": call.name, "arguments": call.arguments, "result": output,
                "latency_s": round(time.perf_counter() - t0, 3),
                "vision_calls": state.nested_calls[nested_before:]})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(output)})
        if state.report is not None:
            status = "finished"
            break

    if state.report is None:
        state.report = {"verdict": "needs_review", "issues": ["agent stopped at the step limit without a verdict"],
                        "summary": "", "fields": state.fields,
                        "checks": (state.last_check or {}).get("checks", [])}

    calls = [s["model_call"] for s in trace["steps"]]
    vision_calls = state.nested_calls
    trace.update({
        "status": status, "report": state.report,
        "totals": {
            "steps": len(trace["steps"]),
            "agent_model_calls": len(calls),
            "vision_calls": len(vision_calls),
            "tool_calls": sum(len(s["tool_results"]) for s in trace["steps"]),
            "prompt_tokens": sum((c["prompt_tokens"] or 0) for c in calls)
                             + sum((v["prompt_tokens"] or 0) for v in vision_calls),
            "completion_tokens": sum((c["completion_tokens"] or 0) for c in calls)
                                 + sum((v["completion_tokens"] or 0) for v in vision_calls),
            "wall_time_s": round(time.perf_counter() - run_start, 3)}})

    path = None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        path = trace_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(image_path).stem}.json"
        path.write_text(json.dumps(trace, indent=2))
    return AgentRun(state.report, trace, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--framework", choices=("raw", "pydanticai"), default="raw")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
    args = parser.parse_args(argv)
    if args.framework == "pydanticai":
        from .agent_pydanticai import run_agent_pydanticai
        run = run_agent_pydanticai(args.image, OpenAIVision(), max_steps=args.max_steps, trace_dir=args.trace_dir)
    else:
        run = run_agent(args.image, OpenAIChat(), OpenAIVision(), args.max_steps, args.trace_dir)
    print(json.dumps({k: run.report[k] for k in ("verdict", "issues", "summary")}, indent=2))
    t = run.trace["totals"]
    print(f"steps={t['steps']} tool_calls={t['tool_calls']} tokens={t['prompt_tokens']}+{t['completion_tokens']} "
          f"time={t['wall_time_s']}s trace={run.trace_path}")


if __name__ == "__main__":
    main()
