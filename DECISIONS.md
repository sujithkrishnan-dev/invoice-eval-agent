# Decisions

Written from what happened while building the agent twice: once by hand, once in a framework. Anything not yet run against a real model is marked.

## What was tedious to hand-roll

Building the raw loop (`invoice_agent.py`, `llm.py`, `tools.py`) took the most effort in these places:

- **Tool plumbing.** Writing the JSON schema for each tool, parsing the model's arguments, routing the call, and sending the result back with the right `tool_call_id`. Easy to get slightly wrong, and every new tool repeats it.
- **Conversation history.** Rebuilding the assistant message (with its `tool_calls`) so the next request is valid.
- **Failures that must not crash the run.** A bad JSON reply from the vision model, an unknown tool name, unparsable arguments. Each needed its own handling.
- **Retry after a rejected finish.** When the guardrail refuses `ok`, the model must see why and try again. In the raw loop that is my own control flow.
- **Step limit and usage accounting.** Counting steps, summing tokens, timing every call, and building a fallback report if the limit hits.
- **Trace assembly.** Easy in the raw loop because I own every call. This was the one thing that got harder in the framework (see below).

## Options considered

| Option | Verdict |
|---|---|
| Raw loop (kept as a baseline) | Full control, about 130 lines, no dependency. All the plumbing above is mine to maintain. |
| PydanticAI | **Chosen.** Spiked and built. |
| OpenAI Agents SDK | Spiked. Not chosen. |
| LangGraph | Not spiked. It models workflows as graphs, which is more structure than a three-tool loop needs. |

## Trade-offs seen in the spikes

Both spikes ran against a fake OpenAI-style server with a scripted policy. They show wiring, not real-model behaviour.

- **Strict-server compatibility.** Some OpenAI-compatible gateways reject unknown request fields and tuning fields like `temperature` and `max_tokens`. I compared what each framework sends. PydanticAI sent `messages, model, stream, tool_choice, tools`. The Agents SDK sent `messages, model, tools`. Neither sent a rejected field. The Agents SDK also defaults to the Responses API, which many compatible servers do not implement, so it needs its chat-completions model class, and its tracing must be switched off or it uploads traces.
- **Guardrails.** When the guardrail rejected a premature `ok`, PydanticAI sent the rejection back to the model and the run finished normally (`ModelRetry`). With `stop_at_tool_names`, the Agents SDK ended the run on the rejected call and no report existed. A different configuration might avoid this; I did not find one.
- **Tool results.** The Agents SDK sent dict results as Python `repr` text (single quotes), not JSON, unless the tool returns a JSON string.
- **Fit with the project.** PydanticAI is built on pydantic, which the project already uses, and it gives tool schemas from type hints, validated arguments and built-in usage counts.

## Why PydanticAI

It handled the two behaviours this agent depends on, retry after a rejected finish and a hard request limit, with the least code, and it did not send anything a strict server rejects. The tools and guardrails stay in `tools.py`, so the raw loop and the framework version behave the same and can be compared.

## Costs of the choice

- **Bigger dependency.** More packages than the raw loop's one SDK.
- **Young API.** I hit two surprises while building: the retry argument is `retries`, and `usage` is a property. Pinned to `pydantic-ai-slim 2.78.0`.
- **Hidden defaults.** The finishing tool is called `final_result` unless named. My system prompt said `flag_issues`, so a real model would have been confused. A test caught it; I fixed it with an explicit name.
- **Harder tracing.** The framework owns the loop, so per-call latency is reconstructed from node timings and the message history. It is less exact than the raw loop's own timers.

## Reflection

A framework removes plumbing, not judgement. The decisions that matter here are the guardrails (code refuses `ok` when checks fail), the step limit, and keeping arithmetic out of the model. All of those were written by hand in `tools.py` and carried over unchanged. Building the raw loop first made the framework's value, and its hidden defaults, easy to see. I would build raw first again, then switch only if the plumbing starts costing time.

## Model access

- **Agent brain:** a local tool-calling text model (`qwen2.5:3b` via Ollama) for the reported runs. Any OpenAI-compatible endpoint can be set in `.env`. A hosted model has not been run.
- **Image reading:** local Ollama, `qwen2.5vl` by default. If your endpoint supports image input, set the `LLM_VISION_*` variables in `.env`. `python -m invoice_eval.check_model` tests whether vision and tool calling work.
