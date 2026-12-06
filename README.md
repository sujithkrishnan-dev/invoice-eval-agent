# invoice-eval: an invoice-checking agent and the eval that tests it

## Status (honest)

| Piece | State |
|---|---|
| Eval data (synthetic invoices, 9 distortions, verifier, 48-item dataset) | Built and tested. |
| Agent, raw tool loop (`invoice_agent.py`) | Built. Real run on local stand-in models: 15/15 on the golden set (see Results). |
| Agent, PydanticAI version (`agent_pydanticai.py`) | Built. Tested with scripted fake models only. |
| Golden set (15 items) and pass/fail runner | Built and tested. |
| Run against a hosted frontier model | **Not done yet.** Only small local models (Ollama) were run. |
| Agent, PydanticAI version, real run | **Not done yet** (only the raw loop was run for real). |

Why: the real run below used small local models (Ollama) as stand-ins. A hosted model has not been tried; the commands to try one are below.

## Problem

An accounts team gets invoices as photos and scans: tilted, dim, blurry. Someone has to read the vendor, date, line items and tax, and check that the numbers add up before paying. It is slow, and a missed mismatch means paying the wrong amount.

## User

An accounts-payable team checking Indian GST invoices before payment. They want one answer per invoice: **ok to pay**, or **needs review, and exactly why**.

## Why this needs an agent, not one LLM call

For a clean invoice, "read the fields with a vision model, then check the arithmetic in code" is a fixed pipeline and works without an agent.

The agent is needed for the hard case. When the arithmetic check fails, the cause is either:

- **a misread** (the model read a blurry 8 as a 6), or
- **a real mismatch** on the invoice (the vendor's total is wrong).

Those need different actions: re-read the suspicious region, or flag it. Which one to do depends on what the checks returned, and how many re-reads are worth trying is decided at run time. That is a loop of model call, tool call, result, repeat, with a step limit and a trace. A single call cannot do exact arithmetic reliably or look again at a region.

## The agent

Three tools:

| Tool | What it does |
|---|---|
| `extract_fields` | Reads the invoice image with a vision model and returns vendor, GSTIN, invoice number, date, line items, subtotal, CGST, SGST, total. `focus=header/items/totals` re-reads one region, cropped and enlarged. |
| `check_totals` | Plain Python, no model. Checks line amounts, subtotal, GST rate (5, 12 or 18 percent), CGST = SGST, and subtotal + CGST + SGST = total. |
| `flag_issues` | Ends the run with a verdict (`ok` or `needs_review`) and a list of issues. |

Guardrails are in code, not the prompt: `flag_issues` refuses `ok` if the latest `check_totals` failed, refuses to run before any check, and hitting the step limit (default 8) forces `needs_review`.

Every run writes a JSON trace under `traces/` with each model call, tool call and result, plus tokens and latency.

Models: the agent brain and the image reader are OpenAI-compatible endpoints set in `.env`. The reported runs used local Ollama models: `qwen2.5:3b` as the brain and `qwen2.5vl:3b` for reading the image. `DECISIONS.md` explains the framework choice (raw loop vs PydanticAI).

## Five example inputs and expected behaviour

These are intended behaviours, not measured results.

| # | Input | Expected behaviour |
|---|---|---|
| 1 | Clean invoice, totals correct | Extract, checks pass, verdict `ok`, no issues. |
| 2 | Printed total differs from subtotal + CGST + SGST | Checks fail, agent re-reads the totals region, number is the same, verdict `needs_review` naming the difference. |
| 3 | Dim, blurred photo (`blur_lowlight`) | Extract, checks pass, verdict `ok`. If a check fails, re-read the region before flagging. |
| 4 | Rotated and skewed photo (`rotation_skew`) | Same as 3. |
| 5 | Very low resolution (`lowres`, level 3) | Extract. If a number cannot be read, flag it as unreadable. It must not invent a number. |

## Run the agent

Needs Python 3.11+ and Ollama (or any OpenAI-compatible endpoint) with a tool-calling text model and a vision model.

```bash
pip install -e .
cp .env.example .env                 # set LLM_API_KEY (any value works for Ollama)
ollama pull qwen2.5vl
ollama pull qwen2.5:3b
python -m invoice_eval.check_model   # does vision work, does tool calling work? (run this first)
python -m invoice_eval.invoice_agent path/to/invoice.png
python -m invoice_eval.invoice_agent --framework pydanticai path/to/invoice.png
```

To make a sample invoice to try: `python -m invoice_eval.generate --n 3 --out data/clean`.

## Run the evals

Needs `tesseract` for the verifier (`apt install tesseract-ocr`).

```bash
make install
make test                                    # all tests, includes the verifier mutation test
python -m invoice_eval.build --n 50 --seed 7 # builds data/items/manifest.jsonl (keeps 48 of 50)
python -m invoice_eval.contact_sheet         # one invoice across all distortions
python -m invoice_eval.golden run --framework raw          # 15-item golden set, real model
python -m invoice_eval.golden run --framework pydanticai
```

The golden run saves `results/golden_table.md`: pass rate by distortion, severity and invoice kind, with named failures (`false_alarm` is safe; `wrong_fields` and `missed_issue` are unsafe).

Question-answering eval for a model without the agent: `python -m invoice_eval.eval_runner --client ollama --manifest data/items/manifest.jsonl`.

## How the eval data works

1. **Generate**: `generator.py` builds an Indian GST invoice from a seed. Every number is computed in code, so the ground truth is correct by construction. Some invoices have a deliberately wrong printed total.
2. **Degrade**: `degrade.py` has three families with three levels each: `blur_lowlight`, `rotation_skew`, `lowres`. Seeded, parameters recorded.
3. **Verify**: `verifier.py` checks every item (hash, expected answer recomputed, one valid answer, OCR of the clean image matches the JSON, vendor readable at level 3) and drops bad items with a reason.
4. **Grade**: `grading.py` handles rupee signs, commas, lakh grouping, text normalisation and yes/no.

## Project layout

```
src/invoice_eval/
  invoice_agent.py  agent_pydanticai.py  tools.py  llm.py   the agent (raw loop, framework version, tools, model access)
  check_model.py                                            checks vision and tool calling on your endpoint
  golden.py                                                 golden set runner
  generator.py render.py generate.py degrade.py             synthetic invoices and distortions
  questions.py build.py verifier.py grading.py              dataset, checks, grading
  eval_runner.py clients.py contact_sheet.py                one-question eval and helpers
golden/golden_set.json                                      the 15 fixed items
tests/                                                      includes test_mutation.py
DECISIONS.md                                                framework choice and reflection
```

## Results

- Verifier mutation test: 221 deliberate corruptions, all caught (`results/mutation_table.md`, written when the tests run).
- Dataset: 48 of 50 items kept after verification.
- **Golden set, raw loop, local stand-in models: 15/15 passed** (13 consistent invoices judged `ok`, 2 mismatched invoices judged `needs_review`; 0 unsafe outcomes). Brain was `qwen2.5:3b`, vision `qwen2.5vl:3b`, both on a 2-CPU Ollama, about 212 s and 2.4 steps per invoice. Table: `golden/golden_results_standin_raw.md`.
  - These are small local models, not a frontier model, and 15 items is a small sample: it shows the loop and guardrails work end to end, not a general accuracy figure. Only 2 of the 15 are mismatches.
  - Not yet run for real: the PydanticAI version, and any hosted model. Run `python -m invoice_eval.golden run --framework raw` and `--framework pydanticai` with your endpoint set in `.env`.

## Limitations

- One invoice layout (small-shop GST tax invoice), synthetic data only.
- Distortions approximate real photos.
- "Readable" in the verifier means readable by tesseract, not by a person.
- Focused re-reads crop fixed bands of the page, so on a rotated photo a crop can cut text.
- Tool calling on some OpenAI-compatible servers is partial or emulated; `check_model` tests it.

## License

MIT, see `LICENSE`.
