"""Golden set: 15 fixed items from the 48-item dataset, with a pass/fail runner for the agent.

python -m invoice_eval.golden select --manifest data/items/manifest.jsonl   # (re)pick the 15, writes golden/golden_set.json
python -m invoice_eval.golden run --framework raw                           # real model; writes results/golden_*.md

Pass rules (the agent's job is a verdict plus correct fields):
  invoice is consistent  -> pass only if verdict is "ok" AND vendor, invoice no, date and total are read correctly
  invoice has a mismatch -> pass only if verdict is "needs_review"
Everything else is a named failure:
  false_alarm   flagged a good invoice            (safe, costs a human a look)
  wrong_fields  said "ok" but misread a field     (unsafe: a silent error)
  missed_issue  said "ok" on a mismatched invoice (unsafe)
  error         the run crashed
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .build import build_dataset, read_jsonl
from .degrade import ALL_DISTORTIONS, FAMILIES
from .generator import Invoice
from .grading import is_correct
from .questions import AnswerType

GOLDEN_N = 15
DEFAULT_GOLDEN = Path("golden/golden_set.json")
DATASET_N, DATASET_SEED = 50, 7  # the dataset the golden set was cut from
KEY_FIELDS = (("vendor_name", AnswerType.TEXT), ("invoice_no", AnswerType.TEXT),
              ("date", AnswerType.TEXT), ("total", AnswerType.NUMBER))
UNSAFE = {"wrong_fields", "missed_issue"}


def _is_mismatch(row: dict) -> bool:
    return row["question_id"] == "totals_match" and row["expected"] == "no"


def pick_items(rows: list[dict], n: int = GOLDEN_N) -> list[dict]:
    """Deterministic, stratified: all mismatch invoices, one item per distortion combo,
    then the most severe remaining items, rotating through the families."""
    chosen = [r for r in rows if _is_mismatch(r)]
    for d in ALL_DISTORTIONS:
        pick = next((r for r in rows if r["distortion"] == d.family and r["severity"] == d.level
                     and r not in chosen), None)
        if pick:
            chosen.append(pick)
    rest = sorted((r for r in rows if r not in chosen), key=lambda r: (-r["severity"], r["item_id"]))
    families = list(FAMILIES)
    while len(chosen) < n and rest:
        want = families[len(chosen) % len(families)]
        pick = next((r for r in rest if r["distortion"] == want), rest[0])
        chosen.append(pick)
        rest.remove(pick)
    return sorted(chosen[:n], key=lambda r: r["item_id"])


def golden_entry(row: dict, root: Path) -> dict:
    inv = Invoice.model_validate_json((root / row["invoice_json"]).read_text())
    mismatch = round(inv.subtotal + inv.cgst + inv.sgst, 2) != round(inv.total, 2)
    return {"item_id": row["item_id"], "distortion": row["distortion"], "severity": row["severity"],
            "expected_verdict": "needs_review" if mismatch else "ok",
            "truth": {"vendor_name": inv.vendor_name, "invoice_no": inv.invoice_no,
                      "date": inv.date, "total": f"{inv.total:.2f}"}}


@dataclass
class Outcome:
    item_id: str
    distortion: str
    severity: int
    expected_verdict: str
    verdict: str | None
    category: str  # pass | false_alarm | wrong_fields | missed_issue | error
    detail: str = ""
    steps: int = 0
    tokens: int = 0
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return self.category == "pass"


def judge(entry: dict, report: dict) -> tuple[str, str]:
    verdict = report.get("verdict")
    if entry["expected_verdict"] == "needs_review":
        return ("pass", "") if verdict == "needs_review" else ("missed_issue", "said ok on a mismatched invoice")
    if verdict != "ok":
        return "false_alarm", "; ".join(report.get("issues", []))[:200]
    fields = report.get("fields") or {}
    wrong = [k for k, kind in KEY_FIELDS
             if fields.get(k) is None or not is_correct(entry["truth"][k], str(fields[k]), kind)]
    return ("pass", "") if not wrong else ("wrong_fields", f"misread: {', '.join(wrong)}")


def run_golden(entries: list[dict], image_for: Callable[[dict], Path],
               make_run: Callable[[Path], object],
               on_outcome: Callable[[Outcome], None] | None = None) -> list[Outcome]:
    outcomes: list[Outcome] = []
    for e in entries:
        base = dict(item_id=e["item_id"], distortion=e["distortion"], severity=e["severity"],
                    expected_verdict=e["expected_verdict"])
        try:
            run = make_run(image_for(e))
        except Exception as exc:
            outcomes.append(Outcome(**base, verdict=None, category="error",
                                    detail=f"{type(exc).__name__}: {exc}"[:200]))
            if on_outcome:
                on_outcome(outcomes[-1])
            continue
        category, detail = judge(e, run.report)
        t = run.trace["totals"]
        outcomes.append(Outcome(**base, verdict=run.report.get("verdict"), category=category, detail=detail,
                                steps=t["steps"], tokens=t["prompt_tokens"] + t["completion_tokens"],
                                seconds=t["wall_time_s"]))
        if on_outcome:
            on_outcome(outcomes[-1])
    return outcomes


def accuracy_table(outcomes: list[Outcome], meta: dict) -> str:
    def rate(rows):
        return f"{sum(o.passed for o in rows)}/{len(rows)} ({sum(o.passed for o in rows) / len(rows):.0%})"

    groups: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    for o in outcomes:
        groups["family"][o.distortion].append(o)
        groups["severity"][o.severity].append(o)
        groups["kind"]["mismatched invoice" if o.expected_verdict == "needs_review" else "consistent invoice"].append(o)
    lines = [f"# Golden set results", "",
             f"- model: {meta['model']} | vision: {meta['vision']} | framework: {meta['framework']}",
             f"- date: {meta['date']} | items: {len(outcomes)}"]
    if meta.get("note"):
        lines.append(f"- NOTE: {meta['note']}")
    lines += [""] + [
             f"**Overall pass: {rate(outcomes)}**", ""]
    for title, key in (("By distortion family", "family"), ("By severity", "severity"), ("By invoice kind", "kind")):
        lines += [f"## {title}", "", "| group | pass |", "|---|---|"]
        lines += [f"| {g} | {rate(rows)} |" for g, rows in sorted(groups[key].items(), key=lambda x: str(x[0]))]
        lines.append("")
    counts = Counter(o.category for o in outcomes)
    lines += ["## Outcomes", "", "| outcome | count | note |", "|---|---|---|"]
    notes = {"pass": "", "false_alarm": "safe: flagged a good invoice", "wrong_fields": "UNSAFE: said ok, misread a field",
             "missed_issue": "UNSAFE: said ok on a mismatched invoice", "error": "run crashed"}
    lines += [f"| {c} | {counts.get(c, 0)} | {notes[c]} |" for c in notes]
    ran = [o for o in outcomes if o.category != "error"] or outcomes
    lines += ["", f"Average per run: {sum(o.steps for o in ran) / len(ran):.1f} steps, "
              f"{sum(o.tokens for o in ran) / len(ran):.0f} tokens, {sum(o.seconds for o in ran) / len(ran):.1f}s", "",
              "## Per item", "", "| item | distortion | expected | got | result | detail |", "|---|---|---|---|---|---|"]
    lines += [f"| {o.item_id} | {o.distortion}:{o.severity} | {o.expected_verdict} | {o.verdict} | {o.category} | {o.detail} |"
              for o in outcomes]
    return "\n".join(lines) + "\n"


def load_golden(path: Path) -> list[dict]:
    return json.loads(path.read_text())["items"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sel = sub.add_parser("select")
    sel.add_argument("--manifest", type=Path, default=Path("data/items/manifest.jsonl"))
    sel.add_argument("--out", type=Path, default=DEFAULT_GOLDEN)
    run = sub.add_parser("run")
    run.add_argument("--framework", choices=("raw", "pydanticai"), default="raw")
    run.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    run.add_argument("--data", type=Path, default=Path("data/golden"))
    run.add_argument("--results", type=Path, default=Path("results"))
    run.add_argument("--max-steps", type=int, default=8)
    run.add_argument("--limit", type=int, help="run only the first N items (quick check)")
    run.add_argument("--note", default="", help="free text shown in the results table (e.g. which stand-in model was used)")
    args = parser.parse_args(argv)

    if args.cmd == "select":
        root = args.manifest.parent
        entries = [golden_entry(r, root) for r in pick_items(read_jsonl(args.manifest))]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"dataset": {"n": DATASET_N, "seed": DATASET_SEED}, "items": entries}, indent=2))
        print(f"Wrote {len(entries)} golden items to {args.out}")
        return

    from .agent_pydanticai import run_agent_pydanticai
    from .invoice_agent import run_agent
    from .llm import OpenAIChat, OpenAIVision, load_settings, load_vision_settings

    entries = load_golden(args.golden)[: args.limit]
    rows = {r["item_id"]: r for r in build_dataset(DATASET_N, args.data, DATASET_SEED)}
    for e in entries:  # the regenerated data must match what the golden set was cut from
        inv = Invoice.model_validate_json((args.data / rows[e["item_id"]]["invoice_json"]).read_text())
        if inv.vendor_name != e["truth"]["vendor_name"] or f"{inv.total:.2f}" != e["truth"]["total"]:
            raise SystemExit(f"{e['item_id']}: regenerated invoice differs from golden_set.json; re-run `select`")
    settings, vision = load_settings(), OpenAIVision()
    chat = OpenAIChat() if args.framework == "raw" else None

    def make_run(image: Path):
        if args.framework == "raw":
            return run_agent(image, chat, vision, args.max_steps, args.results / "traces")
        return run_agent_pydanticai(image, vision, max_steps=args.max_steps, trace_dir=args.results / "traces")

    args.results.mkdir(parents=True, exist_ok=True)
    progress = args.results / "golden_progress.jsonl"
    progress.write_text("")

    def record(o: Outcome) -> None:  # written after every item so a crash cannot lose the run
        with progress.open("a") as f:
            f.write(json.dumps(o.__dict__) + "\n")
        print(f"[{o.item_id}] {o.distortion}:{o.severity} expected={o.expected_verdict} got={o.verdict} "
              f"-> {o.category} ({o.steps} steps, {o.seconds:.0f}s) {o.detail[:80]}", flush=True)

    outcomes = run_golden(entries, lambda e: args.data / rows[e["item_id"]]["image"], make_run, record)
    meta = {"model": settings.model, "vision": vision.name, "framework": args.framework,
            "date": time.strftime("%Y-%m-%d %H:%M"), "note": args.note}
    table = accuracy_table(outcomes, meta)
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / f"golden_{args.framework}_{time.strftime('%Y%m%d_%H%M%S')}.md"
    path.write_text(table)
    (args.results / "golden_table.md").write_text(table)
    print(table.split("## Per item")[0])
    print(f"Saved {path} (and results/golden_table.md)")


if __name__ == "__main__":
    main()
