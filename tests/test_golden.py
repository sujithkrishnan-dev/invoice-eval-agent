"""Golden-set runner tests. The 'agent' here is a stub, so these prove the judging rules, the
table and the determinism of the golden set. They are NOT an accuracy result."""
import json
from pathlib import Path

import pytest

from invoice_eval.build import build_dataset
from invoice_eval.generator import Invoice
from invoice_eval.golden import (DATASET_N, DATASET_SEED, DEFAULT_GOLDEN, GOLDEN_N, accuracy_table,
                                 judge, load_golden, run_golden)
from invoice_eval.invoice_agent import AgentRun

GOLDEN = load_golden(DEFAULT_GOLDEN)
GOOD = next(e for e in GOLDEN if e["expected_verdict"] == "ok")
BAD = next(e for e in GOLDEN if e["expected_verdict"] == "needs_review")


def _report(entry, verdict="ok", **overrides):
    fields = {**entry["truth"], **overrides}
    return {"verdict": verdict, "issues": [] if verdict == "ok" else ["x"], "fields": fields}


def test_golden_set_shape():
    assert len(GOLDEN) == GOLDEN_N == 15
    assert len({e["item_id"] for e in GOLDEN}) == 15
    assert sum(e["expected_verdict"] == "needs_review" for e in GOLDEN) == 2
    assert len({(e["distortion"], e["severity"]) for e in GOLDEN}) == 9  # every combo covered


def test_golden_set_regenerates_identically(tmp_path):
    """A fresh clone rebuilds the same invoices, so the golden truth still holds."""
    rows = {r["item_id"]: r for r in build_dataset(DATASET_N, tmp_path, DATASET_SEED)}
    for e in GOLDEN:
        inv = Invoice.model_validate_json((tmp_path / rows[e["item_id"]]["invoice_json"]).read_text())
        assert (inv.vendor_name, inv.invoice_no, inv.date, f"{inv.total:.2f}") == (
            e["truth"]["vendor_name"], e["truth"]["invoice_no"], e["truth"]["date"], e["truth"]["total"])
        mismatch = round(inv.subtotal + inv.cgst + inv.sgst, 2) != round(inv.total, 2)
        assert mismatch == (e["expected_verdict"] == "needs_review")


@pytest.mark.parametrize("report,category", [
    (_report(GOOD), "pass"),
    (_report(GOOD, verdict="needs_review"), "false_alarm"),
    (_report(GOOD, total="1.00"), "wrong_fields"),
    (_report(GOOD, vendor_name=None), "wrong_fields"),
    (_report(GOOD, total=f"₹{float(GOOD['truth']['total']):,.2f}"), "pass"),
])
def test_judge_consistent_invoice(report, category):
    assert judge(GOOD, report)[0] == category


def test_judge_mismatched_invoice():
    assert judge(BAD, _report(BAD, verdict="needs_review"))[0] == "pass"
    assert judge(BAD, _report(BAD, verdict="ok"))[0] == "missed_issue"


class _Run:
    def __init__(self, report):
        self.report = report
        self.trace = {"totals": {"steps": 3, "prompt_tokens": 100, "completion_tokens": 20, "wall_time_s": 1.5}}


def test_runner_counts_errors_and_builds_table():
    def make_run(image):
        if image.name == f"{GOLDEN[0]['item_id']}.png":
            raise TimeoutError("model timed out")
        entry = next(e for e in GOLDEN if f"{e['item_id']}.png" == image.name)
        return _Run(_report(entry, verdict=entry["expected_verdict"]))

    outcomes = run_golden(GOLDEN, lambda e: Path(f"{e['item_id']}.png"), make_run)
    assert outcomes[0].category == "error" and "timed out" in outcomes[0].detail
    assert sum(o.passed for o in outcomes) == 14
    table = accuracy_table(outcomes, {"model": "stub", "vision": "stub", "framework": "test", "date": "today"})
    assert "Overall pass: 14/15 (93%)" in table
    assert "| error | 1 |" in table and "UNSAFE" in table and "By distortion family" in table
